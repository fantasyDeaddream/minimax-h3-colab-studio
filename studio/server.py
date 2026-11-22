"""MiniMax-H3 Video Generation & Ultra-HD Enhancement Studio — FastAPI Backend.

Features:
- Random high-entropy session token authentication (HttpOnly cookie + Bearer header)
- Full MiniMax-H3 workflow support:
  * t2va    : Text-to-Audio-Video (native 768p/480p @ 24fps + 32kHz stereo)
  * fl2va   : First-frame / Last-frame / Keyframe-to-Audio-Video
  * ref2va  : Omni-Reference & Video Editing (images, videos, audio references)
  * enhance : Standalone 2nd-pass AI Super-Resolution + AI Frame Interpolation
- Integrated & standalone post-processing via `postprocess.py`:
  * Target Resolution: Native 768p / 1080p (FHD) / 1440p (2K) / 2160p (4K)
  * Target Frame Rate: Native 24 FPS / 30 FPS / 50 FPS / 60 FPS
  * Super-Resolution : Real-ESRGAN anime6B, Real-ESRGAN x2plus, Real-ESRGAN x4plus, Lanczos
  * Frame Interp     : Practical-RIFE v4.25 (GPU arbitrary timestep + scene-cut aware), FFmpeg MCI
- Smart model loading (`hf` 8-worker NVMe fast pull, `drive` Google Drive mount, or `auto`)
- RAM-safe transformer hot-swap (`transformer` <-> `transformer_ref`) to stay <= 135 GB RAM
- Multi-card "抽卡" (batch) job queue with live denoising/enhance progress & cancellation
- Direct browser download + one-click save to Google Drive (`/content/drive/MyDrive/MiniMax-H3-outputs`)
- Disk-backed gallery state persistence across hot server reloads + `--mock` local test mode
"""

from __future__ import annotations

import argparse
import gc
import hmac
import inspect
import json
import os
import queue
import random
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
try:
    import hf_transfer  # noqa: F401

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
except ImportError:
    pass

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from postprocess import PostProcessCancelled, compute_target_size, enhance_video, probe_video

REPO_ID = "MiniMaxAI/MiniMax-H3"
STATIC_DIR = BASE_DIR / "static"

# Base generation resolution table: every dimension is a multiple of 32 and width*height <= 1,032,192
ASPECT_RESOLUTIONS: dict[str, dict[str, tuple[int, int]]] = {
    "768p": {
        "16:9": (1344, 768),
        "9:16": (768, 1344),
        "1:1": (992, 992),
        "4:3": (1152, 864),
        "3:4": (864, 1152),
        "21:9": (1472, 640),
    },
    "480p": {
        "16:9": (864, 480),
        "9:16": (480, 864),
        "1:1": (640, 640),
        "4:3": (768, 576),
        "3:4": (576, 768),
        "21:9": (1024, 448),
    },
}

# Duration presets snapped to MiniMax-H3 VAE's exact `17 * n + 5` formula at 24 fps
DURATION_FRAMES: dict[str, int] = {
    "5s": 124,   # 17*7 + 5  = 5.17s
    "7s": 175,   # 17*10 + 5 = 7.29s
    "10s": 243,  # 17*14 + 5 = 10.13s
    "12s": 294,  # 17*17 + 5 = 12.25s
    "15s": 362,  # 17*21 + 5 = 15.08s
}

QUALITY_STEPS: dict[str, int] = {
    "fast": 25,
    "balanced": 35,
    "hd": 50,
}


class GenerationCancelled(Exception):
    pass


@dataclass
class UploadedAsset:
    id: str
    kind: Literal["image", "video", "audio"]
    filename: str
    path: str
    size_bytes: int
    created_at: float


@dataclass
class JobRecord:
    id: str
    batch_id: str
    card_index: int
    batch_size: int
    mode: Literal["t2va", "fl2va", "ref2va", "enhance"]
    prompt: str
    resolution: str
    aspect_ratio: str
    width: int
    height: int
    fps: float = 24.0
    duration: str = "5s"
    num_frames: int = 124
    quality: str = "hd"
    steps: int = 50
    seed: int = -1
    first_frame_id: Optional[str] = None
    last_frame_id: Optional[str] = None
    reference_ids: list[str] = field(default_factory=list)
    # Post-processing / 2nd-pass enhancement settings
    post_res: str = "native"            # native | 1080p | 1440p | 2160p
    post_fps: int = 24                  # 24 | 30 | 50 | 60
    sr_model: str = "realesrgan_anime"  # realesrgan_anime | realesrgan_x2 | realesrgan_x4 | lanczos
    vfi_model: str = "rife"             # rife | ffmpeg_mci
    source_job_id: Optional[str] = None
    source_asset_id: Optional[str] = None
    # Runtime status
    status: str = "queued"  # queued | preparing | running | enhancing | encoding | completed | failed | cancelled
    stage_message: str = "等待队列..."
    current_step: int = 0
    total_steps: int = 50
    progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    elapsed_sec: Optional[float] = None
    peak_vram_gb: Optional[float] = None
    output_path: Optional[str] = None
    output_filename: Optional[str] = None
    output_size_mb: Optional[float] = None
    saved_to_drive: bool = False
    drive_path: Optional[str] = None
    error: Optional[str] = None

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("output_path", None)
        return d


class StudioConfig:
    def __init__(
        self,
        token: str,
        model_source: str = "hf",
        local_model_dir: str = "/content/MiniMax-H3",
        drive_model_dir: str = "/content/drive/MyDrive/MiniMax-H3",
        drive_output_dir: str = "/content/drive/MyDrive/MiniMax-H3-outputs",
        work_dir: str = "/content/h3_studio_work",
        mock: bool = False,
        preload: bool = True,
    ):
        self.token = token
        self.model_source = model_source
        self.local_model_dir = Path(local_model_dir)
        self.drive_model_dir = Path(drive_model_dir)
        self.drive_output_dir = Path(drive_output_dir)
        self.work_dir = Path(work_dir)
        self.uploads_dir = self.work_dir / "uploads"
        self.outputs_dir = self.work_dir / "outputs"
        self.state_file = self.work_dir / "studio_state.json"
        self.mock = mock
        self.preload = preload
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def drive_mounted(self) -> bool:
        return Path("/content/drive/MyDrive").exists() or (
            self.mock and self.drive_output_dir.parent.exists()
        )


def prepare_local_modular_entry(model_dir: Path) -> str:
    """Create a zero-copy symlink entry dir rewriting `pretrained_model_name_or_path`
    in `modular_model_index.json` to the local path so diffusers never re-downloads.
    """
    src_root = model_dir.resolve()
    entry_dir = Path("/tmp/minimax_h3_studio_entry")
    if entry_dir.exists():
        shutil.rmtree(entry_dir)
    entry_dir.mkdir(parents=True, exist_ok=True)

    for child in src_root.iterdir():
        if child.name in ("modular_model_index.json", "model_index.json"):
            continue
        os.symlink(child, entry_dir / child.name)

    for idx_name in ("modular_model_index.json", "model_index.json"):
        idx_src = src_root / idx_name
        if not idx_src.exists():
            continue
        data = json.loads(idx_src.read_text(encoding="utf-8"))
        for _, v in data.items():
            if isinstance(v, list) and len(v) >= 3 and isinstance(v[2], dict):
                if v[2].get("pretrained_model_name_or_path") == REPO_ID:
                    v[2]["pretrained_model_name_or_path"] = str(src_root)
        (entry_dir / idx_name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    return str(entry_dir)


def save_video_with_audio(video, audio, sampling_rate: int, output_path: str, fps: int = 24):
    import torch
    from diffusers.utils.export_utils import encode_video, export_to_video

    audio_cpu = audio.detach().float().cpu() if isinstance(audio, torch.Tensor) else audio
    candidates = []
    if audio_cpu is not None:
        candidates.append(audio_cpu)
        if isinstance(audio_cpu, torch.Tensor) and audio_cpu.ndim == 3 and audio_cpu.shape[0] == 1:
            candidates.append(audio_cpu.squeeze(0))
            candidates.append(audio_cpu.squeeze(0).transpose(0, 1))
    else:
        candidates.append(None)

    sig = inspect.signature(encode_video).parameters
    sr_key = "audio_sample_rate" if "audio_sample_rate" in sig else "sampling_rate"

    for cand in candidates:
        try:
            kwargs: dict[str, Any] = {"fps": fps, "output_path": output_path}
            if cand is not None:
                kwargs["audio"] = cand
                kwargs[sr_key] = int(sampling_rate)
            encode_video(video, **kwargs)
            return
        except Exception:
            pass

    tmp_vid = output_path + ".silent.mp4"
    tmp_wav = output_path + ".wav"
    export_to_video(video, tmp_vid, fps=fps)
    if audio_cpu is not None:
        import numpy as np
        import wave

        arr = audio_cpu.numpy()
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        arr = np.clip(arr, -1.0, 1.0)
        pcm = (arr * 32767.0).astype(np.int16)
        n_channels = 1 if pcm.ndim == 1 else pcm.shape[1]
        with wave.open(tmp_wav, "wb") as wf:
            wf.setnchannels(n_channels)
            wf.setsampwidth(2)
            wf.setframerate(int(sampling_rate))
            wf.writeframes(pcm.tobytes())
        subprocess.check_call(
            [
                "ffmpeg", "-y", "-i", tmp_vid, "-i", tmp_wav,
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                output_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.remove(tmp_vid)
        os.remove(tmp_wav)
    else:
        os.replace(tmp_vid, output_path)


class MiniMaxH3Engine:
    """Thread-safe model loader, hot-swapper, post-processor, and single-GPU job worker."""

    def __init__(self, cfg: StudioConfig):
        self.cfg = cfg
        self.lock = threading.RLock()        # Short-lived state lock (jobs, assets)
        self.model_lock = threading.RLock()  # Long-lived lock for model download / load / hot-swap
        self.job_queue: queue.Queue[str] = queue.Queue()
        self.jobs: dict[str, JobRecord] = {}
        self.job_order: list[str] = []
        self.assets: dict[str, UploadedAsset] = {}
        self.cancel_flags: dict[str, threading.Event] = {}

        # Model state (Plan Alpha: shared 72.4 GB permanently resident in physical RAM,
        # only hot-swap the active 61.7 GB transformer <-> transformer_ref)
        self.pipe: Any = None
        self.manager: Any = None
        self.shared_loaded: bool = False
        self.loaded_family: Optional[str] = None
        self.model_state: str = "idle"
        self.model_status_msg: str = "等待初始化..."
        self.active_model_dir: Optional[str] = None
        self.last_load_sec: Optional[float] = None
        self.ram_resident_summary: str = "未预热"

        self._load_persisted_state()

        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

        if self.cfg.preload:
            threading.Thread(target=self._preload_default, daemon=True).start()

    def _save_state(self):
        try:
            with self.lock:
                payload = {
                    "job_order": self.job_order,
                    "jobs": {k: asdict(v) for k, v in self.jobs.items()},
                    "assets": {k: asdict(v) for k, v in self.assets.items()},
                }
            tmp = self.cfg.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.cfg.state_file)
        except Exception as e:
            print(f"[state] save warning: {e}", flush=True)

    def _load_persisted_state(self):
        if not self.cfg.state_file.exists():
            return
        try:
            data = json.loads(self.cfg.state_file.read_text(encoding="utf-8"))
            for aid, ad in data.get("assets", {}).items():
                if os.path.isfile(ad.get("path", "")):
                    self.assets[aid] = UploadedAsset(**ad)
            valid_fields = set(JobRecord.__dataclass_fields__.keys())
            for jid in data.get("job_order", []):
                jd = data.get("jobs", {}).get(jid)
                if not jd:
                    continue
                filtered = {k: v for k, v in jd.items() if k in valid_fields}
                job = JobRecord(**filtered)
                if job.status in ("queued", "preparing", "running", "enhancing", "encoding"):
                    job.status = "cancelled"
                    job.stage_message = "服务重启时已中止"
                if job.status == "completed" and (not job.output_path or not os.path.isfile(job.output_path)):
                    continue
                self.jobs[jid] = job
                self.job_order.append(jid)
            print(f"[state] Restored {len(self.jobs)} jobs and {len(self.assets)} assets.", flush=True)
        except Exception as e:
            print(f"[state] restore warning: {e}", flush=True)

    def _preload_default(self):
        try:
            self.ensure_workflow_loaded("fl2va")
        except Exception as e:
            self.model_state = "error"
            self.model_status_msg = f"预加载失败: {e}"
            print(f"[engine] Preload failed: {e}", flush=True)

    def _resolve_model_dir(self, family: str) -> Path:
        needed_tr = "transformer_ref" if family == "ref2va" else "transformer"
        src = self.cfg.model_source

        if src == "drive":
            if (self.cfg.drive_model_dir / needed_tr).exists():
                return self.cfg.drive_model_dir
            raise RuntimeError(f"Google Drive 模型目录未就绪: {self.cfg.drive_model_dir / needed_tr} 不存在")

        if src == "auto":
            if (self.cfg.local_model_dir / needed_tr).exists() and (self.cfg.local_model_dir / "text_encoder").exists():
                return self.cfg.local_model_dir
            if (self.cfg.drive_model_dir / needed_tr).exists() and (self.cfg.drive_model_dir / "text_encoder").exists():
                return self.cfg.drive_model_dir

        return self._ensure_hf_local_dir(family)

    def _ensure_hf_local_dir(self, family: str) -> Path:
        dst = self.cfg.local_model_dir
        needed_tr = "transformer_ref" if family == "ref2va" else "transformer"
        has_core = (dst / "text_encoder").exists() and (dst / "vae").exists() and (dst / "audio_vae").exists()
        has_tr = (dst / needed_tr).exists()

        if has_core and has_tr:
            return dst

        from huggingface_hub import snapshot_download

        allow_patterns = [
            "model_index.json",
            "modular_model_index.json",
            "processor/*",
            "tokenizer/*",
            "scheduler/*",
            "audio_scheduler/*",
        ]
        if not has_core:
            allow_patterns += ["text_encoder/*", "vae/*", "audio_vae/*"]
        if not has_tr:
            allow_patterns.append(f"{needed_tr}/*")

        size_hint = "~62 GB (补充 Ref2VA 分支)" if (has_core and not has_tr) else "~134 GB (核心 + FL2VA)"
        self.model_state = "downloading"
        self.model_status_msg = f"正在从 Hugging Face 8 线程高速拉取到本地 NVMe ({size_hint})..."
        print(f"[engine] {self.model_status_msg}", flush=True)
        dst.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        snapshot_download(
            repo_id=REPO_ID,
            local_dir=str(dst),
            allow_patterns=allow_patterns,
            max_workers=8,
        )
        print(f"[engine] HF download ({family}) finished in {(time.time() - t0)/60:.1f} min", flush=True)
        return dst

    def _warmup_module_in_ram(self, module: Any, label: str, status_cb=None):
        """Force mmap-backed safetensors pages into physical RAM (zero extra memory allocation)
        so the first inference never stalls on cold disk page faults.
        """
        if module is None:
            return
        import torch

        t0 = time.time()
        msg = f"正在将 {label} 预热驻留至物理内存 (消除首次读盘冷启动)..."
        self.model_status_msg = msg
        if status_cb:
            status_cb(msg)
        print(f"[engine] {msg}", flush=True)

        touched_bytes = 0
        with torch.no_grad():
            for t in list(module.parameters()) + list(module.buffers()):
                if t is None or t.device.type != "cpu" or t.numel() == 0:
                    continue
                nbytes = t.numel() * t.element_size()
                touched_bytes += nbytes
                # Touch 1 byte per 4KB OS page using zero-copy strided view
                flat = t.detach().contiguous().view(torch.uint8).reshape(-1) if t.is_contiguous() else t.detach().reshape(-1).view(torch.uint8)
                _ = int(flat[::4096].sum().item())

        dt = time.time() - t0
        gb = touched_bytes / (1024 ** 3)
        bw = gb / max(dt, 0.01)
        print(f"[engine] Warmed {label} ({gb:.2f} GB) into physical RAM in {dt:.1f}s ({bw:.2f} GB/s)", flush=True)

    def _unload_transformer_only(self, tr_name: str):
        """Unload ONLY the specified 61.7 GB transformer (`transformer` or `transformer_ref`),
        preserving the 72.4 GB shared `text_encoder + vae + audio_vae` permanently in RAM.
        """
        if self.pipe is None:
            return
        old_comp = getattr(self.pipe, tr_name, None)
        if old_comp is None:
            return
        print(f"[engine] Hot-unloading '{tr_name}' (keeping 72.4 GB shared components in RAM)...", flush=True)
        comp_id = f"{tr_name}_{id(old_comp)}"
        try:
            old_comp.to("cpu")
        except Exception:
            pass
        if self.manager is not None and comp_id in getattr(self.manager, "components", {}):
            self.manager.remove(comp_id)
        try:
            self.pipe.update_components(**{tr_name: None})
        except Exception:
            setattr(self.pipe, tr_name, None)
        del old_comp
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def ensure_workflow_loaded(self, family: str, status_cb=None):
        """Plan Alpha loader:
        - Loads 72.4 GB shared components (`text_encoder`, `vae`, `audio_vae`, `tokenizer`,
          `processor`, `scheduler`, `audio_scheduler`) ONCE and keeps them permanently in RAM.
        - Hot-swaps ONLY the active 61.7 GB diffusion transformer (`transformer` <-> `transformer_ref`).
        - Actively faults mmap weights into physical RAM during startup/switch to avoid first-run stalls.
        """
        with self.model_lock:
            if self.loaded_family == family and (self.pipe is not None or self.cfg.mock):
                return

            if self.cfg.mock:
                self.model_state = "loading"
                self.model_status_msg = f"[MOCK] 正在加载 {family} 模拟管线..."
                if status_cb:
                    status_cb(self.model_status_msg)
                time.sleep(0.4)
                self.shared_loaded = True
                self.loaded_family = family
                self.model_state = "ready"
                self.active_model_dir = "[MOCK MODE]"
                self.ram_resident_summary = f"共享常驻 + {family.upper()} 就绪"
                self.model_status_msg = f"[MOCK] {family} 已常驻内存"
                self.last_load_sec = 0.4
                return

            t0 = time.time()
            model_dir = self._resolve_model_dir(family)
            self.active_model_dir = str(model_dir)

            import torch
            from diffusers import ComponentsManager, ModularPipeline

            target_tr = "transformer_ref" if family == "ref2va" else "transformer"
            other_tr = "transformer" if family == "ref2va" else "transformer_ref"

            self.model_state = "loading"

            # Phase 1: One-time initialization of pipeline + permanent 72.4 GB shared components
            if not self.shared_loaded or self.pipe is None:
                msg = f"首次启动：从 {model_dir} 加载 72.4 GB 共享组件（Qwen3-VL + VAE）并常驻内存..."
                self.model_status_msg = msg
                if status_cb:
                    status_cb(msg)
                print(f"[engine] {msg}", flush=True)

                manager = ComponentsManager()
                manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="6GB")
                entry = prepare_local_modular_entry(model_dir)
                pipe = ModularPipeline.from_pretrained(
                    entry,
                    components_manager=manager,
                    local_files_only=True,
                )
                shared_names = [
                    "text_encoder",
                    "tokenizer",
                    "processor",
                    "vae",
                    "audio_vae",
                    "scheduler",
                    "audio_scheduler",
                ]
                pipe.load_components(names=shared_names, dtype=torch.bfloat16)

                self._warmup_module_in_ram(getattr(pipe, "text_encoder", None), "Qwen3-VL-32B (62.1 GB)", status_cb)
                self._warmup_module_in_ram(getattr(pipe, "vae", None), "Visual VAE (9.7 GB)", status_cb)
                self._warmup_module_in_ram(getattr(pipe, "audio_vae", None), "Audio VAE (0.6 GB)", status_cb)

                self.manager = manager
                self.pipe = pipe
                self.shared_loaded = True
            else:
                # Re-point symlink entry in case model_dir gained newly downloaded transformer_ref
                prepare_local_modular_entry(model_dir)

            # Phase 2: Unload ONLY the inactive 61.7 GB transformer (keep 72.4 GB shared in RAM!)
            self._unload_transformer_only(other_tr)

            # Phase 3: Load ONLY the target 61.7 GB transformer and warm it into physical RAM
            if getattr(self.pipe, target_tr, None) is None:
                msg = f"保留 72.4 GB 共享常驻，正在热加载 {target_tr} (61.7 GB BF16) 到内存..."
                self.model_status_msg = msg
                if status_cb:
                    status_cb(msg)
                print(f"[engine] {msg}", flush=True)
                self.pipe.load_components(names=[target_tr], dtype=torch.bfloat16)
                self._warmup_module_in_ram(getattr(self.pipe, target_tr, None), f"{target_tr} (61.7 GB)", status_cb)

            # Ensure auto CPU offload with 6GB reserve is active for all registered components
            self.manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="6GB")

            self.loaded_family = family
            self.last_load_sec = round(time.time() - t0, 1)
            self.model_state = "ready"
            self.ram_resident_summary = f"共享72G常驻 + {family.upper()}已预热"
            self.model_status_msg = (
                f"方案α就绪：共享 72.4 GB 永驻内存 + {family.upper()} 61.7 GB 已预热"
                f"（本次耗时 {self.last_load_sec}s）"
            )
            print(f"[engine] {self.model_status_msg}", flush=True)

    def submit_batch(self, req: GenerateRequest) -> list[JobRecord]:
        if req.resolution not in ASPECT_RESOLUTIONS:
            raise HTTPException(400, f"不支持的画质分辨率: {req.resolution}")
        if req.aspect_ratio not in ASPECT_RESOLUTIONS[req.resolution]:
            raise HTTPException(400, f"不支持的画幅比例: {req.aspect_ratio}")
        if req.duration not in DURATION_FRAMES:
            raise HTTPException(400, f"不支持的时长档位: {req.duration}")

        base_w, base_h = ASPECT_RESOLUTIONS[req.resolution][req.aspect_ratio]
        out_w, out_h = compute_target_size(base_w, base_h, req.post_res) if req.post_res != "native" else (base_w, base_h)
        num_frames = DURATION_FRAMES[req.duration]
        steps = req.custom_steps if req.custom_steps else QUALITY_STEPS.get(req.quality, 50)
        steps = max(15, min(60, int(steps)))

        if req.mode == "fl2va":
            if not req.first_frame_id and not req.last_frame_id:
                raise HTTPException(400, "首尾帧模式至少需要上传首帧或尾帧图片")
        elif req.mode == "ref2va":
            if not req.reference_ids:
                raise HTTPException(400, "视频参考/编辑模式至少需要添加 1 个参考图片或视频")
            kinds = []
            for rid in req.reference_ids:
                if rid not in self.assets:
                    raise HTTPException(400, f"找不到参考素材 ID: {rid}")
                kinds.append(self.assets[rid].kind)
            if all(k == "audio" for k in kinds):
                raise HTTPException(400, "MiniMax-H3 要求参考素材不能只有音频，请至少包含 1 张图片或 1 段视频")
            if kinds.count("image") > 9 or kinds.count("video") > 3 or kinds.count("audio") > 3 or len(kinds) > 12:
                raise HTTPException(400, "参考素材超出上限（最多 9 图 / 3 视频 / 3 音频，总计不超过 12 个）")

        batch_id = uuid.uuid4().hex[:8]
        created: list[JobRecord] = []
        base_seed = req.seed if (req.seed is not None and req.seed >= 0) else None

        with self.lock:
            for idx in range(req.num_samples):
                card_seed = (base_seed + idx) if base_seed is not None else random.randint(0, 2**31 - 1)
                job_id = f"{batch_id}_{idx + 1}"
                job = JobRecord(
                    id=job_id,
                    batch_id=batch_id,
                    card_index=idx + 1,
                    batch_size=req.num_samples,
                    mode=req.mode,
                    prompt=req.prompt.strip(),
                    resolution=req.resolution,
                    aspect_ratio=req.aspect_ratio,
                    width=out_w,
                    height=out_h,
                    fps=float(req.post_fps),
                    duration=req.duration,
                    num_frames=num_frames,
                    quality=req.quality,
                    steps=steps,
                    seed=card_seed,
                    first_frame_id=req.first_frame_id,
                    last_frame_id=req.last_frame_id,
                    reference_ids=list(req.reference_ids),
                    post_res=req.post_res,
                    post_fps=req.post_fps,
                    sr_model=req.sr_model,
                    vfi_model=req.vfi_model,
                    total_steps=steps,
                )
                self.jobs[job_id] = job
                self.job_order.insert(0, job_id)
                self.cancel_flags[job_id] = threading.Event()
                self.job_queue.put(job_id)
                created.append(job)

        self._save_state()
        return created

    def submit_enhance(self, req: EnhanceRequest) -> JobRecord:
        """Queue a 2nd-pass Super-Resolution + Frame Interpolation job on an existing video card or uploaded video."""
        if req.post_res == "native" and req.post_fps <= 24:
            raise HTTPException(400, "请至少选择一项增强（目标画质 1080p/1440p/2160p 或 目标帧率 30/50/60 FPS）")

        src_path = None
        src_prompt = ""
        src_aspect = "16:9"
        src_duration = "5s"
        src_seed = -1

        with self.lock:
            if req.source_job_id:
                sj = self.jobs.get(req.source_job_id)
                if not sj or sj.status != "completed" or not sj.output_path or not os.path.isfile(sj.output_path):
                    raise HTTPException(404, "找不到对应的已完成源视频卡片")
                src_path = sj.output_path
                src_prompt = f"[二采增强 ← {sj.id}] {sj.prompt}"
                src_aspect = sj.aspect_ratio
                src_duration = sj.duration
                src_seed = sj.seed
            elif req.source_asset_id:
                sa = self.assets.get(req.source_asset_id)
                if not sa or sa.kind != "video" or not os.path.isfile(sa.path):
                    raise HTTPException(404, "找不到上传的视频素材")
                src_path = sa.path
                src_prompt = f"[外部视频增强] {sa.filename}"
            else:
                raise HTTPException(400, "必须提供 source_job_id 或 source_asset_id")

        if self.cfg.mock:
            in_w, in_h, src_fps = 1344, 768, 24.0
        else:
            info = probe_video(src_path)
            in_w, in_h, src_fps = info["width"], info["height"], info["fps"]

        out_w, out_h = compute_target_size(in_w, in_h, req.post_res) if req.post_res != "native" else (in_w, in_h)
        out_fps = float(req.post_fps) if req.post_fps > 0 else src_fps

        batch_id = uuid.uuid4().hex[:8]
        job_id = f"enh_{batch_id}"
        job = JobRecord(
            id=job_id,
            batch_id=batch_id,
            card_index=1,
            batch_size=1,
            mode="enhance",
            prompt=src_prompt,
            resolution=req.post_res if req.post_res != "native" else f"{min(in_w, in_h)}p",
            aspect_ratio=src_aspect,
            width=out_w,
            height=out_h,
            fps=out_fps,
            duration=src_duration,
            num_frames=0,
            quality="hd",
            steps=0,
            seed=src_seed,
            post_res=req.post_res,
            post_fps=req.post_fps,
            sr_model=req.sr_model,
            vfi_model=req.vfi_model,
            source_job_id=req.source_job_id,
            source_asset_id=req.source_asset_id,
            total_steps=100,
            stage_message="等待二采超分/插帧队列...",
        )

        with self.lock:
            self.jobs[job_id] = job
            self.job_order.insert(0, job_id)
            self.cancel_flags[job_id] = threading.Event()
            self.job_queue.put(job_id)

        self._save_state()
        return job

    def cancel_job(self, job_id: str) -> JobRecord:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise HTTPException(404, "任务不存在")
            if job.status in ("completed", "failed", "cancelled"):
                return job
            ev = self.cancel_flags.get(job_id)
            if ev:
                ev.set()
            if job.status == "queued":
                job.status = "cancelled"
                job.stage_message = "已取消排队"
                job.finished_at = time.time()
            else:
                job.stage_message = "正在请求中断..."
        self._save_state()
        return job

    def _worker_loop(self):
        while True:
            job_id = self.job_queue.get()
            try:
                job = self.jobs.get(job_id)
                if not job or job.status == "cancelled":
                    continue
                ev = self.cancel_flags.get(job_id)
                if ev and ev.is_set():
                    job.status = "cancelled"
                    job.stage_message = "已取消"
                    job.finished_at = time.time()
                    self._save_state()
                    continue
                self._execute_job(job, ev)
            except Exception as e:
                print(f"[worker] Unhandled error in job {job_id}: {e}", flush=True)
            finally:
                self.job_queue.task_done()

    def _execute_job(self, job: JobRecord, cancel_ev: Optional[threading.Event]):
        job.started_at = time.time()
        ts = time.strftime("%Y%m%d_%H%M%S")
        res_tag = job.post_res if job.post_res != "native" else job.resolution
        fps_tag = f"{int(round(job.fps))}fps"
        out_name = f"h3_{job.mode}_{res_tag}_{fps_tag}_{ts}_{job.id}.mp4"
        out_path = self.cfg.outputs_dir / out_name

        try:
            if job.mode == "enhance":
                self._run_enhance_job(job, out_path, cancel_ev)
            else:
                job.status = "preparing"
                target_family = "ref2va" if job.mode == "ref2va" else "fl2va"
                job.stage_message = f"检查/加载 {target_family} 模型..."
                self.ensure_workflow_loaded(
                    target_family,
                    status_cb=lambda msg: setattr(job, "stage_message", msg),
                )
                if cancel_ev and cancel_ev.is_set():
                    raise GenerationCancelled("用户取消了任务")

                if self.cfg.mock:
                    self._run_mock_job(job, out_path, cancel_ev)
                else:
                    self._run_real_job(job, out_path, cancel_ev)

            job.output_path = str(out_path)
            job.output_filename = out_name
            job.output_size_mb = round(out_path.stat().st_size / (1024 ** 2), 2)
            job.finished_at = time.time()
            job.elapsed_sec = round(job.finished_at - job.started_at, 1)
            job.progress = 100.0
            job.status = "completed"
            job.stage_message = f"完成 ({job.width}×{job.height} @ {int(round(job.fps))}FPS · {job.elapsed_sec}s)"
        except (GenerationCancelled, PostProcessCancelled):
            job.status = "cancelled"
            job.stage_message = "已中断取消"
            job.finished_at = time.time()
            job.elapsed_sec = round(job.finished_at - job.started_at, 1)
        except Exception as e:
            import traceback

            traceback.print_exc()
            job.status = "failed"
            job.error = str(e)
            job.stage_message = f"失败: {e}"
            job.finished_at = time.time()
            job.elapsed_sec = round(job.finished_at - job.started_at, 1)
        finally:
            self._save_state()

    def _run_enhance_job(self, job: JobRecord, out_path: Path, cancel_ev: Optional[threading.Event]):
        src_path = None
        if job.source_job_id and job.source_job_id in self.jobs:
            src_path = self.jobs[job.source_job_id].output_path
        elif job.source_asset_id and job.source_asset_id in self.assets:
            src_path = self.assets[job.source_asset_id].path
        if not src_path or not os.path.isfile(src_path):
            raise RuntimeError("源视频文件已不存在")

        job.status = "enhancing"
        if self.cfg.mock:
            for pct in (20.0, 50.0, 80.0, 95.0):
                if cancel_ev and cancel_ev.is_set():
                    raise PostProcessCancelled("cancelled")
                job.progress = pct
                job.stage_message = f"[MOCK] 二采增强 ({job.post_res} @ {job.post_fps}FPS) {int(pct)}%"
                time.sleep(0.08)
            shutil.copyfile(src_path, out_path)
            job.peak_vram_gb = 6.2
            return

        def on_prog(p: float, msg: str):
            job.progress = p
            job.stage_message = msg

        res = enhance_video(
            input_path=src_path,
            output_path=str(out_path),
            target_res=job.post_res,
            target_fps=job.post_fps,
            sr_model=job.sr_model,
            vfi_model=job.vfi_model,
            device="cuda",
            cancel_ev=cancel_ev,
            progress_cb=on_prog,
        )
        job.width = res["width"]
        job.height = res["height"]
        job.fps = float(res["fps"])

    def _run_mock_job(self, job: JobRecord, out_path: Path, cancel_ev: Optional[threading.Event]):
        job.status = "running"
        for s in range(1, job.steps + 1):
            if cancel_ev and cancel_ev.is_set():
                raise GenerationCancelled("cancelled")
            job.current_step = s
            job.progress = round(s / job.steps * 75.0, 1)
            job.stage_message = f"[MOCK] 去噪推理 {s}/{job.steps} 步"
            time.sleep(0.02)

        if job.post_res != "native" or job.post_fps > 24:
            job.status = "enhancing"
            job.progress = 88.0
            job.stage_message = f"[MOCK] RIFE {job.post_fps}FPS + {job.sr_model} {job.post_res} 后处理..."
            time.sleep(0.15)

        job.status = "encoding"
        job.stage_message = "[MOCK] 封装 MP4 视频..."
        job.progress = 96.0
        sample_mp4 = BASE_DIR.parent / "minimax_h3_hutao.mp4"
        if sample_mp4.exists():
            shutil.copyfile(sample_mp4, out_path)
        else:
            out_path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
        job.peak_vram_gb = 42.5

    def _run_real_job(self, job: JobRecord, out_path: Path, cancel_ev: Optional[threading.Event]):
        import torch
        from diffusers.utils import load_image

        base_w, base_h = ASPECT_RESOLUTIONS[job.resolution][job.aspect_ratio]
        need_post = job.post_res != "native" or job.post_fps > 24
        denoise_weight = 65.0 if need_post else 80.0

        call_kwargs: dict[str, Any] = {
            "prompt": job.prompt,
            "num_frames": job.num_frames,
            "height": base_h,
            "width": base_w,
            "num_inference_steps": job.steps,
            "generator": torch.Generator("cpu").manual_seed(job.seed),
            "output": ["videos", "audio", "sampling_rate"],
        }

        if job.mode == "fl2va":
            if job.first_frame_id and job.first_frame_id in self.assets:
                call_kwargs["image"] = load_image(self.assets[job.first_frame_id].path)
            if job.last_frame_id and job.last_frame_id in self.assets:
                call_kwargs["last_image"] = load_image(self.assets[job.last_frame_id].path)
        elif job.mode == "ref2va":
            from diffusers.modular_pipelines.minimax_h3 import (
                MiniMaxH3AudioReference,
                MiniMaxH3ImageReference,
                MiniMaxH3VideoReference,
            )

            refs = []
            for rid in job.reference_ids:
                asset = self.assets[rid]
                if asset.kind == "image":
                    refs.append(MiniMaxH3ImageReference.from_file(asset.path))
                elif asset.kind == "video":
                    refs.append(MiniMaxH3VideoReference.from_file(asset.path))
                elif asset.kind == "audio":
                    refs.append(MiniMaxH3AudioReference.from_file(asset.path))
            call_kwargs["references"] = refs

        job.status = "running"
        job.stage_message = "准备从内存向显存搬运 Qwen3-VL-32B 编码提示词..."
        job.progress = 5.0

        # Granular stage hooks (PyTorch standard hooks + scheduler.step observer)
        hook_handles = []
        te_mod = getattr(self.pipe, "text_encoder", None)
        tr_name = "transformer_ref" if job.mode == "ref2va" else "transformer"
        tr_mod = getattr(self.pipe, tr_name, None)
        step_counter = {"n": 0, "tr_started": False}

        if te_mod is not None and hasattr(te_mod, "register_forward_pre_hook"):
            def _on_te_pre(_mod, _inp):
                job.progress = 6.0
                job.stage_message = "正在用 Qwen3-VL-32B (已驻留内存→显存) 编码提示词与条件..."

            def _on_te_post(_mod, _inp, _out):
                job.progress = 8.0
                job.stage_message = f"提示词编码完成，正在从内存将 33B {tr_name} 搬入显存..."

            hook_handles.append(te_mod.register_forward_pre_hook(_on_te_pre))
            hook_handles.append(te_mod.register_forward_hook(_on_te_post))

        if tr_mod is not None and hasattr(tr_mod, "register_forward_pre_hook"):
            def _on_tr_pre(_mod, _inp):
                if not step_counter["tr_started"]:
                    step_counter["tr_started"] = True
                    job.progress = 9.0
                    job.stage_message = f"33B {tr_name} 已入显存，正在执行第 1/{job.steps} 步去噪..."

            hook_handles.append(tr_mod.register_forward_pre_hook(_on_tr_pre))

        orig_step = None
        sched = getattr(self.pipe, "scheduler", None)
        if sched is not None and hasattr(sched, "step"):
            orig_step = sched.step

            def wrapped_step(*args, **kwargs):
                if cancel_ev and cancel_ev.is_set():
                    raise GenerationCancelled("cancelled")
                res = orig_step(*args, **kwargs)
                step_counter["n"] += 1
                n = min(step_counter["n"], job.steps)
                job.current_step = n
                job.progress = round(9.0 + (n / max(job.steps, 1)) * denoise_weight, 1)
                job.stage_message = f"正在生成原生视频与立体声 ({n}/{job.steps} 步)..."
                return res

            sched.step = wrapped_step

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        try:
            results = self.pipe(**call_kwargs)
        finally:
            for h in hook_handles:
                try:
                    h.remove()
                except Exception:
                    pass
            if sched is not None and orig_step is not None:
                sched.step = orig_step

        if torch.cuda.is_available():
            job.peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

        job.status = "encoding"
        job.progress = 76.0 if need_post else 92.0
        job.stage_message = "正在封装原生 24FPS 视频与 32kHz 立体声音轨..."

        videos = results["videos"]
        video = videos[0] if isinstance(videos, (list, tuple)) else videos
        audio = results.get("audio")
        sampling_rate = results.get("sampling_rate", 32000)

        if not need_post:
            save_video_with_audio(video, audio, sampling_rate, str(out_path), fps=24)
            job.width, job.height, job.fps = base_w, base_h, 24.0
            return

        # Save raw 24fps clip temporarily, then run AI VFI + SR directly onto final out_path
        raw_path = out_path.with_suffix(".raw24.mp4")
        try:
            save_video_with_audio(video, audio, sampling_rate, str(raw_path), fps=24)
            job.status = "enhancing"

            def on_post_prog(p: float, msg: str):
                job.progress = round(76.0 + (p / 100.0) * 23.0, 1)
                job.stage_message = msg

            enh = enhance_video(
                input_path=str(raw_path),
                output_path=str(out_path),
                target_res=job.post_res,
                target_fps=job.post_fps,
                sr_model=job.sr_model,
                vfi_model=job.vfi_model,
                device="cuda",
                cancel_ev=cancel_ev,
                progress_cb=on_post_prog,
            )
            job.width = enh["width"]
            job.height = enh["height"]
            job.fps = float(enh["fps"])
        finally:
            if raw_path.exists():
                try:
                    raw_path.unlink()
                except OSError:
                    pass

    def get_system_stats(self) -> dict[str, Any]:
        gpu_name = "Mock GPU (96 GB)" if self.cfg.mock else "N/A"
        vram_used = 0.0
        vram_total = 96.0 if self.cfg.mock else 0.0
        ram_used = 0.0
        ram_total = 0.0
        ram_mapped = 0.0
        ram_cached = 0.0
        disk_free = round(shutil.disk_usage(self.cfg.work_dir).free / (1024 ** 3), 1)
        disk_total = round(shutil.disk_usage(self.cfg.work_dir).total / (1024 ** 3), 1)

        if not self.cfg.mock:
            try:
                import torch

                if torch.cuda.is_available():
                    props = torch.cuda.get_device_properties(0)
                    gpu_name = props.name
                    vram_total = round(props.total_memory / (1024 ** 3), 1)
                    vram_used = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
            except Exception:
                pass

        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                mem = {}
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        mem[parts[0].rstrip(":")] = int(parts[1])
                if "MemTotal" in mem and "MemAvailable" in mem:
                    ram_total = round(mem["MemTotal"] / (1024 ** 2), 1)
                    ram_used = round((mem["MemTotal"] - mem["MemAvailable"]) / (1024 ** 2), 1)
                    ram_mapped = round(mem.get("Mapped", 0) / (1024 ** 2), 1)
                    ram_cached = round(mem.get("Cached", 0) / (1024 ** 2), 1)
        except Exception:
            pass

        with self.lock:
            queued_cnt = sum(1 for j in self.jobs.values() if j.status == "queued")
            running_cnt = sum(1 for j in self.jobs.values() if j.status in ("preparing", "running", "enhancing", "encoding"))

        return {
            "gpu_name": gpu_name,
            "vram_used_gb": vram_used,
            "vram_total_gb": vram_total,
            "ram_used_gb": ram_used,
            "ram_mapped_gb": ram_mapped,
            "ram_cached_gb": ram_cached,
            "ram_total_gb": ram_total,
            "disk_free_gb": disk_free,
            "disk_total_gb": disk_total,
            "model_source": self.cfg.model_source,
            "active_model_dir": self.active_model_dir,
            "loaded_family": self.loaded_family,
            "model_state": self.model_state,
            "model_status_msg": self.model_status_msg,
            "ram_resident_summary": self.ram_resident_summary,
            "shared_loaded": self.shared_loaded,
            "last_load_sec": self.last_load_sec,
            "drive_mounted": self.cfg.drive_mounted(),
            "drive_output_dir": str(self.cfg.drive_output_dir),
            "queued_jobs": queued_cnt,
            "running_jobs": running_cnt,
            "mock_mode": self.cfg.mock,
            "postprocess_ready": True,
        }


# ---------- Pydantic Request Models ----------

class LoginRequest(BaseModel):
    token: str


class GenerateRequest(BaseModel):
    mode: Literal["t2va", "fl2va", "ref2va"] = "t2va"
    prompt: str = Field(..., min_length=1, max_length=12000)
    resolution: Literal["480p", "768p"] = "768p"
    aspect_ratio: Literal["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"] = "16:9"
    duration: Literal["5s", "7s", "10s", "12s", "15s"] = "5s"
    quality: Literal["fast", "balanced", "hd"] = "hd"
    custom_steps: Optional[int] = Field(default=None, ge=15, le=60)
    num_samples: int = Field(default=1, ge=1, le=8)
    seed: int = -1
    first_frame_id: Optional[str] = None
    last_frame_id: Optional[str] = None
    reference_ids: list[str] = Field(default_factory=list)
    # Optional integrated 2nd-pass upscale & frame interpolation
    post_res: Literal["native", "1080p", "1440p", "2160p"] = "native"
    post_fps: Literal[24, 30, 50, 60] = 24
    sr_model: Literal["realesrgan_anime", "realesrgan_x2", "realesrgan_x4", "lanczos"] = "realesrgan_anime"
    vfi_model: Literal["rife", "ffmpeg_mci"] = "rife"


class EnhanceRequest(BaseModel):
    source_job_id: Optional[str] = None
    source_asset_id: Optional[str] = None
    post_res: Literal["native", "1080p", "1440p", "2160p"] = "2160p"
    post_fps: Literal[24, 30, 50, 60] = 60
    sr_model: Literal["realesrgan_anime", "realesrgan_x2", "realesrgan_x4", "lanczos"] = "realesrgan_anime"
    vfi_model: Literal["rife", "ffmpeg_mci"] = "rife"


class PreloadRequest(BaseModel):
    family: Literal["fl2va", "ref2va"]


def create_app(cfg: StudioConfig) -> FastAPI:
    app = FastAPI(title="MiniMax-H3 Studio", docs_url=None, redoc_url=None)
    engine = MiniMaxH3Engine(cfg)

    def _extract_token(request: Request) -> Optional[str]:
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            return auth_header[7:].strip()
        cookie_tok = request.cookies.get("h3_studio_token")
        if cookie_tok:
            return cookie_tok.strip()
        query_tok = request.query_params.get("token")
        if query_tok:
            return query_tok.strip()
        return None

    def _is_valid_token(tok: Optional[str]) -> bool:
        return bool(tok) and hmac.compare_digest(tok, cfg.token)

    def require_auth(request: Request):
        if not _is_valid_token(_extract_token(request)):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="未授权：请先使用本次会话的临时 TOKEN 登录",
            )

    @app.get("/", response_class=HTMLResponse)
    def index():
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>Missing static/index.html</h1>", status_code=500)
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health():
        return {"ok": True, "service": "minimax-h3-studio"}

    @app.get("/api/auth/status")
    def auth_status(request: Request):
        return {"authenticated": _is_valid_token(_extract_token(request))}

    @app.post("/api/auth/login")
    def login(body: LoginRequest, request: Request, response: Response):
        if not _is_valid_token(body.token.strip()):
            raise HTTPException(status_code=401, detail="令牌无效，请检查临时 TOKEN 是否复制完整")
        is_https = (
            request.url.scheme == "https"
            or request.headers.get("x-forwarded-proto", "").lower() == "https"
        )
        response.set_cookie(
            key="h3_studio_token",
            value=cfg.token,
            httponly=True,
            samesite="lax",
            secure=is_https,
            max_age=86400,
        )
        return {"authenticated": True}

    @app.post("/api/auth/logout")
    def logout(response: Response):
        response.delete_cookie("h3_studio_token")
        return {"authenticated": False}

    @app.get("/api/status", dependencies=[Depends(require_auth)])
    def get_status():
        return {
            "system": engine.get_system_stats(),
            "presets": {
                "resolutions": ASPECT_RESOLUTIONS,
                "durations": DURATION_FRAMES,
                "qualities": QUALITY_STEPS,
            },
        }

    @app.post("/api/model/switch", dependencies=[Depends(require_auth)])
    def switch_model(body: PreloadRequest):
        if engine.model_state in ("downloading", "loading"):
            raise HTTPException(409, "模型正在下载或加载中，请稍候")
        threading.Thread(target=engine.ensure_workflow_loaded, args=(body.family,), daemon=True).start()
        return {"ok": True, "message": f"已在后台切换/加载 {body.family}"}

    @app.post("/api/upload", dependencies=[Depends(require_auth)])
    async def upload_media(
        file: UploadFile = File(...),
        kind: Literal["image", "video", "audio"] = Form(...),
    ):
        ext = Path(file.filename or "file.bin").suffix.lower()
        if not ext:
            ext = {"image": ".png", "video": ".mp4", "audio": ".wav"}[kind]
        asset_id = uuid.uuid4().hex[:10]
        safe_name = f"{asset_id}{ext}"
        dst = cfg.uploads_dir / safe_name

        size = 0
        with open(dst, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                size += len(chunk)

        asset = UploadedAsset(
            id=asset_id,
            kind=kind,
            filename=file.filename or safe_name,
            path=str(dst),
            size_bytes=size,
            created_at=time.time(),
        )
        with engine.lock:
            engine.assets[asset_id] = asset
        engine._save_state()
        return {
            "id": asset.id,
            "kind": asset.kind,
            "filename": asset.filename,
            "size_bytes": asset.size_bytes,
            "preview_url": f"/api/assets/{asset.id}",
        }

    @app.get("/api/assets/{asset_id}", dependencies=[Depends(require_auth)])
    def get_asset(asset_id: str):
        asset = engine.assets.get(asset_id)
        if not asset or not os.path.isfile(asset.path):
            raise HTTPException(404, "素材不存在")
        return FileResponse(asset.path, filename=asset.filename)

    @app.post("/api/jobs/{job_id}/promote-asset", dependencies=[Depends(require_auth)])
    def promote_job_to_asset(job_id: str):
        job = engine.jobs.get(job_id)
        if not job or job.status != "completed" or not job.output_path or not os.path.isfile(job.output_path):
            raise HTTPException(404, "视频尚未完成或文件不存在")
        asset_id = uuid.uuid4().hex[:10]
        dst = cfg.uploads_dir / f"{asset_id}.mp4"
        shutil.copyfile(job.output_path, dst)
        asset = UploadedAsset(
            id=asset_id,
            kind="video",
            filename=job.output_filename or f"{job_id}.mp4",
            path=str(dst),
            size_bytes=dst.stat().st_size,
            created_at=time.time(),
        )
        with engine.lock:
            engine.assets[asset_id] = asset
        engine._save_state()
        return {
            "id": asset.id,
            "kind": asset.kind,
            "filename": asset.filename,
            "size_bytes": asset.size_bytes,
            "preview_url": f"/api/assets/{asset.id}",
        }

    @app.post("/api/generate", dependencies=[Depends(require_auth)])
    def generate(req: GenerateRequest):
        created = engine.submit_batch(req)
        return {
            "batch_id": created[0].batch_id,
            "count": len(created),
            "jobs": [j.to_public_dict() for j in created],
        }

    @app.post("/api/enhance", dependencies=[Depends(require_auth)])
    def enhance(req: EnhanceRequest):
        job = engine.submit_enhance(req)
        return {"job": job.to_public_dict()}

    @app.get("/api/jobs", dependencies=[Depends(require_auth)])
    def list_jobs():
        with engine.lock:
            items = [engine.jobs[jid].to_public_dict() for jid in engine.job_order if jid in engine.jobs]
        return {"jobs": items}

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(require_auth)])
    def cancel_job(job_id: str):
        job = engine.cancel_job(job_id)
        return {"job": job.to_public_dict()}

    @app.delete("/api/jobs/{job_id}", dependencies=[Depends(require_auth)])
    def delete_job(job_id: str):
        with engine.lock:
            job = engine.jobs.get(job_id)
            if not job:
                raise HTTPException(404, "任务不存在")
            if job.status in ("preparing", "running", "enhancing", "encoding"):
                raise HTTPException(409, "任务正在执行，请先取消")
            if job.output_path and os.path.isfile(job.output_path):
                try:
                    os.remove(job.output_path)
                except OSError:
                    pass
            engine.jobs.pop(job_id, None)
            if job_id in engine.job_order:
                engine.job_order.remove(job_id)
        engine._save_state()
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/video", dependencies=[Depends(require_auth)])
    def stream_video(job_id: str):
        job = engine.jobs.get(job_id)
        if not job or not job.output_path or not os.path.isfile(job.output_path):
            raise HTTPException(404, "视频文件不存在")
        return FileResponse(job.output_path, media_type="video/mp4")

    @app.get("/api/jobs/{job_id}/download", dependencies=[Depends(require_auth)])
    def download_video(job_id: str):
        job = engine.jobs.get(job_id)
        if not job or not job.output_path or not os.path.isfile(job.output_path):
            raise HTTPException(404, "视频文件不存在")
        return FileResponse(
            job.output_path,
            media_type="video/mp4",
            filename=job.output_filename or f"{job_id}.mp4",
        )

    @app.post("/api/jobs/{job_id}/save-drive", dependencies=[Depends(require_auth)])
    def save_to_drive(job_id: str):
        job = engine.jobs.get(job_id)
        if not job or not job.output_path or not os.path.isfile(job.output_path):
            raise HTTPException(404, "视频文件不存在")
        if not cfg.drive_mounted():
            raise HTTPException(
                400,
                "当前会话未挂载 Google Drive（启动时未点云盘授权），请先点击「下载到本地」保存。",
            )
        cfg.drive_output_dir.mkdir(parents=True, exist_ok=True)
        fname = job.output_filename or f"{job_id}.mp4"
        dst = cfg.drive_output_dir / fname
        tmp_dst = dst.with_name(fname + ".tmp")
        shutil.copyfile(job.output_path, tmp_dst)
        os.replace(tmp_dst, dst)
        try:
            os.sync()
        except AttributeError:
            pass
        job.saved_to_drive = True
        job.drive_path = str(dst)
        engine._save_state()
        return {"ok": True, "drive_path": str(dst), "job": job.to_public_dict()}

    return app


def main():
    parser = argparse.ArgumentParser(description="MiniMax-H3 FastAPI Studio Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--token", default=os.environ.get("STUDIO_TOKEN", ""))
    parser.add_argument("--model-source", choices=["hf", "drive", "auto"], default="hf")
    parser.add_argument("--local-model-dir", default="/content/MiniMax-H3")
    parser.add_argument("--drive-model-dir", default="/content/drive/MyDrive/MiniMax-H3")
    parser.add_argument("--drive-output-dir", default="/content/drive/MyDrive/MiniMax-H3-outputs")
    parser.add_argument("--work-dir", default="/content/h3_studio_work")
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Run without GPU for local testing")
    args = parser.parse_args()

    token = args.token.strip() or secrets.token_urlsafe(24)
    print(f"STUDIO_AUTH_TOKEN={token}", flush=True)

    cfg = StudioConfig(
        token=token,
        model_source=args.model_source,
        local_model_dir=args.local_model_dir,
        drive_model_dir=args.drive_model_dir,
        drive_output_dir=args.drive_output_dir,
        work_dir=args.work_dir,
        mock=args.mock,
        preload=not args.no_preload,
    )

    import uvicorn

    app = create_app(cfg)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
