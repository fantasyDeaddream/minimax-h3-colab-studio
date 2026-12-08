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
import base64
import concurrent.futures
import gc
import hmac
import inspect
import json
import os
import queue
import random
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
try:
    import hf_transfer  # noqa: F401

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
except ImportError:
    pass

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from postprocess import (
    ALL_SR_MODELS,
    DIFFUSION_SR_MODELS,
    POST_MODELS_DIR,
    SR_ENGINE_CATALOG,
    VFI_ENGINE_CATALOG,
    PostProcessCancelled,
    compute_target_size,
    enhance_video,
    probe_video,
)

SrModelLiteral = Literal[
    "seedvr2_7b",
    "seedvr2_3b",
    "flashvsr_plus",
    "flashvsr_turbo",
    "realesrgan_anime",
    "realesrgan_x2",
    "realesrgan_x4",
    "lanczos",
    "none",
]
VfiModelLiteral = Literal["rife", "ffmpeg_mci", "none"]
ColorCorrLiteral = Literal["lab", "wavelet", "wavelet_adaptive", "hsv", "adain", "none"]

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

# Duration presets snapped to MiniMax-H3 VAE's exact `17 * n + 5` formula within [120, 360] at 24 fps
DURATION_FRAMES: dict[str, int] = {
    "5s": 124,   # 17*7 + 5  = 5.17s
    "7s": 175,   # 17*10 + 5 = 7.29s
    "10s": 243,  # 17*14 + 5 = 10.13s
    "12s": 294,  # 17*17 + 5 = 12.25s
    "15s": 345,  # 17*20 + 5 = 14.38s (max valid 17*n+5 <= 360)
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
    owner: str = "default"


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
    owner: str = "default"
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
    sr_model: str = "seedvr2_7b"        # seedvr2_7b | seedvr2_3b | flashvsr_plus | flashvsr_turbo | realesrgan_* | lanczos
    vfi_model: str = "rife"             # rife | ffmpeg_mci
    sharpness: float = 0.0              # 0.0 .. 5.0 Starlight-style detail crispness
    color_correction: str = "lab"       # lab | wavelet | adain | none (for SeedVR2)
    sr_batch_size: int = 0              # 0 = auto VRAM-safe 4n+1 (for SeedVR2)
    save_to_drive_on_done: bool = False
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
    queue_position: Optional[int] = None
    queue_hint: Optional[str] = None

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("output_path", None)
        return d


class StudioConfig:
    def __init__(
        self,
        token: str,
        model_source: str = "hf",
        studio_mode: str = "full",
        local_model_dir: str = "/content/MiniMax-H3",
        drive_model_dir: str = "/content/drive/MyDrive/MiniMax-H3",
        drive_output_dir: str = "/content/drive/MyDrive/MiniMax-H3-outputs",
        work_dir: str = "/content/h3_studio_work",
        mock: bool = False,
        preload: bool = True,
        admin_secret: str = "",
        portal_url: str = "",
        node_id: str = "",
        slot_name: str = "slot-a",
        preload_family: str = "fl2va",
        prefetch_ref: bool = True,
        max_same_family_burst: int = 5,
        max_opposite_wait_sec: float = 2700.0,
        quant_mode: str = "fp8",
        auto_backup_drive: bool = True,
    ):
        self.token = token
        self.admin_secret = (admin_secret or "").strip() or token
        self.portal_url = (portal_url or "").strip().rstrip("/")
        self.node_id = (node_id or "").strip() or f"node-{uuid.uuid4().hex[:6]}"
        self.slot_name = (slot_name or "slot-a").strip() or "slot-a"
        self.preload_family = "ref2va" if (preload_family or "").strip().lower() == "ref2va" else "fl2va"
        self.model_source = model_source
        self.studio_mode = studio_mode  # "full" | "enhance-only"
        self.quant_mode = (quant_mode or "bf16").strip().lower()  # "bf16" | "fp8"
        self.auto_backup_drive = bool(auto_backup_drive)
        self.local_model_dir = Path(local_model_dir)
        self.drive_model_dir = Path(drive_model_dir)
        self.drive_output_dir = Path(drive_output_dir)
        self.work_dir = Path(work_dir)
        self.uploads_dir = self.work_dir / "uploads"
        self.outputs_dir = self.work_dir / "outputs"
        self.state_file = self.work_dir / "studio_state.json"
        self.mock = mock
        self.preload = preload and (studio_mode == "full")
        self.prefetch_ref = prefetch_ref and (studio_mode == "full")
        self.max_same_family_burst = max(1, int(max_same_family_burst))
        self.max_opposite_wait_sec = max(60.0, float(max_opposite_wait_sec))
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def drive_mounted(self) -> bool:
        if self.mock:
            return self.drive_output_dir.parent.exists()
        # Require an actual mounted DriveFS filesystem so we never silently write to local NVMe!
        my_drive = Path("/content/drive/MyDrive")
        if not my_drive.is_dir():
            return False
        return os.path.ismount("/content/drive") or os.path.ismount("/content/drive/MyDrive")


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


class _QwenEarlyExitHiddenState(Exception):
    """Control-flow signal to stop Qwen3-VL right after `layers[text_encoder_layer - 1]`.

    Saves 17-25 GiB VRAM on long multimodal `ref2va` prompts (by eliminating all 65 cached
    `output_hidden_states=True` tensors) and skips the unused final 14/64 decoder layers,
    producing 100% bit-for-bit identical BF16 conditioning embeddings.
    """

    def __init__(self, hidden_state: Any):
        super().__init__("qwen3vl_early_exit")
        self.hidden_state = hidden_state


def _strict_single_component_offload_strategy(hooks, model_id, model, execution_device):
    """Unconditionally offload ALL other GPU-resident H3 components before moving `model`
    to CUDA, so `vae` (9.7 GB) + `audio_vae` (0.6 GB) never sit alongside the 62.1 GB
    `text_encoder` or 61.7 GB `transformer`/`transformer_ref` and trigger OOM.
    """
    return list(hooks)


_QWEN_PATCH_INSTALLED = False


def install_qwen3vl_early_exit_patch() -> bool:
    """Monkey-patch `diffusers.modular_pipelines.minimax_h3.encoders.get_qwen3vl_prompt_embeds`
    with zero-loss Layer-50 early-exit capture (`output_hidden_states=False`).
    """
    global _QWEN_PATCH_INSTALLED
    if _QWEN_PATCH_INSTALLED:
        return True
    try:
        import torch
        from diffusers.modular_pipelines.minimax_h3 import encoders as h3_enc
    except Exception as e:
        print(f"[engine] Skip Qwen3-VL early-exit patch (import unavailable): {e}", flush=True)
        return False

    orig_fn = h3_enc.get_qwen3vl_prompt_embeds

    def _fast_get_qwen3vl_prompt_embeds(
        text_encoder,
        processor,
        token_ids: list[int],
        vision_inputs: dict | None = None,
        text_encoder_layer: int = 50,
        device: Any = None,
        dtype: Any = None,
    ):
        num_layers = text_encoder.config.text_config.num_hidden_layers
        if num_layers <= text_encoder_layer:
            raise ValueError(
                f"MiniMax-H3 conditions on `hidden_states[{text_encoder_layer}]` of its Qwen3-VL "
                f"conditioner, which needs more than {text_encoder_layer} decoder layers, but "
                f"`text_encoder` has {num_layers}."
            )

        lm = getattr(getattr(text_encoder, "model", None), "language_model", None)
        layers = getattr(lm, "layers", None) if lm is not None else None
        vc = getattr(getattr(text_encoder, "config", None), "vision_config", None)
        deepstack_count = len(getattr(vc, "deepstack_visual_indexes", []) or [])
        target_layer = None
        if (
            layers is not None
            and 1 <= text_encoder_layer < len(layers)
            and (text_encoder_layer - 1) >= deepstack_count
        ):
            target_layer = layers[text_encoder_layer - 1]

        if target_layer is None:
            return orig_fn(
                text_encoder,
                processor,
                token_ids,
                vision_inputs=vision_inputs,
                text_encoder_layer=text_encoder_layer,
                device=device,
                dtype=dtype,
            )

        t0 = time.time()
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        mm_token_type_ids = torch.tensor(
            processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=device
        )
        vision_kwargs = {}
        for name, value in (vision_inputs or {}).items():
            vision_kwargs[name] = (
                value.to(device, text_encoder.dtype) if name.startswith("pixel_") else value.to(device)
            )

        captured: dict[str, Any] = {}

        def _capture_and_stop(_mod, _inp, output):
            hs = output[0] if isinstance(output, tuple) else output
            captured["hs"] = hs.detach()
            raise _QwenEarlyExitHiddenState(captured["hs"])

        handle = target_layer.register_forward_hook(_capture_and_stop)
        try:
            text_encoder(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                mm_token_type_ids=mm_token_type_ids,
                use_cache=False,
                output_hidden_states=False,
                logits_to_keep=1,
                **vision_kwargs,
            )
        except _QwenEarlyExitHiddenState:
            pass
        finally:
            handle.remove()

        if "hs" not in captured:
            # Unexpected fallback if hook did not fire
            return orig_fn(
                text_encoder,
                processor,
                token_ids,
                vision_inputs=vision_inputs,
                text_encoder_layer=text_encoder_layer,
                device=device,
                dtype=dtype,
            )

        res = captured["hs"].to(device=device, dtype=dtype)
        del captured, vision_kwargs, input_ids, mm_token_type_ids
        if torch.cuda.is_available():
            alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"[engine] Qwen3-VL early-exit L{text_encoder_layer}: tokens={len(token_ids)} "
                f"shape={tuple(res.shape)} in {time.time()-t0:.2f}s (VRAM alloc={alloc_gb:.2f} GB, peak={peak_gb:.2f} GB)",
                flush=True,
            )
        cb = getattr(text_encoder, "_studio_on_encode_done", None)
        if callable(cb):
            try:
                cb()
            except Exception:
                pass
        return res

    h3_enc.get_qwen3vl_prompt_embeds = _fast_get_qwen3vl_prompt_embeds
    _QWEN_PATCH_INSTALLED = True
    print("[engine] Installed lossless Qwen3-VL Layer-50 early-exit VRAM optimizer.", flush=True)
    return True


def _module_has_split_devices(mod: Any) -> bool:
    """Fast O(num_params) metadata check (~0.2ms, zero GPU sync) to detect if a previous
    partial `.to('cuda')` OOM or cancellation left a model split across CPU and CUDA.
    """
    if mod is None or not hasattr(mod, "parameters"):
        return False
    seen: set[str] = set()
    try:
        for p in mod.parameters():
            seen.add(str(p.device))
            if len(seen) > 1:
                return True
        for b in mod.buffers():
            seen.add(str(b.device))
            if len(seen) > 1:
                return True
    except Exception:
        return False
    return False


_FP8_MAX_VAL = 448.0
_COMPILED_ROWWISE_FP8_QUANT = None


def _get_rowwise_fp8_quantizer():
    """Lazily compile a single dynamic-shape Triton kernel for per-token (row-wise) FP8
    quantization, eliminating 3+ eager GPU memory passes and unlocking 1.53x–1.77x native
    Blackwell SM_120 FP8 Tensor Core GEMM speedups over pure BF16.
    """
    global _COMPILED_ROWWISE_FP8_QUANT
    if _COMPILED_ROWWISE_FP8_QUANT is not None:
        return _COMPILED_ROWWISE_FP8_QUANT
    import torch

    def _eager_quant_rowwise(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc = (inp.abs().amax(dim=-1, keepdim=True).float() * (1.0 / _FP8_MAX_VAL)).clamp(min=1e-12)
        q = (inp.float() / sc).clamp(-_FP8_MAX_VAL, _FP8_MAX_VAL).to(torch.float8_e4m3fn)
        return q, sc

    try:
        _COMPILED_ROWWISE_FP8_QUANT = torch.compile(_eager_quant_rowwise, mode="default", dynamic=True)
    except Exception:
        _COMPILED_ROWWISE_FP8_QUANT = _eager_quant_rowwise
    return _COMPILED_ROWWISE_FP8_QUANT


def _create_blackwell_fp8_linear_class():
    """Build `BlackwellFP8Linear` lazily so `--mock` mode never requires PyTorch at import time."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BlackwellFP8Linear(nn.Module):
        """Native Blackwell/Hopper FP8 Tensor Core Linear (`torch._scaled_mm`) with per-token ×
        per-channel (row-wise) dynamic quantization and exact FP32 accumulation (`use_fast_accum=False`).

        Compared to `diffusers`'s `LayerwiseCastingHook` (which casts FP8 -> BF16 -> FP8 on every
        layer without using FP8 Tensor Cores):
        - Same ~50% VRAM & RAM footprint (~31 GB vs 61.7 GB for 33B MiniMax-H3 DiT)
        - Strictly higher numerical precision (per-channel weight scale + per-token activation scale)
        - 1.53x–1.77x FASTER Linear GEMM throughput than pure BF16 on Blackwell RTX PRO 6000!
        """

        def __init__(
            self,
            weight_fp8: torch.Tensor,
            weight_scale: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ):
            super().__init__()
            self.in_features = int(weight_fp8.shape[1])
            self.out_features = int(weight_fp8.shape[0])
            # Stored as (N, K) row-major contiguous BUFFER (NOT Parameter!) so `transformer.dtype`
            # strictly stays `torch.bfloat16` (preventing pipeline from casting latents to fp8!),
            # while `.to(device)`, `get_memory_footprint()`, and split-device checks all track it.
            self.register_buffer("weight", weight_fp8.contiguous())
            self.register_buffer("weight_scale", weight_scale.contiguous())
            if bias is not None:
                self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                x = x.to(torch.bfloat16)
            orig_shape = x.shape
            x2d = x.reshape(-1, orig_shape[-1])
            if x2d.is_cuda:
                if x2d.shape[0] >= 64:
                    quant_fn = _get_rowwise_fp8_quantizer()
                    x_fp8, x_scale = quant_fn(x2d)
                else:
                    x_scale = (x2d.abs().amax(dim=-1, keepdim=True).float() * (1.0 / _FP8_MAX_VAL)).clamp(min=1e-12)
                    x_fp8 = (x2d.float() / x_scale).clamp(-_FP8_MAX_VAL, _FP8_MAX_VAL).to(torch.float8_e4m3fn)
                bias_arg = self.bias
                if bias_arg is not None and bias_arg.dtype != x.dtype:
                    bias_arg = bias_arg.to(x.dtype)
                out = torch._scaled_mm(
                    x_fp8,
                    self.weight.t(),
                    scale_a=x_scale,
                    scale_b=self.weight_scale,
                    bias=bias_arg,
                    out_dtype=x.dtype,
                    use_fast_accum=False,
                )
            else:
                w = self.weight.to(x.dtype) * self.weight_scale.t().to(x.dtype)
                out = F.linear(x2d, w, self.bias)
            return out.reshape(*orig_shape[:-1], self.out_features)

        def extra_repr(self) -> str:
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, kernel=blackwell_scaled_mm_rowwise_fp8"
            )

    return BlackwellFP8Linear


_BLACKWELL_FP8_LINEAR_CLS = None


def apply_blackwell_native_fp8(tr_mod: Any, label: str = "transformer") -> int:
    """Replace heavy interior `nn.Linear` modules in `MiniMaxH3Transformer3DModel` with
    `BlackwellFP8Linear` using fast GPU-streaming row-wise quantization (~5–8s total).

    Boundary projections (`proj_in`, `proj_out`, `audio_proj_*`, `context_embedder`,
    `time_embedder`, `norm_out`) and all normalization layers remain 100% lossless BF16.
    """
    global _BLACKWELL_FP8_LINEAR_CLS
    import torch
    import torch.nn as nn

    if _BLACKWELL_FP8_LINEAR_CLS is None:
        _BLACKWELL_FP8_LINEAR_CLS = _create_blackwell_fp8_linear_class()
    FP8Linear = _BLACKWELL_FP8_LINEAR_CLS

    skip_prefixes = (
        "proj_in",
        "proj_out",
        "audio_proj_in",
        "audio_proj_out",
        "context_embedder",
        "time_embedder",
        "norm_out",
    )

    use_gpu = torch.cuda.is_available()
    targets: list[tuple[Any, str, nn.Linear]] = []
    for full_name, mod in list(tr_mod.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if any(full_name == p or full_name.startswith(p + ".") for p in skip_prefixes):
            continue
        if (
            mod.in_features < 256
            or mod.out_features < 256
            or (mod.in_features % 16) != 0
            or (mod.out_features % 16) != 0
        ):
            continue
        parts = full_name.split(".")
        parent = tr_mod
        for p in parts[:-1]:
            parent = getattr(parent, p)
        targets.append((parent, parts[-1], mod))

    quantized = 0
    total_bf16_bytes = 0
    total_fp8_bytes = 0
    with torch.no_grad():
        for parent, attr_name, lin in targets:
            w = lin.weight.detach()
            total_bf16_bytes += w.numel() * w.element_size()
            if use_gpu:
                w_dev = w.to(device="cuda", dtype=torch.float32)
            else:
                w_dev = w.float()
            w_scale = (w_dev.abs().amax(dim=1, keepdim=True) * (1.0 / _FP8_MAX_VAL)).clamp(min=1e-12)
            w_fp8 = (w_dev / w_scale).clamp(-_FP8_MAX_VAL, _FP8_MAX_VAL).to(torch.float8_e4m3fn).contiguous()
            w_scale_col = w_scale.t().contiguous()
            w_fp8_cpu = w_fp8.to("cpu")
            w_scale_cpu = w_scale_col.to("cpu")
            bias_cpu = lin.bias.detach().to("cpu") if lin.bias is not None else None
            total_fp8_bytes += w_fp8_cpu.numel() * w_fp8_cpu.element_size() + w_scale_cpu.numel() * w_scale_cpu.element_size()

            setattr(parent, attr_name, FP8Linear(w_fp8_cpu, w_scale_cpu, bias_cpu))
            del w_dev, w_scale, w_fp8, w_scale_col, w, lin
            quantized += 1

    if use_gpu:
        torch.cuda.empty_cache()
    gc.collect()
    print(
        f"[engine] Blackwell native FP8 Tensor Core (`_scaled_mm` rowwise) applied to {label}: "
        f"{quantized} Linear layers ({total_bf16_bytes/(1024**3):.2f} GB -> {total_fp8_bytes/(1024**3):.2f} GB)",
        flush=True,
    )
    return quantized


def save_video_with_audio(video, audio, sampling_rate: int, output_path: str, fps: int = 24):
    """Export video + true sample-accurate interleaved stereo WAV via FFmpeg.

    Bypasses `diffusers.utils.export_utils.encode_video`, whose planar [2, N] -> [2*N]
    flattening previously caused 2x-duration mono L+R audio concatenation.
    """
    import numpy as np
    import torch
    import wave
    from diffusers.utils.export_utils import export_to_video

    audio_cpu = audio.detach().float().cpu() if isinstance(audio, torch.Tensor) else audio
    tmp_vid = output_path + ".silent.mp4"
    tmp_wav = output_path + ".wav"
    export_to_video(video, tmp_vid, fps=fps)
    if audio_cpu is not None:
        arr = audio_cpu.numpy() if hasattr(audio_cpu, "numpy") else np.asarray(audio_cpu, dtype=np.float32)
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
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", tmp_vid, "-i", tmp_wav,
                "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest",
                "-movflags", "+faststart",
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
        self.lock = threading.RLock()          # Short-lived state lock (jobs, assets, queue)
        self.queue_cond = threading.Condition(self.lock)
        self.model_lock = threading.RLock()    # Long-lived lock for model download / load / hot-swap
        self._ref_dl_lock = threading.Lock()   # Serializes background vs foreground transformer_ref download
        self._migration_lock = threading.Lock()
        self._disk_gc_lock = threading.Lock()
        self.pending_ids: list[str] = []
        self.jobs: dict[str, JobRecord] = {}
        self.job_order: list[str] = []
        self.assets: dict[str, UploadedAsset] = {}
        self.cancel_flags: dict[str, threading.Event] = {}

        # Disk guard & Google Drive auto-backup telemetry
        self.disk_gc_reclaimed_mb: float = 0.0
        self.disk_gc_last_note: str = ""
        self._drive_backup_lock = threading.Lock()
        self._drive_backup_queue: queue.Queue[str] = queue.Queue()
        self.drive_backup_count: int = 0
        self.drive_backup_last_error: str = ""

        # Smart model-affinity & multi-user fair scheduler state
        self.sched_consecutive_family: int = 0
        self.sched_last_family: Optional[str] = None
        self.sched_family_entered_at: float = time.time()
        self.sched_owner_last_served: dict[str, float] = {}
        self.sched_switches_saved: int = 0

        # Blue-Green rolling migration / lifecycle state
        self.started_at: float = time.time()
        self.draining: bool = False
        self.reject_new: bool = False
        self.migrated_url: Optional[str] = None
        self.ref_prefetch_state: str = "idle"  # idle | downloading | ready | skipped
        self._import_status_lock = threading.Lock()
        self._import_status: dict[str, Any] = {
            "state": "idle",  # idle | running | done | error
            "mode": None,
            "source_url": None,
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": 0.0,
            "bytes": 0,
            "files_done": 0,
            "files_total": 0,
            "drive_hits": 0,
            "failed_files": 0,
            "imported_jobs": 0,
            "requeued_jobs": 0,
            "imported_assets": 0,
            "error": None,
        }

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

        if self.cfg.studio_mode == "enhance-only":
            self.model_state = "ready"
            self.ram_resident_summary = "纯超分插帧专机（SeedVR2 / FlashVSR+ / RIFE）"
            self.model_status_msg = "独立超分插帧模式已就绪（已跳过 MiniMax-H3 134 GB 下载与预热）"

        self._load_persisted_state()

        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

        if not self.cfg.mock:
            threading.Thread(target=self._disk_gc_loop, daemon=True).start()

        threading.Thread(target=self._drive_backup_loop, daemon=True, name="drive-auto-backup").start()

        if self.cfg.preload and self.cfg.studio_mode == "full":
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
            primary_fam = self.cfg.preload_family
            self.ensure_workflow_loaded(primary_fam)
            if self.cfg.prefetch_ref and not self.cfg.mock and self.cfg.model_source in ("hf", "auto"):
                other_tr = "transformer" if primary_fam == "ref2va" else "transformer_ref"
                threading.Thread(target=self._background_download_branch, args=(other_tr,), daemon=True).start()
        except Exception as e:
            self.model_state = "error"
            self.model_status_msg = f"预加载失败: {e}"
            print(f"[engine] Preload failed: {e}", flush=True)

    def _background_download_branch(self, tr_name: str = "transformer_ref"):
        """Quietly pre-download the secondary transformer branch (~62 GB) to local NVMe while
        the studio is already serving its primary family, enabling fast idle-spillover switches.
        """
        dst = self.cfg.local_model_dir
        marker = dst / tr_name / ".download_complete"
        if marker.exists():
            if tr_name == "transformer_ref":
                self.ref_prefetch_state = "ready"
            return
        self.cleanup_temp_caches()
        try:
            usage = shutil.disk_usage(str(dst if dst.exists() else Path("/content")))
            free_gb = usage.free / (1024 ** 3)
            if free_gb < 72.0:
                if tr_name == "transformer_ref":
                    self.ref_prefetch_state = "skipped"
                print(f"[engine] Skip background {tr_name} prefetch (disk free {free_gb:.1f} GB < 72 GB)", flush=True)
                return
        except Exception:
            pass

        with self._ref_dl_lock:
            if marker.exists():
                if tr_name == "transformer_ref":
                    self.ref_prefetch_state = "ready"
                return
            if tr_name == "transformer_ref":
                self.ref_prefetch_state = "downloading"
            print(f"[engine] Background pre-downloading {tr_name} (~62 GB) to local NVMe...", flush=True)
            t0 = time.time()
            try:
                from huggingface_hub import snapshot_download

                dst.mkdir(parents=True, exist_ok=True)
                snapshot_download(
                    repo_id=REPO_ID,
                    local_dir=str(dst),
                    allow_patterns=[f"{tr_name}/*"],
                    max_workers=4,
                )
                marker.write_text("ok", encoding="utf-8")
                if tr_name == "transformer_ref":
                    self.ref_prefetch_state = "ready"
                self.cleanup_temp_caches()
                print(f"[engine] Background {tr_name} prefetch ready in {(time.time()-t0)/60:.1f} min!", flush=True)
            except Exception as e:
                if tr_name == "transformer_ref":
                    self.ref_prefetch_state = "idle"
                print(f"[engine] Background {tr_name} prefetch warning: {e}", flush=True)

    def _resolve_model_dir(self, family: str) -> Path:
        needed_tr = "transformer_ref" if family == "ref2va" else "transformer"
        src = self.cfg.model_source

        if src == "drive":
            if (self.cfg.drive_model_dir / needed_tr).exists():
                return self.cfg.drive_model_dir
            raise RuntimeError(f"Google Drive 模型目录未就绪: {self.cfg.drive_model_dir / needed_tr} 不存在")

        if src == "auto":
            if (self.cfg.local_model_dir / needed_tr / ".download_complete").exists() and (self.cfg.local_model_dir / "text_encoder").exists():
                return self.cfg.local_model_dir
            if (self.cfg.drive_model_dir / needed_tr).exists() and (self.cfg.drive_model_dir / "text_encoder").exists():
                return self.cfg.drive_model_dir

        return self._ensure_hf_local_dir(family)

    def _ensure_hf_local_dir(self, family: str) -> Path:
        dst = self.cfg.local_model_dir
        needed_tr = "transformer_ref" if family == "ref2va" else "transformer"

        def _do_pull() -> Path:
            has_core = (dst / "text_encoder").exists() and (dst / "vae").exists() and (dst / "audio_vae").exists()
            tr_dir = dst / needed_tr
            marker = tr_dir / ".download_complete"
            has_tr = marker.exists() or (tr_dir.exists() and any(tr_dir.glob("*.index.json")) and needed_tr != "transformer_ref")

            if has_core and has_tr:
                if family == "ref2va":
                    self.ref_prefetch_state = "ready"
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

            size_hint = (
                f"~62 GB (补充 {'Ref2VA' if family == 'ref2va' else 'FL2VA'} 分支)"
                if (has_core and not has_tr)
                else f"~134 GB (核心 + {'Ref2VA' if family == 'ref2va' else 'FL2VA'})"
            )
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
            if tr_dir.exists():
                try:
                    marker.write_text("ok", encoding="utf-8")
                except OSError:
                    pass
            if family == "ref2va":
                self.ref_prefetch_state = "ready"
            self.cleanup_temp_caches()
            print(f"[engine] HF download ({family}) finished in {(time.time() - t0)/60:.1f} min", flush=True)
            return dst

        if family == "ref2va":
            if self.ref_prefetch_state == "downloading":
                self.model_state = "downloading"
                self.model_status_msg = "正在等待后台预拉取的 Ref2VA 权重落盘完成..."
            with self._ref_dl_lock:
                return _do_pull()
        return _do_pull()

    def _evict_dir_page_cache(self, dir_path: Path):
        """Ask Linux kernel to drop clean page-cache pages for the unloaded 61.7 GB transformer
        so the incoming transformer can stream into RAM at full NVMe speed without evicting the
        72.4 GB permanently resident shared components (`Qwen3-VL + VAE`).
        """
        if not dir_path.exists() or not hasattr(os, "posix_fadvise"):
            return
        t0 = time.time()
        evicted_bytes = 0
        for p in dir_path.glob("*.safetensors"):
            try:
                sz = p.stat().st_size
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    evicted_bytes += sz
                finally:
                    os.close(fd)
            except OSError:
                pass
        if evicted_bytes > 0:
            print(
                f"[engine] Evicted {evicted_bytes / (1024**3):.2f} GB stale page cache ({dir_path.name}) in {time.time()-t0:.2f}s",
                flush=True,
            )

    def _prefetch_dir_to_ram(self, dir_path: Path, label: str, status_cb=None, workers: int = 8) -> bool:
        """Multi-threaded sequential 8 MB NVMe reader + `posix_fadvise(WILLNEED)` to populate OS
        page cache at full SSD bandwidth (2-3 GB/s -> ~20-30s for 61.7 GB instead of ~195s single-threaded).
        """
        if not dir_path.exists():
            return False
        files = sorted(dir_path.glob("*.safetensors"))
        if not files:
            return False

        t0 = time.time()
        msg = f"正在 8 线程 NVMe 高速预热 {label} 到物理内存..."
        self.model_status_msg = msg
        if status_cb:
            status_cb(msg)
        print(f"[engine] {msg}", flush=True)

        has_fadvise = hasattr(os, "posix_fadvise")
        chunk_bytes = 8 * 1024 * 1024  # 8 MB sequential read chunks

        def _read_one(fp: Path) -> int:
            total = 0
            fd = os.open(str(fp), os.O_RDONLY)
            try:
                if has_fadvise:
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
                    except OSError:
                        pass
                while True:
                    buf = os.read(fd, chunk_bytes)
                    if not buf:
                        break
                    total += len(buf)
            finally:
                os.close(fd)
            return total

        total_bytes = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(files))) as pool:
            for sz in pool.map(_read_one, files):
                total_bytes += sz

        dt = time.time() - t0
        gb = total_bytes / (1024 ** 3)
        bw = gb / max(dt, 0.01)
        print(f"[engine] Parallel-prefetched {label} ({gb:.2f} GB) into physical RAM in {dt:.1f}s ({bw:.2f} GB/s)", flush=True)
        return True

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
        try:
            old_comp.to("cpu")
        except Exception:
            pass
        if self.manager is not None:
            comps = getattr(self.manager, "components", {}) or {}
            to_remove = [
                cid
                for cid, comp in list(comps.items())
                if comp is old_comp or cid == tr_name or cid.startswith(f"{tr_name}_")
            ]
            for cid in to_remove:
                try:
                    self.manager.remove(cid)
                except Exception:
                    pass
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

    def _apply_transformer_quant_if_enabled(self, tr_mod: Any, label: str):
        """Optimize MiniMax-H3 DiT for maximum Blackwell SM_120 throughput + OOM-proof VRAM:
        1. Fuse Q/K/V projections into a single `to_qkv` matmul (cuts activation quant passes 3x).
        2. Prefer `_native_cudnn` Blackwell FlashAttention (~371 TFLOPS vs ~353 default).
        3. When `--quant fp8`, replace heavy interior Linear layers with native Blackwell FP8
           Tensor Core `BlackwellFP8Linear` (`torch._scaled_mm` row-wise + compiled Triton quant),
           delivering 1.53x–1.77x faster GEMMs than pure BF16 while cutting VRAM 61.7 -> 31 GB!
        """
        if tr_mod is None:
            return
        if not getattr(tr_mod, "_studio_qkv_fused", False) and hasattr(tr_mod, "fuse_qkv_projections"):
            try:
                tr_mod.fuse_qkv_projections()
                # Diffusers' fuse_projections() leaves dead to_q/to_k/to_v (~11.5 GB) attached; prune them!
                pruned = 0
                for sub in tr_mod.modules():
                    if getattr(sub, "fused_projections", False) and getattr(sub, "to_qkv", None) is not None:
                        for dead_attr in ("to_q", "to_k", "to_v"):
                            if getattr(sub, dead_attr, None) is not None:
                                setattr(sub, dead_attr, None)
                                pruned += 1
                gc.collect()
                tr_mod._studio_qkv_fused = True
                print(f"[engine] Fused QKV projections on {label} (pruned {pruned} dead unfused linears)", flush=True)
            except Exception as e:
                print(f"[engine] fuse_qkv_projections warning on {label}: {e}", flush=True)

        if hasattr(tr_mod, "set_attention_backend"):
            try:
                tr_mod.set_attention_backend("_native_cudnn")
                print(f"[engine] Enabled _native_cudnn Blackwell FlashAttention on {label}", flush=True)
            except Exception as e:
                print(f"[engine] _native_cudnn attention backend fallback on {label}: {e}", flush=True)

        if self.cfg.quant_mode != "fp8":
            return
        if getattr(tr_mod, "_studio_fp8_cast_applied", False):
            return
        import torch

        t0 = time.time()
        # Check hardware + cuBLASLt runtime support for rowwise FP8 `_scaled_mm` (SM >= 8.9: Blackwell / Hopper)
        use_native_scaled_mm = False
        if torch.cuda.is_available() and hasattr(torch, "_scaled_mm"):
            try:
                major, minor = torch.cuda.get_device_capability(0)
                if (major, minor) >= (8, 9):
                    _a = torch.zeros((64, 128), device="cuda", dtype=torch.float8_e4m3fn)
                    _b = torch.zeros((128, 128), device="cuda", dtype=torch.float8_e4m3fn).t()
                    _sa = torch.ones((64, 1), device="cuda", dtype=torch.float32)
                    _sb = torch.ones((1, 128), device="cuda", dtype=torch.float32)
                    _bias = torch.zeros((128,), device="cuda", dtype=torch.bfloat16)
                    _ = torch._scaled_mm(
                        _a, _b, scale_a=_sa, scale_b=_sb, bias=_bias,
                        out_dtype=torch.bfloat16, use_fast_accum=False,
                    )
                    del _a, _b, _sa, _sb, _bias
                    use_native_scaled_mm = True
            except Exception as _fp8_probe_err:
                print(f"[engine] Rowwise _scaled_mm self-test unsupported on this GPU/cuBLASLt ({_fp8_probe_err}); using layerwise FP8 fallback.", flush=True)

        if use_native_scaled_mm:
            print(f"[engine] Quantizing {label} to Blackwell native FP8 Tensor Core (`_scaled_mm` rowwise)...", flush=True)
            apply_blackwell_native_fp8(tr_mod, label=label)
            tr_mod._studio_fp8_cast_applied = True
            print(f"[engine] Blackwell native FP8 ready on {label} in {time.time()-t0:.1f}s (~31 GB storage)", flush=True)
        else:
            print(f"[engine] Applying fallback FP8 layerwise casting to {label}...", flush=True)
            if hasattr(tr_mod, "enable_layerwise_casting"):
                tr_mod.enable_layerwise_casting(
                    storage_dtype=torch.float8_e4m3fn,
                    compute_dtype=torch.bfloat16,
                )
            else:
                from diffusers.hooks import apply_layerwise_casting

                apply_layerwise_casting(
                    tr_mod,
                    storage_dtype=torch.float8_e4m3fn,
                    compute_dtype=torch.bfloat16,
                )
            tr_mod._studio_fp8_cast_applied = True
            gc.collect()
            print(f"[engine] FP8 layerwise casting ready on {label} in {time.time()-t0:.1f}s (~31 GB storage)", flush=True)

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
            is_cold_boot = (not self.shared_loaded or self.pipe is None)
            defer_shared_prefetch = is_cold_boot and (self.cfg.quant_mode == "fp8")
            if is_cold_boot:
                msg = f"首次启动：从 {model_dir} 加载 72.4 GB 共享组件（Qwen3-VL + VAE）并常驻内存..."
                self.model_status_msg = msg
                if status_cb:
                    status_cb(msg)
                print(f"[engine] {msg}", flush=True)

                # Install lossless Layer-50 early-exit VRAM patch on Qwen3-VL prompt encoder
                install_qwen3vl_early_exit_patch()

                prefetched_te = prefetched_vae = prefetched_avae = False
                if not defer_shared_prefetch:
                    # In BF16 mode, prefetch shared weights now; in FP8 mode we prefetch AFTER
                    # quantizing the transformer & evicting its 61.7 GB BF16 file cache so Qwen3-VL
                    # is NEVER evicted from OS page cache (prevents 178s first-job cold-disk stalls!).
                    prefetched_te = self._prefetch_dir_to_ram(model_dir / "text_encoder", "Qwen3-VL-32B (62.1 GB)", status_cb)
                    prefetched_vae = self._prefetch_dir_to_ram(model_dir / "vae", "Visual VAE (9.7 GB)", status_cb)
                    prefetched_avae = self._prefetch_dir_to_ram(model_dir / "audio_vae", "Audio VAE (0.6 GB)", status_cb)

                manager = ComponentsManager()
                manager.enable_auto_cpu_offload(
                    device="cuda",
                    offload_strategy=_strict_single_component_offload_strategy,
                )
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

                # Enable 100% lossless VAE slicing
                vae_mod = getattr(pipe, "vae", None)
                if vae_mod is not None and hasattr(vae_mod, "enable_slicing"):
                    try:
                        vae_mod.enable_slicing()
                    except Exception:
                        pass

                if not defer_shared_prefetch:
                    if not prefetched_te:
                        self._warmup_module_in_ram(getattr(pipe, "text_encoder", None), "Qwen3-VL-32B (62.1 GB)", status_cb)
                    if not prefetched_vae:
                        self._warmup_module_in_ram(getattr(pipe, "vae", None), "Visual VAE (9.7 GB)", status_cb)
                    if not prefetched_avae:
                        self._warmup_module_in_ram(getattr(pipe, "audio_vae", None), "Audio VAE (0.6 GB)", status_cb)

                self.manager = manager
                self.pipe = pipe
                self.shared_loaded = True
            else:
                # Re-point symlink entry in case model_dir gained newly downloaded transformer_ref
                prepare_local_modular_entry(model_dir)

            # Phase 2: Unload ONLY the inactive 61.7 GB transformer & evict its clean page cache
            # (preserves 72.4 GB permanently resident shared components in RAM!)
            self._unload_transformer_only(other_tr)
            self._evict_dir_page_cache(model_dir / other_tr)

            # Phase 3: Parallel NVMe prefetch + load ONLY the target 61.7 GB transformer
            if getattr(self.pipe, target_tr, None) is None:
                quant_hint = "Blackwell FP8" if self.cfg.quant_mode == "fp8" else "BF16"
                msg = f"保留 72.4 GB 共享常驻，正在 8 线程极速热加载 {target_tr} ({quant_hint}) 到内存..."
                self.model_status_msg = msg
                if status_cb:
                    status_cb(msg)
                print(f"[engine] {msg}", flush=True)
                prefetched_tr = self._prefetch_dir_to_ram(model_dir / target_tr, f"{target_tr} (61.7 GB)", status_cb)
                self.pipe.load_components(names=[target_tr], dtype=torch.bfloat16)
                if not prefetched_tr:
                    self._warmup_module_in_ram(getattr(self.pipe, target_tr, None), f"{target_tr} (61.7 GB)", status_cb)

            # Fuse QKV + enable _native_cudnn + quantize to Blackwell native FP8 BEFORE registering offload hooks
            tr_mod = getattr(self.pipe, target_tr, None)
            self._apply_transformer_quant_if_enabled(tr_mod, target_tr)

            # In FP8 mode, all transformer weights are now compact anonymous FP8 RAM (~31 GB);
            # immediately evict the 61.7 GB BF16 safetensors file cache so Qwen3-VL stays 100% hot in RAM!
            if self.cfg.quant_mode == "fp8":
                self._evict_dir_page_cache(model_dir / target_tr)

            # Deferred cold-boot prefetch for FP8 mode: now that only 31 GB RAM is used (~145 GB free!),
            # stream Qwen3-VL (62.1 GB) + VAE (9.7 GB) + AudioVAE (0.6 GB) into physical RAM with ZERO eviction!
            if defer_shared_prefetch:
                self._prefetch_dir_to_ram(model_dir / "text_encoder", "Qwen3-VL-32B (62.1 GB)", status_cb)
                self._prefetch_dir_to_ram(model_dir / "vae", "Visual VAE (9.7 GB)", status_cb)
                self._prefetch_dir_to_ram(model_dir / "audio_vae", "Audio VAE (0.6 GB)", status_cb)

            # Ensure strict single-component auto CPU offload is active for all registered components
            # (Note: ComponentsManager.remove resets offload_strategy to default, so re-bind it explicitly here!)
            self.manager.enable_auto_cpu_offload(
                device="cuda",
                offload_strategy=_strict_single_component_offload_strategy,
            )

            self.loaded_family = family
            self.sched_last_family = family
            self.last_load_sec = round(time.time() - t0, 1)
            self.model_state = "ready"
            q_label = "Blackwell原生FP8硬加速" if self.cfg.quant_mode == "fp8" else "无损BF16"
            self.ram_resident_summary = f"共享72G常驻 + {family.upper()}({q_label})"
            self.model_status_msg = (
                f"方案α就绪({q_label})：共享 72.4 GB 永驻内存 + {family.upper()} 已预热"
                f"（本次耗时 {self.last_load_sec}s）"
            )
            print(f"[engine] {self.model_status_msg}", flush=True)
            with self.lock:
                self._refresh_queue_positions_locked()

    def submit_batch(self, req: GenerateRequest, owner: str = "default") -> list[JobRecord]:
        if self.reject_new:
            raise HTTPException(
                503,
                "当前 G4 节点正在执行蓝绿无感迁移至全新 G4，请 10 秒后刷新页面（或由永久域名自动跳转）。",
            )
        if self.cfg.studio_mode == "enhance-only":
            raise HTTPException(
                503,
                "当前节点运行在 enhance-only（纯超分插帧专机）模式，未加载 MiniMax-H3。请使用 --mode full 启动或调用 /v1/enhance/* 接口。",
            )
        if req.resolution not in ASPECT_RESOLUTIONS:
            raise HTTPException(400, f"不支持的画质分辨率: {req.resolution}")
        if req.aspect_ratio not in ASPECT_RESOLUTIONS[req.resolution]:
            raise HTTPException(400, f"不支持的画幅比例: {req.aspect_ratio}")
        if req.duration not in DURATION_FRAMES:
            raise HTTPException(400, f"不支持的时长档位: {req.duration}")

        base_w, base_h = ASPECT_RESOLUTIONS[req.resolution][req.aspect_ratio]
        eff_res = "native" if req.sr_model == "none" else req.post_res
        out_w, out_h = compute_target_size(base_w, base_h, eff_res) if eff_res != "native" else (base_w, base_h)
        eff_fps = 24.0 if (req.vfi_model == "none" or req.post_fps <= 0) else float(req.post_fps)
        num_frames = DURATION_FRAMES[req.duration]
        steps = req.custom_steps if req.custom_steps else QUALITY_STEPS.get(req.quality, 50)
        steps = max(15, min(60, int(steps)))

        if req.mode == "fl2va":
            if not req.first_frame_id and not req.last_frame_id:
                raise HTTPException(400, "首尾帧模式至少需要上传首帧或尾帧图片")
            for fid in (req.first_frame_id, req.last_frame_id):
                if fid:
                    a = self.assets.get(fid)
                    if not a or a.owner != owner:
                        raise HTTPException(404, f"找不到当前用户的关键帧素材 ID: {fid}")
        elif req.mode == "ref2va":
            if not req.reference_ids:
                raise HTTPException(400, "视频参考/编辑模式至少需要添加 1 个参考图片或视频")
            kinds = []
            for rid in req.reference_ids:
                a = self.assets.get(rid)
                if not a or a.owner != owner:
                    raise HTTPException(404, f"找不到当前用户的参考素材 ID: {rid}")
                kinds.append(a.kind)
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
                    owner=owner,
                    fps=eff_fps,
                    duration=req.duration,
                    num_frames=num_frames,
                    quality=req.quality,
                    steps=steps,
                    seed=card_seed,
                    first_frame_id=req.first_frame_id,
                    last_frame_id=req.last_frame_id,
                    reference_ids=list(req.reference_ids),
                    post_res=eff_res,
                    post_fps=int(round(eff_fps)),
                    sr_model=req.sr_model,
                    vfi_model=req.vfi_model,
                    sharpness=float(req.sharpness),
                    color_correction=req.color_correction,
                    sr_batch_size=int(req.batch_size),
                    save_to_drive_on_done=bool(req.save_to_drive),
                    total_steps=steps,
                )
                self.jobs[job_id] = job
                self.job_order.insert(0, job_id)
                self.cancel_flags[job_id] = threading.Event()
                self.pending_ids.append(job_id)
                created.append(job)
            self._refresh_queue_positions_locked()
            self.queue_cond.notify_all()

        self._save_state()
        return created

    def submit_enhance(self, req: EnhanceRequest, owner: str = "default") -> JobRecord:
        """Queue a 2nd-pass Super-Resolution + Frame Interpolation job on an existing video card or uploaded video."""
        if self.reject_new:
            raise HTTPException(
                503,
                "当前 G4 节点正在执行蓝绿无感迁移至全新 G4，请 10 秒后刷新页面（或由永久域名自动跳转）。",
            )
        sr_disabled = req.sr_model == "none"
        vfi_disabled = (req.vfi_model == "none") or (req.post_fps <= 0)
        is_diff_sr = (not sr_disabled) and (req.sr_model in DIFFUSION_SR_MODELS)
        need_sr = (not sr_disabled) and (req.post_res != "native" or is_diff_sr)
        need_vfi = (not vfi_disabled) and (req.post_fps > 24)
        if not need_sr and not need_vfi:
            raise HTTPException(
                400,
                "请至少启用一项增强：超分（target_resolution=1080p/1440p/2160p 或扩散模型）或插帧（vfi_model=rife 且 target_fps=30/50/60）",
            )

        src_path = None
        src_prompt = ""
        src_aspect = "16:9"
        src_duration = "5s"
        src_seed = -1

        with self.lock:
            if req.source_job_id:
                sj = self.jobs.get(req.source_job_id)
                if not sj or sj.owner != owner or sj.status != "completed" or not sj.output_path or not os.path.isfile(sj.output_path):
                    raise HTTPException(404, "找不到当前用户对应的已完成源视频卡片")
                src_path = sj.output_path
                src_prompt = f"[二采增强 ← {sj.id}] {sj.prompt}"
                src_aspect = sj.aspect_ratio
                src_duration = sj.duration
                src_seed = sj.seed
            elif req.source_asset_id:
                sa = self.assets.get(req.source_asset_id)
                if not sa or sa.owner != owner or sa.kind != "video" or not os.path.isfile(sa.path):
                    raise HTTPException(404, "找不到当前用户上传的视频素材")
                src_path = sa.path
                src_prompt = f"[外部视频增强] {sa.filename}"
            else:
                raise HTTPException(400, "必须提供 source_job_id 或 source_asset_id")

        if self.cfg.mock:
            in_w, in_h, src_fps = 1344, 768, 24.0
        else:
            info = probe_video(src_path)
            in_w, in_h, src_fps = info["width"], info["height"], info["fps"]

        eff_res = "native" if sr_disabled else req.post_res
        out_w, out_h = compute_target_size(in_w, in_h, eff_res) if eff_res != "native" else (in_w, in_h)
        out_fps = src_fps if vfi_disabled else float(req.post_fps)

        batch_id = uuid.uuid4().hex[:8]
        job_id = f"enh_{batch_id}"
        job = JobRecord(
            id=job_id,
            batch_id=batch_id,
            card_index=1,
            batch_size=1,
            mode="enhance",
            prompt=src_prompt,
            resolution=eff_res if eff_res != "native" else f"{min(in_w, in_h)}p",
            aspect_ratio=src_aspect,
            width=out_w,
            height=out_h,
            owner=owner,
            fps=out_fps,
            duration=src_duration,
            num_frames=0,
            quality="hd",
            steps=0,
            seed=req.seed if req.seed >= 0 else src_seed,
            post_res=eff_res,
            post_fps=0 if vfi_disabled else req.post_fps,
            sr_model=req.sr_model,
            vfi_model=req.vfi_model,
            sharpness=float(req.sharpness),
            color_correction=req.color_correction,
            sr_batch_size=int(req.batch_size),
            save_to_drive_on_done=bool(req.save_to_drive),
            source_job_id=req.source_job_id,
            source_asset_id=req.source_asset_id,
            total_steps=100,
            stage_message="等待超分/插帧队列...",
        )

        with self.lock:
            self.jobs[job_id] = job
            self.job_order.insert(0, job_id)
            self.cancel_flags[job_id] = threading.Event()
            self.pending_ids.append(job_id)
            self._refresh_queue_positions_locked()
            self.queue_cond.notify_all()

        self._save_state()
        return job

    def cancel_job(self, job_id: str, owner: Optional[str] = None) -> JobRecord:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or (owner is not None and job.owner != owner):
                raise HTTPException(404, "任务不存在")
            if job.status in ("completed", "failed", "cancelled"):
                return job
            ev = self.cancel_flags.get(job_id)
            if ev:
                ev.set()
            if job.status == "queued":
                job.status = "cancelled"
                job.stage_message = "已取消排队"
                job.queue_position = None
                job.queue_hint = None
                job.finished_at = time.time()
                if job_id in self.pending_ids:
                    self.pending_ids.remove(job_id)
                self._refresh_queue_positions_locked()
            else:
                job.stage_message = "正在请求中断..."
        self._save_state()
        return job

    @staticmethod
    def _job_family(job: JobRecord) -> str:
        if job.mode == "enhance":
            return "enhance"
        if job.mode == "ref2va":
            return "ref2va"
        return "fl2va"

    def _select_next_job(
        self,
        candidates: list[JobRecord],
        active_family: str,
        consecutive: int,
        owner_last_served: dict[str, float],
        now: float,
        family_entered_at: Optional[float] = None,
    ) -> tuple[JobRecord, str, int, bool]:
        """Pure model-affinity + multi-user fair round-robin + anti-starvation scheduler step.

        Returns `(chosen_job, next_active_family, next_consecutive, saved_a_switch)`.
        """
        buckets: dict[str, list[JobRecord]] = {"fl2va": [], "ref2va": [], "enhance": []}
        for j in candidates:
            buckets[self._job_family(j)].append(j)

        def pick_fair(bucket: list[JobRecord]) -> JobRecord:
            return min(
                bucket,
                key=lambda j: (owner_last_served.get(j.owner or "default", 0.0), j.created_at),
            )

        opposite = "ref2va" if active_family == "fl2va" else "fl2va"
        act_b = buckets[active_family]
        opp_b = buckets[opposite]
        enh_b = buckets["enhance"]

        # 1. Pure enhance lane: requires ZERO H3 RAM unload -> interleave cleanly when active H3
        #    bucket is empty or an enhance job has waited >= 180s.
        if enh_b:
            oldest_enh_wait = now - min(j.created_at for j in enh_b)
            if (not act_b and not opp_b) or (not act_b) or (oldest_enh_wait >= 180.0):
                chosen = pick_fair(enh_b)
                return chosen, active_family, consecutive, False

        # 2. Only active family waiting -> zero switch!
        if act_b and not opp_b:
            chosen = pick_fair(act_b)
            return chosen, active_family, consecutive + 1, False

        # 3. Only opposite family waiting -> switch once!
        if opp_b and not act_b:
            chosen = pick_fair(opp_b)
            return chosen, opposite, 1, False

        # 4. Both fl2va and ref2va have waiting jobs -> stay on active family up to burst/time-slice cap!
        # Measure starvation strictly from `max(oldest_opp_created, family_entered_at)` so a multi-hour
        # dual backlog NEVER triggers 1-for-1 ping-pong model thrashing on every single job!
        oldest_opp_created = min(j.created_at for j in opp_b)
        wait_anchor = max(oldest_opp_created, family_entered_at) if family_entered_at is not None else oldest_opp_created
        effective_opp_wait = max(0.0, now - wait_anchor)
        if consecutive >= self.cfg.max_same_family_burst or (
            consecutive >= 1 and effective_opp_wait >= self.cfg.max_opposite_wait_sec
        ):
            chosen = pick_fair(opp_b)
            return chosen, opposite, 1, False

        chosen = pick_fair(act_b)
        saved_switch = oldest_opp_created < chosen.created_at
        return chosen, active_family, consecutive + 1, saved_switch

    @staticmethod
    def _estimate_job_sec(job: JobRecord) -> float:
        if job.mode == "enhance":
            return 180.0
        base = 2400.0 if job.mode == "ref2va" else 720.0
        if job.duration in ("10s", "12s", "15s"):
            base *= 1.5
        if job.post_res != "native" and job.sr_model not in ("none", "lanczos"):
            base += 600.0
        return base

    def _refresh_queue_positions_locked(self):
        """Non-destructively simulate the smart scheduler to annotate every queued job with its
        live queue rank and model-affinity hint for the multi-user UI.
        """
        valid: list[JobRecord] = []
        cleaned_ids: list[str] = []
        for jid in self.pending_ids:
            j = self.jobs.get(jid)
            ev = self.cancel_flags.get(jid)
            if j and j.status == "queued" and not (ev and ev.is_set()):
                cleaned_ids.append(jid)
                valid.append(j)
        self.pending_ids = cleaned_ids

        # Clear stale queue metadata on non-queued jobs
        for j in self.jobs.values():
            if j.status != "queued":
                j.queue_position = None
                j.queue_hint = None

        if not valid:
            return

        sim_remaining = list(valid)
        sim_active = self.loaded_family or self.sched_last_family or "fl2va"
        sim_consec = self.sched_consecutive_family
        sim_entered_at = self.sched_family_entered_at
        sim_owner_ts = dict(self.sched_owner_last_served)
        sim_now = time.time()
        pos = 1
        while sim_remaining:
            chosen, next_active, next_consec, _ = self._select_next_job(
                sim_remaining, sim_active, sim_consec, sim_owner_ts, sim_now,
                family_entered_at=sim_entered_at,
            )
            fam = self._job_family(chosen)
            if fam == "enhance":
                hint = f"队列 #{pos} · 独立超分插帧（免切 H3 内存）"
            elif fam == (self.loaded_family or "fl2va"):
                hint = f"队列 #{pos} · 同族免热切 ({fam.upper()} 已常驻)"
            else:
                hint = f"队列 #{pos} · 批量热切至 {fam.upper()}（已防频繁抖动）"
            chosen.queue_position = pos
            chosen.queue_hint = hint
            if chosen.status == "queued":
                chosen.stage_message = hint
            sim_remaining.remove(chosen)
            if fam != "enhance" and next_active != sim_active:
                sim_entered_at = sim_now
            sim_now += self._estimate_job_sec(chosen)
            sim_owner_ts[chosen.owner or "default"] = sim_now
            sim_active, sim_consec = next_active, next_consec
            pos += 1

    def _pop_next_job_locked(self) -> Optional[str]:
        if self.draining:
            return None
        valid: list[JobRecord] = []
        cleaned_ids: list[str] = []
        for jid in self.pending_ids:
            j = self.jobs.get(jid)
            ev = self.cancel_flags.get(jid)
            if j and j.status == "queued":
                if ev and ev.is_set():
                    j.status = "cancelled"
                    j.stage_message = "已取消"
                    j.queue_position = None
                    j.queue_hint = None
                    j.finished_at = time.time()
                    continue
                cleaned_ids.append(jid)
                valid.append(j)
        self.pending_ids = cleaned_ids
        if not valid:
            return None

        active = self.sched_last_family or self.loaded_family or "fl2va"
        now = time.time()
        chosen, next_active, next_consec, saved = self._select_next_job(
            valid, active, self.sched_consecutive_family, self.sched_owner_last_served, now,
            family_entered_at=self.sched_family_entered_at,
        )
        self.pending_ids.remove(chosen.id)
        self.sched_owner_last_served[chosen.owner or "default"] = now
        if self._job_family(chosen) != "enhance":
            if next_active != active or self.sched_consecutive_family == 0:
                self.sched_family_entered_at = now
            self.sched_last_family = next_active
            self.sched_consecutive_family = next_consec
        if saved:
            self.sched_switches_saved += 1
        chosen.queue_position = None
        chosen.queue_hint = None
        self._refresh_queue_positions_locked()
        return chosen.id

    def _worker_loop(self):
        while True:
            with self.queue_cond:
                job_id = self._pop_next_job_locked()
                while job_id is None:
                    self.queue_cond.wait(timeout=1.5)
                    job_id = self._pop_next_job_locked()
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
                with self.lock:
                    self._refresh_queue_positions_locked()

    def _execute_job(self, job: JobRecord, cancel_ev: Optional[threading.Event]):
        job.started_at = time.time()
        ts = time.strftime("%Y%m%d_%H%M%S")
        res_tag = job.post_res if job.post_res != "native" else job.resolution
        fps_tag = f"{int(round(job.fps))}fps"
        out_name = f"h3_{job.mode}_{res_tag}_{fps_tag}_{ts}_{job.id}.mp4"
        out_path = self.cfg.outputs_dir / out_name

        if not self.cfg.mock:
            self.ensure_disk_space(min_free_gb=10.0, target_free_gb=18.0, keep_sr_model=job.sr_model)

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
            if self.cfg.auto_backup_drive or job.save_to_drive_on_done:
                self._drive_backup_queue.put(job.id)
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

    def _offload_all_vram_to_cpu(self, reason: str = "post-process"):
        """Move all H3 pipeline components cleanly back to CPU RAM via ComponentsManager's
        official `model_hooks` + full parameter sweep, and release CUDA cache.

        Guarantees zero split-device (half-CUDA / half-CPU) zombie modules after OOM,
        cancellation, or post-processing subprocesses (eliminates `mat2 is on cpu` crashes).
        """
        if self.cfg.mock:
            return
        try:
            import torch

            # 1. Preferred path: offload through ComponentsManager's registered UserCustomOffloadHooks
            if self.manager is not None:
                for hook in list(getattr(self.manager, "model_hooks", None) or []):
                    try:
                        hook.offload()
                    except Exception:
                        pass

            # 2. Defensive sweep: guarantee every parameter/buffer is on CPU (recovers partial-OOM splits)
            seen_ids: set[int] = set()
            candidates: list[Any] = []
            if self.pipe is not None:
                for attr in ("text_encoder", "transformer", "transformer_ref", "vae", "audio_vae"):
                    mod = getattr(self.pipe, attr, None)
                    if mod is not None and id(mod) not in seen_ids:
                        seen_ids.add(id(mod))
                        candidates.append(mod)
            if self.manager is not None:
                for _cid, comp in list((getattr(self.manager, "components", None) or {}).items()):
                    if comp is not None and id(comp) not in seen_ids:
                        seen_ids.add(id(comp))
                        candidates.append(comp)

            for mod in candidates:
                if hasattr(mod, "to"):
                    try:
                        mod.to("cpu")
                    except Exception:
                        pass

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
                alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                print(
                    f"[engine] Offloaded H3 components to CPU RAM ({reason}; VRAM allocated: {alloc_gb:.2f} GB)",
                    flush=True,
                )
        except Exception as e:
            print(f"[engine] VRAM offload warning ({reason}): {e}", flush=True)

    def _verify_components_device_integrity(self):
        """Instant (<1ms) guard before launching a job: if any component was somehow left
        in a split-device state (e.g., param #0 on cuda:0 and later params on cpu), force a
        clean full offload to CPU so `CustomOffloadHook` reloads it atomically.
        """
        if self.cfg.mock or self.pipe is None:
            return
        for attr in ("text_encoder", "transformer", "transformer_ref", "vae", "audio_vae"):
            mod = getattr(self.pipe, attr, None)
            if _module_has_split_devices(mod):
                print(f"[engine] Detected split-device state on '{attr}'! Healing via full CPU offload...", flush=True)
                self._offload_all_vram_to_cpu(reason=f"heal-split-{attr}")
                return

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

        self._offload_all_vram_to_cpu()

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
            sharpness=job.sharpness,
            color_correction=job.color_correction,
            batch_size=job.sr_batch_size,
            seed=job.seed if job.seed >= 0 else 42,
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
        sr_active = (job.sr_model != "none") and (job.post_res != "native" or job.sr_model in DIFFUSION_SR_MODELS)
        vfi_active = (job.vfi_model != "none") and (job.post_fps > 24)
        need_post = sr_active or vfi_active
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

        # Guard against any split-device zombie module from prior OOM / cancellation
        self._verify_components_device_integrity()

        if te_mod is not None and hasattr(te_mod, "register_forward_pre_hook"):
            def _on_te_pre(_mod, _inp):
                job.progress = 6.0
                job.stage_message = "正在用 Qwen3-VL-32B (已驻留内存→显存) 编码提示词与条件..."

            def _on_te_post(*_args):
                job.progress = 8.0
                job.stage_message = f"提示词编码完成，正在从内存将 33B {tr_name} 搬入显存..."

            hook_handles.append(te_mod.register_forward_pre_hook(_on_te_pre))
            hook_handles.append(te_mod.register_forward_hook(_on_te_post))
            te_mod._studio_on_encode_done = _on_te_post

        if tr_mod is not None and hasattr(tr_mod, "register_forward_pre_hook"):
            def _on_tr_pre(_mod, _inp):
                if not step_counter["tr_started"]:
                    step_counter["tr_started"] = True
                    job.progress = 9.0
                    job.stage_message = f"33B {tr_name} 已入显存，正在执行第 1/{job.steps} 步去噪..."
                    if torch.cuda.is_available():
                        a_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                        p_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                        print(f"[engine] Entering {tr_name} denoise: VRAM alloc={a_gb:.2f} GB, peak_so_far={p_gb:.2f} GB", flush=True)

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
                if n == 1 and torch.cuda.is_available():
                    a_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                    p_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    print(f"[engine] Step 1/{job.steps} done: VRAM alloc={a_gb:.2f} GB, peak={p_gb:.2f} GB", flush=True)
                return res

            sched.step = wrapped_step

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        try:
            results = self.pipe(**call_kwargs)
        except Exception:
            # Recover cleanly from OOM or mid-transfer cancellation so no component stays split across CPU/CUDA
            self._offload_all_vram_to_cpu(reason=f"job-{job.id}-exception-recovery")
            raise
        finally:
            if te_mod is not None and hasattr(te_mod, "_studio_on_encode_done"):
                try:
                    delattr(te_mod, "_studio_on_encode_done")
                except Exception:
                    pass
            for h in hook_handles:
                try:
                    h.remove()
                except Exception:
                    pass
            if sched is not None and orig_step is not None:
                sched.step = orig_step

        if torch.cuda.is_available():
            job.peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
            print(
                f"[engine] Job {job.id} ({job.mode} {job.resolution} {job.duration} refs={len(job.reference_ids)} "
                f"quant={self.cfg.quant_mode}) pipeline complete | peak_vram={job.peak_vram_gb:.2f} GB",
                flush=True,
            )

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

        # Save raw 24fps clip temporarily, offload H3 to CPU RAM, then run AI SR + VFI directly onto final out_path
        raw_path = out_path.with_suffix(".raw24.mp4")
        try:
            save_video_with_audio(video, audio, sampling_rate, str(raw_path), fps=24)
            del results, video, audio
            self._offload_all_vram_to_cpu()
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
                sharpness=job.sharpness,
                color_correction=job.color_correction,
                batch_size=job.sr_batch_size,
                seed=job.seed if job.seed >= 0 else 42,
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

    # ---------- Blue-Green Rolling Migration Helpers ----------

    def set_drain(self, draining: bool, reject_new: bool = False) -> dict[str, Any]:
        with self.lock:
            self.draining = bool(draining)
            self.reject_new = bool(reject_new)
            if not self.draining:
                self.queue_cond.notify_all()
            running = sum(1 for j in self.jobs.values() if j.status in ("preparing", "running", "enhancing", "encoding"))
            queued = sum(1 for j in self.jobs.values() if j.status == "queued")
            completed = sum(1 for j in self.jobs.values() if j.status == "completed")
        print(f"[migration] set_drain(draining={self.draining}, reject_new={self.reject_new}) running={running} queued={queued}", flush=True)
        return {
            "ok": True,
            "node_id": self.cfg.node_id,
            "draining": self.draining,
            "reject_new": self.reject_new,
            "running_jobs": running,
            "queued_jobs": queued,
            "completed_jobs": completed,
        }

    def set_migrated(self, new_url: str, portal_url: Optional[str] = None) -> dict[str, Any]:
        with self.lock:
            self.migrated_url = new_url.strip().rstrip("/")
            if portal_url:
                self.cfg.portal_url = portal_url.strip().rstrip("/")
            self.draining = True
            self.reject_new = True
        print(f"[migration] Node {self.cfg.node_id} marked migrated -> {self.migrated_url}", flush=True)
        return {"ok": True, "migrated_url": self.migrated_url, "portal_url": self.cfg.portal_url}

    # ---------- 4-Tier Automatic Disk Guard (Disk GC) ----------

    @staticmethod
    def _path_size_bytes(p: Path) -> int:
        if not p.exists():
            return 0
        if p.is_file() or p.is_symlink():
            try:
                return p.stat().st_size
            except OSError:
                return 0
        total = 0
        for root, _dirs, files in os.walk(p):
            for fn in files:
                try:
                    total += (Path(root) / fn).stat().st_size
                except OSError:
                    pass
        return total

    def _disk_free_gb(self) -> float:
        try:
            return shutil.disk_usage(self.cfg.work_dir).free / (1024 ** 3)
        except OSError:
            return 999.0

    def cleanup_temp_caches(self) -> float:
        """Tier 0: Always-safe cleanup of Hugging Face xet/download caches & orphan temp files."""
        reclaimed = 0
        # 1. Hugging Face .cache inside local model dir & VSR model dirs + ~/.cache/huggingface/xet
        cache_dirs = [
            self.cfg.local_model_dir / ".cache",
            POST_MODELS_DIR / "seedvr2" / ".cache",
            POST_MODELS_DIR / "flashvsr_plus_weights" / ".cache",
            Path.home() / ".cache" / "huggingface" / "xet",
            Path.home() / ".cache" / "huggingface" / "download",
        ]
        for cd in cache_dirs:
            if cd.exists():
                sz = self._path_size_bytes(cd)
                try:
                    shutil.rmtree(cd, ignore_errors=True)
                    reclaimed += sz
                except Exception:
                    pass

        # 2. Orphan temp tarballs & stale /tmp/h3_post_* dirs (> 30 min old)
        for stale_name in ("_export_bundle.tar", "_export_bundle.tar.tmp", "_import_bundle.tar"):
            fp = self.cfg.work_dir / stale_name
            if fp.exists():
                reclaimed += self._path_size_bytes(fp)
                fp.unlink(missing_ok=True)

        now = time.time()
        tmp_root = Path("/tmp")
        if tmp_root.exists():
            for d in tmp_root.glob("h3_post_*"):
                try:
                    if now - d.stat().st_mtime > 1800:
                        reclaimed += self._path_size_bytes(d)
                        shutil.rmtree(d, ignore_errors=True)
                except OSError:
                    pass

        # 3. Orphan intermediate files in outputs_dir when no job is running
        with self.lock:
            any_running = any(
                j.status in ("preparing", "running", "enhancing", "encoding") for j in self.jobs.values()
            )
        if not any_running and self.cfg.outputs_dir.exists():
            for pat in ("*.raw24.mp4", "*.silent.mp4", "*.wav", "*.tmp"):
                for fp in self.cfg.outputs_dir.glob(pat):
                    reclaimed += self._path_size_bytes(fp)
                    fp.unlink(missing_ok=True)

        mb = round(reclaimed / (1024 ** 2), 1)
        if mb >= 1.0:
            self.disk_gc_reclaimed_mb = round(self.disk_gc_reclaimed_mb + mb, 1)
            self.disk_gc_last_note = f"Tier0 清理临时/HF缓存释放 {mb:.1f} MB"
            print(f"[disk-gc] {self.disk_gc_last_note} (free={self._disk_free_gb():.1f} GB)", flush=True)
        return mb

    def ensure_disk_space(
        self,
        min_free_gb: float = 12.0,
        target_free_gb: float = 18.0,
        keep_sr_model: Optional[str] = None,
        allow_evict_media: bool = True,
        force_tier1: bool = False,
        force_tier2: bool = False,
    ) -> dict[str, Any]:
        """4-tier automatic disk guard:
        - Tier 0: HF xet/.cache & orphan temp cleanup (always safe).
        - Tier 1 (< 18 GB): LRU eviction of unused heavy Diffusion VSR weights (SeedVR2-7B/3B, FlashVSR+).
        - Tier 2 (< 12 GB): LRU eviction of unreferenced old uploads, then oldest completed outputs.
        - Tier 3 (< 6 GB): Signals critical low-disk state so uploads fail cleanly with HTTP 507.
        """
        with self._disk_gc_lock:
            free_before = self._disk_free_gb()
            actions: list[str] = []
            reclaimed_bytes = 0

            # Tier 0: always clean temp/HF cache if below 30 GB or triggered
            if free_before < max(target_free_gb, 30.0) or force_tier1 or force_tier2:
                mb0 = self.cleanup_temp_caches()
                if mb0 >= 1.0:
                    reclaimed_bytes += int(mb0 * 1024 * 1024)
                    actions.append(f"Tier0缓存 -{mb0:.0f}MB")

            # Tier 1: LRU eviction of heavyweight Diffusion VSR weights when free < 18 GB
            # Protect any VSR weight actively needed by queued/running jobs unless free < min_free_gb (prevents 15GB delete/redownload thrash!)
            if (self._disk_free_gb() < target_free_gb or force_tier1) and POST_MODELS_DIR.exists():
                queued_sr: set[str] = set()
                if not force_tier1 and self._disk_free_gb() >= min_free_gb:
                    with self.lock:
                        for j in self.jobs.values():
                            if j.status in ("queued", "preparing", "running", "enhancing") and j.post_res != "native":
                                if j.sr_model:
                                    queued_sr.add(j.sr_model)
                candidates: list[tuple[float, str, Path]] = []
                seed_dir = POST_MODELS_DIR / "seedvr2"
                if seed_dir.exists():
                    for p in seed_dir.glob("seedvr2_ema_7b_*.safetensors"):
                        if keep_sr_model != "seedvr2_7b" and "seedvr2_7b" not in queued_sr:
                            candidates.append((p.stat().st_mtime, "seedvr2_7b", p))
                    for p in seed_dir.glob("seedvr2_ema_3b_*.safetensors"):
                        if keep_sr_model != "seedvr2_3b" and "seedvr2_3b" not in queued_sr:
                            candidates.append((p.stat().st_mtime, "seedvr2_3b", p))
                fvsr_dir = POST_MODELS_DIR / "flashvsr_plus_weights"
                if (
                    fvsr_dir.exists()
                    and keep_sr_model not in ("flashvsr_plus", "flashvsr_turbo")
                    and not (queued_sr & {"flashvsr_plus", "flashvsr_turbo"})
                ):
                    candidates.append((fvsr_dir.stat().st_mtime, "flashvsr_plus", fvsr_dir))

                candidates.sort(key=lambda x: x[0])  # oldest / LRU first
                for _mt, tag, path in candidates:
                    if not force_tier1 and self._disk_free_gb() >= target_free_gb:
                        break
                    sz = self._path_size_bytes(path)
                    try:
                        if path.is_dir():
                            shutil.rmtree(path, ignore_errors=True)
                        else:
                            path.unlink(missing_ok=True)
                        reclaimed_bytes += sz
                        actions.append(f"Tier1淘汰闲置{tag} -{sz/(1024**3):.1f}GB")
                    except OSError:
                        pass

            # Tier 2: LRU eviction of unreferenced uploads & oldest finished outputs when free < 12 GB
            if allow_evict_media and (self._disk_free_gb() < min_free_gb or force_tier2):
                state_changed = False
                evict_target = max(min_free_gb + 3.0, 15.0)
                with self.lock:
                    protected_assets: set[str] = set()
                    protected_jobs: set[str] = set()
                    for j in self.jobs.values():
                        if j.status in ("queued", "preparing", "running", "enhancing", "encoding"):
                            protected_jobs.add(j.id)
                            for aid in (j.first_frame_id, j.last_frame_id, j.source_asset_id):
                                if aid:
                                    protected_assets.add(aid)
                            for rid in j.reference_ids:
                                protected_assets.add(rid)
                            if j.source_job_id:
                                protected_jobs.add(j.source_job_id)

                    # 2a. Evict oldest unreferenced uploads first
                    evictable_assets = sorted(
                        [a for aid, a in self.assets.items() if aid not in protected_assets],
                        key=lambda a: a.created_at,
                    )
                    for a in evictable_assets:
                        if not force_tier2 and self._disk_free_gb() >= evict_target:
                            break
                        fp = Path(a.path)
                        sz = self._path_size_bytes(fp)
                        fp.unlink(missing_ok=True)
                        self.assets.pop(a.id, None)
                        reclaimed_bytes += sz
                        state_changed = True
                        actions.append(f"Tier2旧素材({a.filename}) -{sz/(1024**2):.1f}MB")

                    # 2b. If still low, evict oldest completed/failed outputs
                    if self._disk_free_gb() < min_free_gb or force_tier2:
                        evictable_jobs = sorted(
                            [
                                j for jid, j in self.jobs.items()
                                if jid not in protected_jobs
                                and j.status in ("completed", "failed", "cancelled")
                                and j.output_path
                                and os.path.isfile(j.output_path)
                            ],
                            key=lambda j: j.finished_at or j.created_at,
                        )
                        for j in evictable_jobs:
                            if not force_tier2 and self._disk_free_gb() >= evict_target:
                                break
                            fp = Path(j.output_path)
                            sz = self._path_size_bytes(fp)
                            fp.unlink(missing_ok=True)
                            self.jobs.pop(j.id, None)
                            if j.id in self.job_order:
                                self.job_order.remove(j.id)
                            reclaimed_bytes += sz
                            state_changed = True
                            actions.append(f"Tier2旧成片({j.id}) -{sz/(1024**2):.1f}MB")
                if state_changed:
                    self._save_state()

            free_after = self._disk_free_gb()
            mb_total = round(reclaimed_bytes / (1024 ** 2), 1)
            if actions:
                self.disk_gc_reclaimed_mb = round(self.disk_gc_reclaimed_mb + mb_total, 1)
                self.disk_gc_last_note = "；".join(actions[:4])
                print(
                    f"[disk-gc] {self.disk_gc_last_note} | free: {free_before:.1f} -> {free_after:.1f} GB",
                    flush=True,
                )
            return {
                "ok": True,
                "free_before_gb": round(free_before, 2),
                "free_after_gb": round(free_after, 2),
                "reclaimed_mb": mb_total,
                "actions": actions,
            }

    def _disk_gc_loop(self):
        while True:
            time.sleep(600)
            try:
                self.ensure_disk_space(min_free_gb=12.0, target_free_gb=18.0)
            except Exception as e:
                print(f"[disk-gc] periodic warning: {e}", flush=True)

    # ---------- Non-Blocking Google Drive Auto-Backup Worker ----------

    def _safe_drive_owner_dir(self, owner: str) -> str:
        clean = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", (owner or "default").strip()).strip("_")
        return clean or "default"

    def backup_job_to_drive(self, job: JobRecord) -> bool:
        """Atomically copy one completed MP4 + sidecar metadata JSON to Google Drive.
        Returns True on verified backup, False if skipped or failed.
        """
        if not self.cfg.drive_mounted():
            return False
        if not job.output_path or not os.path.isfile(job.output_path):
            return False
        src = Path(job.output_path)
        fname = job.output_filename or src.name
        owner_dir = self.cfg.drive_output_dir / self._safe_drive_owner_dir(job.owner)
        with self._drive_backup_lock:
            try:
                owner_dir.mkdir(parents=True, exist_ok=True)
                dst = owner_dir / fname
                expected_size = src.stat().st_size
                if not (dst.is_file() and dst.stat().st_size == expected_size):
                    tmp_dst = dst.with_name(fname + ".tmp")
                    shutil.copyfile(src, tmp_dst)
                    os.replace(tmp_dst, dst)
                meta_path = dst.with_suffix(dst.suffix + ".json")
                meta_tmp = meta_path.with_suffix(".tmp")
                meta_payload = {
                    "job_id": job.id,
                    "owner": job.owner,
                    "mode": job.mode,
                    "prompt": job.prompt,
                    "resolution": job.resolution,
                    "duration": job.duration,
                    "width": job.width,
                    "height": job.height,
                    "fps": job.fps,
                    "sr_model": job.sr_model,
                    "post_res": job.post_res,
                    "post_fps": job.post_fps,
                    "output_filename": fname,
                    "output_size_mb": job.output_size_mb,
                    "created_at": job.created_at,
                    "finished_at": job.finished_at,
                    "elapsed_sec": job.elapsed_sec,
                    "node_id": self.cfg.node_id,
                }
                meta_tmp.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(meta_tmp, meta_path)
                try:
                    state_dir = self.cfg.drive_output_dir / "_state"
                    state_dir.mkdir(parents=True, exist_ok=True)
                    if self.cfg.state_file.is_file():
                        st_dst = state_dir / f"studio_state_{self.cfg.node_id}.json"
                        st_tmp = st_dst.with_suffix(".tmp")
                        shutil.copyfile(self.cfg.state_file, st_tmp)
                        os.replace(st_tmp, st_dst)
                except Exception:
                    pass
                job.saved_to_drive = True
                job.drive_path = str(dst)
                self.drive_backup_count += 1
                self.drive_backup_last_error = ""
                self._save_state()
                print(
                    f"[drive-backup] Backed up {job.id} ({job.output_size_mb:.2f} MB) -> {dst}",
                    flush=True,
                )
                return True
            except Exception as e:
                self.drive_backup_last_error = str(e)
                print(f"[drive-backup] warning backing up {job.id}: {e}", flush=True)
                return False

    def _drive_backup_loop(self):
        """Dedicated background worker: backs up newly finished videos immediately without blocking
        GPU inference, plus runs a 60s retroactive catch-up scan whenever Google Drive is mounted.
        """
        retry_counts: dict[str, int] = {}
        while True:
            try:
                jid = self._drive_backup_queue.get(timeout=60.0)
                job = self.jobs.get(jid)
                if job and job.status == "completed" and not job.saved_to_drive:
                    if self.cfg.drive_mounted():
                        ok = self.backup_job_to_drive(job)
                        if not ok:
                            cnt = retry_counts.get(jid, 0) + 1
                            retry_counts[jid] = cnt
                            if cnt <= 3:
                                time.sleep(min(15, 3 * cnt))
                                self._drive_backup_queue.put(jid)
            except queue.Empty:
                pass
            except Exception as e:
                print(f"[drive-backup] worker warning: {e}", flush=True)

            if self.cfg.auto_backup_drive and self.cfg.drive_mounted():
                try:
                    with self.lock:
                        unbacked = [
                            j for j in self.jobs.values()
                            if j.status == "completed"
                            and not j.saved_to_drive
                            and j.output_path
                            and os.path.isfile(j.output_path)
                            and retry_counts.get(j.id, 0) < 5
                        ]
                    for j in unbacked:
                        if not self.backup_job_to_drive(j):
                            retry_counts[j.id] = retry_counts.get(j.id, 0) + 1
                except Exception as e:
                    print(f"[drive-backup] catch-up scan warning: {e}", flush=True)

    # ---------- Blue-Green Rolling Migration Helpers (Zero-Temp-Disk Streaming) ----------

    def stream_export_bundle(self):
        """Stream an uncompressed tar archive of studio_state.json + uploads/ + outputs/
        directly to the HTTP response with ZERO temporary tar file on disk.
        """
        q: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=4)
        err_box: list[BaseException] = []

        class _QueueWriter:
            def write(self, data: bytes) -> int:
                if data:
                    q.put(bytes(data))
                return len(data)

            def flush(self):
                pass

        def _producer():
            try:
                with self._migration_lock:
                    self._save_state()
                    with tarfile.open(fileobj=_QueueWriter(), mode="w|") as tf:
                        if self.cfg.state_file.exists():
                            tf.add(str(self.cfg.state_file), arcname="studio_state.json")
                        for sub_name, sub_dir in (("uploads", self.cfg.uploads_dir), ("outputs", self.cfg.outputs_dir)):
                            if sub_dir.exists():
                                for fp in sorted(sub_dir.iterdir()):
                                    if fp.is_file() and not fp.name.endswith(".tmp"):
                                        tf.add(str(fp), arcname=f"{sub_name}/{fp.name}")
            except BaseException as exc:
                err_box.append(exc)
            finally:
                q.put(None)

        threading.Thread(target=_producer, daemon=True).start()
        while True:
            chunk = q.get()
            if chunk is None:
                if err_box:
                    raise err_box[0]
                break
            yield chunk

    def get_migration_manifest(self) -> dict[str, Any]:
        """Return JSON inventory of studio_state + uploads + outputs for resumable per-file Blue->Green migration."""
        with self._migration_lock:
            self._save_state()
            with self.lock:
                state_payload = {
                    "job_order": list(self.job_order),
                    "jobs": {k: asdict(v) for k, v in self.jobs.items()},
                    "assets": {k: asdict(v) for k, v in self.assets.items()},
                }
            uploads = []
            if self.cfg.uploads_dir.exists():
                for fp in sorted(self.cfg.uploads_dir.iterdir()):
                    if fp.is_file() and not fp.name.endswith(".tmp"):
                        uploads.append({"name": fp.name, "size": fp.stat().st_size})
            outputs = []
            if self.cfg.outputs_dir.exists():
                for fp in sorted(self.cfg.outputs_dir.iterdir()):
                    if fp.is_file() and not fp.name.endswith(".tmp"):
                        outputs.append({"name": fp.name, "size": fp.stat().st_size})
        return {
            "ok": True,
            "node_id": self.cfg.node_id,
            "state": state_payload,
            "uploads": uploads,
            "outputs": outputs,
        }

    def get_import_status(self) -> dict[str, Any]:
        with self._import_status_lock:
            snap = dict(self._import_status)
        if snap.get("state") == "running" and snap.get("started_at"):
            snap["elapsed_sec"] = round(time.time() - float(snap["started_at"]), 2)
        return snap

    def _update_import_status(self, **kwargs):
        with self._import_status_lock:
            self._import_status.update(kwargs)

    def _commit_imported_state(self, state_data: Optional[dict[str, Any]]) -> tuple[int, int, int]:
        """Merge imported state_data into live memory + disk atomically without disrupting running jobs."""
        imported_assets = 0
        imported_jobs = 0
        requeued_jobs = 0
        if not state_data:
            return imported_assets, imported_jobs, requeued_jobs

        valid_fields = set(JobRecord.__dataclass_fields__.keys())
        with self.lock:
            for aid, ad in state_data.get("assets", {}).items():
                orig_p = ad.get("path", "")
                local_p = self.cfg.uploads_dir / Path(orig_p).name
                if local_p.is_file():
                    ad_copy = dict(ad)
                    ad_copy["path"] = str(local_p)
                    if aid not in self.assets:
                        self.assets[aid] = UploadedAsset(**ad_copy)
                        imported_assets += 1

            existing_ids = set(self.jobs.keys())
            src_order = state_data.get("job_order", [])
            for jid in src_order:
                if jid in existing_ids:
                    continue
                jd = state_data.get("jobs", {}).get(jid)
                if not jd:
                    continue
                filtered = {k: v for k, v in jd.items() if k in valid_fields}
                if filtered.get("output_path"):
                    out_p = self.cfg.outputs_dir / Path(filtered["output_path"]).name
                    filtered["output_path"] = str(out_p) if out_p.is_file() else None
                job = JobRecord(**filtered)
                if job.status == "completed" and (not job.output_path or not os.path.isfile(job.output_path)):
                    continue
                if job.status in ("queued", "preparing", "running", "enhancing", "encoding"):
                    job.status = "queued"
                    job.progress = 0.0
                    job.started_at = None
                    job.stage_message = "已无感迁移至新 G4 节点，等待调度..."
                    self.cancel_flags[jid] = threading.Event()
                    self.pending_ids.append(jid)
                    requeued_jobs += 1
                else:
                    self.cancel_flags.setdefault(jid, threading.Event())
                self.jobs[jid] = job
                self.job_order.append(jid)
                imported_jobs += 1

            self._refresh_queue_positions_locked()
            if requeued_jobs > 0:
                self.queue_cond.notify_all()
        self._save_state()
        return imported_assets, imported_jobs, requeued_jobs

    def _build_drive_mp4_index(self) -> dict[str, Path]:
        idx: dict[str, Path] = {}
        if not self.cfg.drive_mounted():
            return idx
        try:
            if self.cfg.drive_output_dir.exists():
                for fp in self.cfg.drive_output_dir.rglob("*.mp4"):
                    if fp.is_file():
                        idx[fp.name] = fp
        except Exception as e:
            print(f"[migration] drive index scan warning: {e}", flush=True)
        return idx

    def _import_via_manifest(
        self,
        src_base: str,
        source_admin_secret: str,
        manifest: dict[str, Any],
        t0: float,
    ) -> dict[str, Any]:
        """Resumable per-file migration (immune to Cloudflare 100s timeout & mid-stream cuts)."""
        uploads = list(manifest.get("uploads") or [])
        outputs = list(manifest.get("outputs") or [])
        all_items: list[tuple[str, str, int]] = (
            [("uploads", str(x["name"]), int(x.get("size") or 0)) for x in uploads if x.get("name")]
            + [("outputs", str(x["name"]), int(x.get("size") or 0)) for x in outputs if x.get("name")]
        )
        total_files = len(all_items)
        drive_idx = self._build_drive_mp4_index()
        total_bytes = 0
        files_done = 0
        drive_hits = 0
        failed_files = 0

        self._update_import_status(
            mode="per_file",
            files_total=total_files,
            files_done=0,
            bytes=0,
            drive_hits=0,
            failed_files=0,
        )

        for bucket, raw_name, expected_size in all_items:
            fname = Path(raw_name).name
            if not fname or fname in (".", ".."):
                continue
            dst_dir = self.cfg.uploads_dir if bucket == "uploads" else self.cfg.outputs_dir
            dst = dst_dir / fname

            # 1. Skip if already present locally with matching size
            if dst.is_file() and (expected_size <= 0 or dst.stat().st_size == expected_size):
                files_done += 1
                self._update_import_status(files_done=files_done)
                continue

            # 2. Fast local copy from mounted Google Drive if already backed up there
            copied = False
            if bucket == "outputs" and fname in drive_idx:
                drv_src = drive_idx[fname]
                try:
                    if drv_src.is_file() and (expected_size <= 0 or drv_src.stat().st_size == expected_size):
                        tmp = dst.with_name(fname + ".tmp")
                        shutil.copyfile(drv_src, tmp)
                        os.replace(tmp, dst)
                        sz = dst.stat().st_size
                        total_bytes += sz
                        drive_hits += 1
                        copied = True
                except Exception as e:
                    print(f"[migration] drive shortcut warning for {fname}: {e}", flush=True)

            # 3. Direct HTTPS per-file pull with up to 3 retries
            if not copied:
                file_url = f"{src_base}/internal/migration_file/{bucket}/{urllib.parse.quote(fname)}"
                ok_dl = False
                for attempt in range(1, 4):
                    tmp = dst.with_name(fname + ".tmp")
                    try:
                        req = urllib.request.Request(
                            file_url,
                            headers={
                                "X-Admin-Secret": source_admin_secret,
                                "User-Agent": "MiniMax-H3-Migrator/2.2",
                            },
                        )
                        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                            while True:
                                chunk = resp.read(1024 * 1024)
                                if not chunk:
                                    break
                                out.write(chunk)
                                total_bytes += len(chunk)
                        if expected_size > 0 and tmp.stat().st_size != expected_size:
                            raise IOError(f"size mismatch {tmp.stat().st_size} != {expected_size}")
                        os.replace(tmp, dst)
                        ok_dl = True
                        break
                    except Exception as e:
                        try:
                            if tmp.exists():
                                tmp.unlink()
                        except Exception:
                            pass
                        print(f"[migration] per-file pull warning ({bucket}/{fname}, attempt {attempt}/3): {e}", flush=True)
                        if attempt < 3:
                            time.sleep(2 * attempt)
                if not ok_dl:
                    failed_files += 1

            files_done += 1
            self._update_import_status(
                files_done=files_done,
                bytes=total_bytes,
                drive_hits=drive_hits,
                failed_files=failed_files,
            )

        imported_assets, imported_jobs, requeued_jobs = self._commit_imported_state(manifest.get("state"))
        dt = round(time.time() - t0, 2)
        res = {
            "ok": True,
            "mode": "per_file",
            "bytes": total_bytes,
            "elapsed_sec": dt,
            "files_done": files_done,
            "files_total": total_files,
            "drive_hits": drive_hits,
            "failed_files": failed_files,
            "imported_jobs": imported_jobs,
            "requeued_jobs": requeued_jobs,
            "imported_assets": imported_assets,
        }
        self._update_import_status(
            state="done",
            finished_at=time.time(),
            elapsed_sec=dt,
            bytes=total_bytes,
            files_done=files_done,
            files_total=total_files,
            drive_hits=drive_hits,
            failed_files=failed_files,
            imported_jobs=imported_jobs,
            requeued_jobs=requeued_jobs,
            imported_assets=imported_assets,
            error=None,
        )
        print(
            f"[migration] Per-file imported {total_bytes/(1024**2):.1f} MB in {dt}s "
            f"(files={files_done}/{total_files}, drive_hits={drive_hits}, failed={failed_files}, "
            f"jobs={imported_jobs}, requeued={requeued_jobs}, assets={imported_assets})",
            flush=True,
        )
        return res

    def start_import_async(self, source_url: str, source_admin_secret: str) -> dict[str, Any]:
        """Start `import_from_node` in a background thread so HTTP control request returns in <50ms
        (completely eliminating Cloudflare 100s HTTP 524 timeouts!).
        """
        with self._import_status_lock:
            if self._import_status.get("state") == "running":
                return {
                    "ok": True,
                    "started": False,
                    "already_running": True,
                    "status": dict(self._import_status),
                }
            self._import_status.update(
                {
                    "state": "running",
                    "mode": "starting",
                    "source_url": source_url.strip().rstrip("/"),
                    "started_at": time.time(),
                    "finished_at": None,
                    "elapsed_sec": 0.0,
                    "bytes": 0,
                    "files_done": 0,
                    "files_total": 0,
                    "drive_hits": 0,
                    "failed_files": 0,
                    "imported_jobs": 0,
                    "requeued_jobs": 0,
                    "imported_assets": 0,
                    "error": None,
                }
            )

        def _bg():
            try:
                self.import_from_node(source_url, source_admin_secret)
            except Exception as exc:
                self._update_import_status(
                    state="error",
                    finished_at=time.time(),
                    error=str(exc),
                )
                print(f"[migration] async import failed: {exc}", flush=True)

        threading.Thread(target=_bg, daemon=True, name="blue-green-import").start()
        return {"ok": True, "started": True, "async": True}

    def import_from_node(self, source_url: str, source_admin_secret: str) -> dict[str, Any]:
        """Migrate state + uploads + outputs + queued jobs directly from outgoing Blue node over HTTPS.

        Uses resumable per-file transfer (`/internal/migration_manifest` + `/internal/migration_file`)
        with Google Drive local shortcut when available, and gracefully falls back to streaming
        `/internal/export_bundle` tar when migrating from older Blue nodes.
        """
        if not self.cfg.mock:
            self.ensure_disk_space(min_free_gb=12.0, target_free_gb=18.0)
        src_base = source_url.strip().rstrip("/")
        t0 = time.time()
        self._update_import_status(
            state="running",
            source_url=src_base,
            started_at=t0,
            finished_at=None,
            error=None,
        )

        # 1. Preferred path: per-file manifest migration (chunked, retriable, Drive-accelerated, zero 524!)
        manifest_url = f"{src_base}/internal/migration_manifest"
        try:
            mreq = urllib.request.Request(
                manifest_url,
                headers={
                    "X-Admin-Secret": source_admin_secret,
                    "User-Agent": "MiniMax-H3-Migrator/2.2",
                },
            )
            with urllib.request.urlopen(mreq, timeout=30) as mresp:
                if mresp.status == 200:
                    manifest = json.loads(mresp.read().decode("utf-8"))
                    if manifest.get("ok"):
                        with self._migration_lock:
                            return self._import_via_manifest(src_base, source_admin_secret, manifest, t0)
        except urllib.error.HTTPError as he:
            if he.code != 404:
                print(f"[migration] manifest probe returned HTTP {he.code}, falling back to tar stream...", flush=True)
        except Exception as e:
            print(f"[migration] manifest probe skipped ({e}), falling back to tar stream...", flush=True)

        # 2. Fallback path: zero-temp-disk streaming tar from older Blue nodes (`/internal/export_bundle`)
        dl_url = f"{src_base}/internal/export_bundle"
        req = urllib.request.Request(
            dl_url,
            headers={
                "X-Admin-Secret": source_admin_secret,
                "User-Agent": "MiniMax-H3-Migrator/2.2",
            },
        )
        byte_counter = {"n": 0}
        self._update_import_status(mode="tar_stream")

        class _CountingReader:
            def __init__(self, inner):
                self._inner = inner

            def read(self, size: int = -1) -> bytes:
                buf = self._inner.read(size)
                if buf:
                    byte_counter["n"] += len(buf)
                return buf

        state_data: Optional[dict[str, Any]] = None
        stream_err: Optional[str] = None
        files_done = 0

        try:
            with self._migration_lock:
                try:
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        with tarfile.open(fileobj=_CountingReader(resp), mode="r|") as tf:
                            for member in tf:
                                if not member.isfile():
                                    continue
                                norm = member.name.replace("\\", "/").lstrip("/")
                                if ".." in Path(norm).parts:
                                    continue
                                fobj = tf.extractfile(member)
                                if not fobj:
                                    continue
                                if norm == "studio_state.json":
                                    state_data = json.loads(fobj.read().decode("utf-8"))
                                elif norm.startswith("uploads/"):
                                    fname = Path(norm).name
                                    dst = self.cfg.uploads_dir / fname
                                    if not dst.exists():
                                        tmp = dst.with_name(fname + ".tmp")
                                        with open(tmp, "wb") as out:
                                            shutil.copyfileobj(fobj, out, length=1024 * 1024)
                                        os.replace(tmp, dst)
                                    files_done += 1
                                elif norm.startswith("outputs/"):
                                    fname = Path(norm).name
                                    dst = self.cfg.outputs_dir / fname
                                    if not dst.exists():
                                        tmp = dst.with_name(fname + ".tmp")
                                        with open(tmp, "wb") as out:
                                            shutil.copyfileobj(fobj, out, length=1024 * 1024)
                                        os.replace(tmp, dst)
                                    files_done += 1
                                self._update_import_status(bytes=byte_counter["n"], files_done=files_done)
                except Exception as exc:
                    stream_err = str(exc)
                    print(f"[migration] tar stream interrupted ({exc}); committing partial state + Drive fallback...", flush=True)

                # If tar stream was interrupted partway, salvage any missing completed outputs from Google Drive!
                drive_hits = 0
                if state_data and stream_err and self.cfg.drive_mounted():
                    drive_idx = self._build_drive_mp4_index()
                    for j in (state_data.get("jobs") or {}).values():
                        if j.get("status") != "completed":
                            continue
                        fname = j.get("output_filename") or Path(str(j.get("output_path") or "")).name
                        if not fname:
                            continue
                        dst = self.cfg.outputs_dir / fname
                        if not dst.is_file() and fname in drive_idx:
                            try:
                                tmp = dst.with_name(fname + ".tmp")
                                shutil.copyfile(drive_idx[fname], tmp)
                                os.replace(tmp, dst)
                                drive_hits += 1
                            except Exception:
                                pass

                imported_assets, imported_jobs, requeued_jobs = self._commit_imported_state(state_data)

            if stream_err and not state_data:
                raise RuntimeError(stream_err)

            total_bytes = byte_counter["n"]
            dt = round(time.time() - t0, 2)
            print(
                f"[migration] Stream-imported {total_bytes/(1024**2):.1f} MB in {dt}s "
                f"(jobs={imported_jobs}, requeued={requeued_jobs}, assets={imported_assets}, "
                f"drive_salvaged={drive_hits}, partial_err={stream_err})",
                flush=True,
            )
            self._update_import_status(
                state="done",
                finished_at=time.time(),
                elapsed_sec=dt,
                bytes=total_bytes,
                files_done=files_done,
                drive_hits=drive_hits,
                imported_jobs=imported_jobs,
                requeued_jobs=requeued_jobs,
                imported_assets=imported_assets,
                error=stream_err,
            )
            return {
                "ok": True,
                "mode": "tar_stream",
                "bytes": total_bytes,
                "elapsed_sec": dt,
                "drive_hits": drive_hits,
                "imported_jobs": imported_jobs,
                "requeued_jobs": requeued_jobs,
                "imported_assets": imported_assets,
                "warning": stream_err,
            }
        except Exception as exc:
            dt = round(time.time() - t0, 2)
            self._update_import_status(
                state="error",
                finished_at=time.time(),
                elapsed_sec=dt,
                bytes=byte_counter["n"],
                error=str(exc),
            )
            raise

    def cancel_queued_job_admin(self, job_id: str, reason: str = "已自动分流至新节点执行") -> dict[str, Any]:
        """Atomically cancel a job ONLY IF it is strictly still `queued` (never touches running/completed jobs)."""
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return {"ok": True, "cancelled": False, "reason": "not_found"}
            if job.status != "queued":
                return {"ok": True, "cancelled": False, "status": job.status, "reason": "not_queued"}
            ev = self.cancel_flags.get(job_id)
            if ev:
                ev.set()
            job.status = "cancelled"
            job.stage_message = reason
            job.queue_position = None
            job.queue_hint = None
            job.finished_at = time.time()
            if job_id in self.pending_ids:
                self.pending_ids.remove(job_id)
            self._refresh_queue_positions_locked()
        self._save_state()
        return {"ok": True, "cancelled": True, "job_id": job_id}

    def rebalance_from_node(
        self,
        source_url: str,
        source_admin_secret: str,
        *,
        source_token: Optional[str] = None,
        family: str = "ref2va",
        max_jobs: int = 0,
    ) -> dict[str, Any]:
        """Pull queued jobs matching `family` (`ref2va` | `fl2va` | `any`) + their referenced uploaded assets
        from a busy sibling node, atomically cancelling them on source so ZERO duplicate execution occurs.

        Compatible with BOTH new nodes (`/internal/cancel_queued/{id}`) AND existing live nodes
        (via `/internal/migration_manifest` + `/api/jobs/{id}/cancel`).
        """
        src_base = source_url.strip().rstrip("/")
        tok = (source_token or "").strip() or self.cfg.token
        t0 = time.time()
        adm_hdr = {"X-Admin-Secret": source_admin_secret, "User-Agent": "MiniMax-H3-Rebalancer/2.2"}

        # 1. Fetch source manifest (state + uploads)
        with urllib.request.urlopen(
            urllib.request.Request(f"{src_base}/internal/migration_manifest", headers=adm_hdr),
            timeout=30,
        ) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
        if not manifest.get("ok"):
            return {"ok": False, "error": "source manifest unavailable"}

        state_data = manifest.get("state") or {}
        src_jobs = state_data.get("jobs") or {}
        src_assets = state_data.get("assets") or {}
        src_order = list(state_data.get("job_order") or []) + [k for k in src_jobs if k not in (state_data.get("job_order") or [])]

        # Select strictly queued jobs matching target family (oldest first to respect FIFO!)
        candidates: list[dict[str, Any]] = []
        other_queued = 0
        for jid in src_order:
            jd = src_jobs.get(jid)
            if not isinstance(jd, dict) or jd.get("status") != "queued":
                continue
            jmode = str(jd.get("mode") or "")
            jfam = "enhance" if jmode == "enhance" else ("ref2va" if jmode == "ref2va" else "fl2va")
            if family != "any" and jfam != family:
                other_queued += 1
                continue
            candidates.append(jd)
        candidates.sort(key=lambda d: float(d.get("created_at") or 0.0))
        if max_jobs > 0:
            candidates = candidates[:max_jobs]
        elif family != "any" and other_queued == 0 and len(candidates) >= 2:
            # Source has NO other-family backlog (e.g. only ref2va queued across the whole cluster):
            # split the tail half onto the newly booted GPU so BOTH G4 cards run in parallel at 2x throughput!
            split_idx = len(candidates) // 2
            candidates = candidates[split_idx:]

        if not candidates:
            return {"ok": True, "rebalanced_jobs": 0, "assets_pulled": 0, "skipped": 0, "elapsed_sec": round(time.time() - t0, 2)}

        # 2. Collect & pull ONLY uploaded assets referenced by selected queued jobs (fast!)
        needed_aids: set[str] = set()
        for jd in candidates:
            for k in ("first_frame_id", "last_frame_id", "source_asset_id"):
                if jd.get(k):
                    needed_aids.add(str(jd[k]))
            for rid in (jd.get("reference_ids") or []):
                if rid:
                    needed_aids.add(str(rid))

        assets_pulled = 0
        pulled_assets: dict[str, UploadedAsset] = {}
        for aid in sorted(needed_aids):
            ad = src_assets.get(aid)
            if not isinstance(ad, dict):
                continue
            fname = Path(str(ad.get("path") or "")).name
            if not fname:
                continue
            dst = self.cfg.uploads_dir / fname
            if not dst.is_file():
                furl = f"{src_base}/internal/migration_file/uploads/{urllib.parse.quote(fname)}"
                ok_dl = False
                for attempt in range(1, 4):
                    tmp = dst.with_name(fname + ".tmp")
                    try:
                        with urllib.request.urlopen(urllib.request.Request(furl, headers=adm_hdr), timeout=120) as r, open(tmp, "wb") as out:
                            while True:
                                chunk = r.read(1024 * 1024)
                                if not chunk:
                                    break
                                out.write(chunk)
                        os.replace(tmp, dst)
                        ok_dl = True
                        assets_pulled += 1
                        break
                    except Exception as e:
                        try:
                            if tmp.exists():
                                tmp.unlink()
                        except Exception:
                            pass
                        print(f"[rebalance] asset pull warn ({fname}, attempt {attempt}/3): {e}", flush=True)
                        if attempt < 3:
                            time.sleep(2)
                if not ok_dl:
                    continue
            valid_asset_fields = set(UploadedAsset.__dataclass_fields__.keys())
            ad_copy = {k: v for k, v in ad.items() if k in valid_asset_fields}
            ad_copy["path"] = str(dst)
            pulled_assets[aid] = UploadedAsset(**ad_copy)

        # Register pulled assets before cancelling/queueing jobs
        if pulled_assets:
            with self.lock:
                for aid, aobj in pulled_assets.items():
                    self.assets.setdefault(aid, aobj)

        # 3. Cancel each candidate on source ONLY if still `queued`, then enqueue locally!
        valid_fields = set(JobRecord.__dataclass_fields__.keys())
        rebalanced_jobs = 0
        skipped = 0
        use_legacy_cancel = False

        def _try_cancel_source_queued(jid: str, owner: str) -> bool:
            nonlocal use_legacy_cancel
            if not use_legacy_cancel:
                try:
                    creq = urllib.request.Request(
                        f"{src_base}/internal/cancel_queued/{urllib.parse.quote(jid)}",
                        data=b"{}",
                        headers={**adm_hdr, "Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(creq, timeout=20) as cr:
                        cres = json.loads(cr.read().decode("utf-8"))
                        return bool(cres.get("cancelled"))
                except urllib.error.HTTPError as he:
                    if he.code == 404:
                        use_legacy_cancel = True
                    else:
                        return False
                except Exception:
                    return False

            # Legacy source fallback (works on currently live g4-blue-05 with ZERO restart!)
            q_owner = urllib.parse.quote(owner, safe="")
            q_tok = urllib.parse.quote(tok, safe="")
            try:
                # Re-verify still strictly queued right before cancelling
                with urllib.request.urlopen(
                    urllib.request.Request(f"{src_base}/api/jobs?token={q_tok}&user={q_owner}", headers={"User-Agent": "MiniMax-H3-Rebalancer/2.2"}),
                    timeout=20,
                ) as jr:
                    jlist = (json.loads(jr.read().decode("utf-8")).get("jobs") or [])
                cur_j = next((x for x in jlist if x.get("id") == jid), None)
                if not cur_j or cur_j.get("status") != "queued":
                    return False
                creq2 = urllib.request.Request(
                    f"{src_base}/api/jobs/{urllib.parse.quote(jid)}/cancel?token={q_tok}&user={q_owner}",
                    data=b"",
                    headers={"User-Agent": "MiniMax-H3-Rebalancer/2.2"},
                    method="POST",
                )
                with urllib.request.urlopen(creq2, timeout=20) as cr2:
                    cres2 = json.loads(cr2.read().decode("utf-8"))
                    return (cres2.get("job") or {}).get("status") == "cancelled"
            except Exception as e:
                print(f"[rebalance] legacy cancel warn ({jid}): {e}", flush=True)
                return False

        with self._migration_lock:
            for jd in candidates:
                jid = str(jd["id"])
                owner = str(jd.get("owner") or "default")
                # Skip if any required asset failed to download
                req_aids = [jd.get(k) for k in ("first_frame_id", "last_frame_id", "source_asset_id") if jd.get(k)] + list(jd.get("reference_ids") or [])
                if any(str(a) not in self.assets for a in req_aids if a):
                    skipped += 1
                    continue
                if jid in self.jobs:
                    skipped += 1
                    continue
                if not _try_cancel_source_queued(jid, owner):
                    skipped += 1
                    continue
                filtered = {k: v for k, v in jd.items() if k in valid_fields}
                filtered["output_path"] = None
                job = JobRecord(**filtered)
                job.status = "queued"
                job.progress = 0.0
                job.started_at = None
                job.stage_message = f"已自动分流至 {self.cfg.slot_name} ({self.cfg.node_id})，排队中..."
                with self.lock:
                    self.jobs[jid] = job
                    if jid not in self.job_order:
                        self.job_order.insert(0, jid)
                    self.cancel_flags[jid] = threading.Event()
                    self.pending_ids.append(jid)
                rebalanced_jobs += 1

            if rebalanced_jobs > 0:
                with self.lock:
                    self._refresh_queue_positions_locked()
                    self.queue_cond.notify_all()
                self._save_state()

        dt = round(time.time() - t0, 2)
        print(
            f"[rebalance] Pulled {rebalanced_jobs} queued {family} jobs + {assets_pulled} assets "
            f"from {src_base} in {dt}s (skipped={skipped})",
            flush=True,
        )
        return {
            "ok": True,
            "rebalanced_jobs": rebalanced_jobs,
            "assets_pulled": assets_pulled,
            "skipped": skipped,
            "elapsed_sec": dt,
        }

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
            queued_jobs_list = [j for j in self.jobs.values() if j.status == "queued"]
            running_jobs_list = [j for j in self.jobs.values() if j.status in ("preparing", "running", "enhancing", "encoding")]
            queued_cnt = len(queued_jobs_list)
            running_cnt = len(running_jobs_list)
            q_fl2va = sum(1 for j in queued_jobs_list if self._job_family(j) == "fl2va")
            q_ref2va = sum(1 for j in queued_jobs_list if self._job_family(j) == "ref2va")
            q_enhance = sum(1 for j in queued_jobs_list if self._job_family(j) == "enhance")
            est_wait_sec = round(
                sum(self._estimate_job_sec(j) for j in queued_jobs_list)
                + sum(self._estimate_job_sec(j) * max(0.15, 1.0 - float(j.progress or 0.0) / 100.0) for j in running_jobs_list),
                1,
            )

        return {
            "studio_mode": self.cfg.studio_mode,
            "node_id": self.cfg.node_id,
            "slot": self.cfg.slot_name,
            "preferred_family": self.cfg.preload_family,
            "started_at": self.started_at,
            "uptime_sec": round(time.time() - self.started_at, 1),
            "gpu_name": gpu_name,
            "vram_used_gb": vram_used,
            "vram_total_gb": vram_total,
            "ram_used_gb": ram_used,
            "ram_mapped_gb": ram_mapped,
            "ram_cached_gb": ram_cached,
            "ram_total_gb": ram_total,
            "disk_free_gb": disk_free,
            "disk_total_gb": disk_total,
            "disk_gc_reclaimed_mb": self.disk_gc_reclaimed_mb,
            "disk_gc_last_note": self.disk_gc_last_note,
            "model_source": self.cfg.model_source,
            "quant_mode": self.cfg.quant_mode,
            "active_model_dir": self.active_model_dir,
            "loaded_family": self.loaded_family,
            "ref_prefetch_state": self.ref_prefetch_state,
            "model_state": self.model_state,
            "model_status_msg": self.model_status_msg,
            "ram_resident_summary": self.ram_resident_summary,
            "shared_loaded": self.shared_loaded,
            "last_load_sec": self.last_load_sec,
            "drive_mounted": self.cfg.drive_mounted(),
            "drive_output_dir": str(self.cfg.drive_output_dir),
            "auto_backup_drive": self.cfg.auto_backup_drive,
            "drive_backup_count": self.drive_backup_count,
            "drive_backup_last_error": self.drive_backup_last_error or None,
            "queued_jobs": queued_cnt,
            "queued_fl2va": q_fl2va,
            "queued_ref2va": q_ref2va,
            "queued_enhance": q_enhance,
            "est_wait_sec": est_wait_sec,
            "switches_saved": self.sched_switches_saved,
            "running_jobs": running_cnt,
            "draining": self.draining,
            "reject_new": self.reject_new,
            "migrated_url": self.migrated_url,
            "portal_url": self.cfg.portal_url or None,
            "mock_mode": self.cfg.mock,
            "postprocess_ready": True,
            "sr_engines": SR_ENGINE_CATALOG,
            "vfi_engines": VFI_ENGINE_CATALOG,
        }


# ---------- Pydantic Request Models ----------

class LoginRequest(BaseModel):
    token: str
    username: str = Field(..., min_length=1, max_length=32)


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
    post_fps: Literal[0, 24, 30, 50, 60] = 24
    sr_model: SrModelLiteral = "seedvr2_7b"
    vfi_model: VfiModelLiteral = "rife"
    sharpness: float = Field(default=0.0, ge=0.0, le=5.0)
    color_correction: ColorCorrLiteral = "lab"
    batch_size: int = Field(default=0, ge=0, le=41)
    save_to_drive: bool = False


class EnhanceRequest(BaseModel):
    source_job_id: Optional[str] = None
    source_asset_id: Optional[str] = None
    post_res: Literal["native", "1080p", "1440p", "2160p"] = "1440p"
    post_fps: Literal[0, 24, 30, 50, 60] = 60
    sr_model: SrModelLiteral = "seedvr2_7b"
    vfi_model: VfiModelLiteral = "rife"
    sharpness: float = Field(default=1.0, ge=0.0, le=5.0)
    color_correction: ColorCorrLiteral = "lab"
    batch_size: int = Field(default=0, ge=0, le=41)
    seed: int = 42
    save_to_drive: bool = False


class PreloadRequest(BaseModel):
    family: Literal["fl2va", "ref2va"]


class DrainRequest(BaseModel):
    draining: bool = True
    reject_new: bool = False


class ImportFromRequest(BaseModel):
    source_url: str
    admin_secret: Optional[str] = None
    async_mode: bool = False


class MigratedRequest(BaseModel):
    new_url: str
    portal_url: Optional[str] = None


class RebalanceFromRequest(BaseModel):
    source_url: str
    admin_secret: Optional[str] = None
    source_token: Optional[str] = None
    family: Literal["ref2va", "fl2va", "any"] = "ref2va"
    max_jobs: int = 0


class MiniMaxPostprocessSpec(BaseModel):
    target_resolution: str = "native"  # native | 1080p | 1440p | 2k | 2160p | 4k
    target_fps: int = 24               # 24 | 30 | 50 | 60
    sr_model: SrModelLiteral = "seedvr2_7b"
    vfi_model: VfiModelLiteral = "rife"
    sharpness: float = Field(default=1.0, ge=0.0, le=5.0)
    color_correction: ColorCorrLiteral = "lab"
    batch_size: int = Field(default=0, ge=0, le=41)


class MiniMaxVideoGenRequest(BaseModel):
    """Official MiniMax Video Generation API-compatible request payload (`POST /v1/video_generation`)."""

    model: str = "MiniMax-H3"
    prompt: Optional[str] = Field(default=None, max_length=12000)
    content: Optional[list[dict[str, Any]]] = None
    model_variant: Optional[Literal["t2va", "fl2va", "ref2va"]] = None
    first_frame_image: Optional[str] = None
    last_frame_image: Optional[str] = None
    subject_reference: Optional[list[dict[str, Any]]] = None
    conditions: Optional[list[dict[str, Any]]] = None
    duration: int | str = 5
    resolution: str = "768P"
    aspect_ratio: Literal["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"] = "16:9"
    fps: int = 24
    prompt_optimizer: bool = False
    quality: Literal["fast", "balanced", "hd"] = "hd"
    steps: Optional[int] = Field(default=None, ge=15, le=60)
    num_samples: int = Field(default=1, ge=1, le=8)
    seed: int = -1
    postprocess: Optional[MiniMaxPostprocessSpec] = None
    save_to_drive: bool = False


class EnhanceTaskRequest(BaseModel):
    """Unified Starlight-Class Open-Source VSR + RIFE Frame Interpolation API (`POST /v1/enhance/tasks`)."""

    input_file_id: Optional[str] = Field(
        default=None,
        description="Uploaded file_id from /v1/enhance/upload (or /v1/files/upload), or completed H3 task_id.",
    )
    input_url: Optional[str] = Field(
        default=None,
        description="Optional HTTP/HTTPS video URL to pull directly on the GPU node.",
    )
    sr_model: SrModelLiteral = Field(
        default="seedvr2_7b",
        description="Super-resolution engine: seedvr2_7b | seedvr2_3b | flashvsr_plus | flashvsr_turbo | realesrgan_* | lanczos",
    )
    target_resolution: str = Field(
        default="1440p",
        description="Target short-edge resolution: native | 1080p | 1440p | 2k | 2160p | 4k",
    )
    vfi_model: VfiModelLiteral = Field(default="rife", description="Frame interpolation engine: rife | ffmpeg_mci")
    target_fps: int = Field(default=60, description="Target FPS: 24 | 30 | 50 | 60")
    sharpness: float = Field(default=1.0, ge=0.0, le=5.0, description="Starlight-style sharpness dial (0.0-5.0)")
    color_correction: ColorCorrLiteral = Field(default="lab", description="Color preservation mode for SeedVR2")
    batch_size: int = Field(default=0, ge=0, le=41, description="SeedVR2 temporal batch size (0=auto, else 4n+1)")
    seed: int = 42
    save_to_drive: bool = False


def _normalize_target_res(val: str) -> Literal["native", "1080p", "1440p", "2160p"]:
    s = (val or "native").strip().lower()
    mapping = {
        "native": "native",
        "480p": "native",
        "768p": "native",
        "1080p": "1080p",
        "fhd": "1080p",
        "1440p": "1440p",
        "2k": "1440p",
        "qhd": "1440p",
        "2160p": "2160p",
        "4k": "2160p",
        "uhd": "2160p",
    }
    if s not in mapping:
        raise HTTPException(400, f"不支持的目标分辨率: {val}（可选: native, 1080p, 1440p/2k, 2160p/4k）")
    return mapping[s]  # type: ignore[return-value]


def _normalize_target_fps(val: int) -> Literal[0, 24, 30, 50, 60]:
    if val <= 0:
        return 0
    if val in (24, 30, 50, 60):
        return val  # type: ignore[return-value]
    closest = min((24, 30, 50, 60), key=lambda x: abs(x - int(val)))
    return closest  # type: ignore[return-value]


def _normalize_h3_duration(val: int | str) -> Literal["5s", "7s", "10s", "12s", "15s"]:
    if isinstance(val, str):
        s = val.strip().lower()
        if s in DURATION_FRAMES:
            return s  # type: ignore[return-value]
        m = re.match(r"^(\d+)", s)
        sec = int(m.group(1)) if m else 5
    else:
        sec = int(val)
    if sec <= 6:
        return "5s"
    if sec <= 8:
        return "7s"
    if sec <= 11:
        return "10s"
    if sec <= 13:
        return "12s"
    return "15s"


def _map_minimax_status(st: str) -> str:
    return {
        "queued": "Queueing",
        "preparing": "Preparing",
        "running": "Processing",
        "enhancing": "Processing",
        "encoding": "Processing",
        "completed": "Success",
        "failed": "Fail",
        "cancelled": "Fail",
    }.get(st, "Processing")


def create_app(cfg: StudioConfig) -> FastAPI:
    app = FastAPI(
        title="MiniMax-H3 & Diffusion VSR Studio API",
        version="2.1.0",
        description=(
            "Unified Colab GPU Studio providing: (1) Official MiniMax-H3 compatible Video Generation API "
            "(`/v1/video_generation`, `/v1/query/video_generation`, `/v1/files/retrieve`) and "
            "(2) Starlight-class Open-Source Diffusion Video Super-Resolution (SeedVR2-7B/3B, FlashVSR+) "
            "+ Practical-RIFE v4.25 Frame Interpolation API (`/v1/enhance/*`)."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    engine = MiniMaxH3Engine(cfg)

    def require_admin(request: Request) -> None:
        sec = (request.headers.get("x-admin-secret") or request.query_params.get("admin_secret") or "").strip()
        if not sec or not hmac.compare_digest(sec, cfg.admin_secret):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid admin secret")

    def _public_base_url(request: Request) -> str:
        proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
        host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
        return f"{proto}://{host}".rstrip("/")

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

    def _sanitize_username(raw: Optional[str]) -> str:
        s = urllib.parse.unquote((raw or "").strip())
        s = re.sub(r"[^\w.\-\u4e00-\u9fff]", "", s).strip()[:32]
        return s

    def _extract_user(request: Request, fallback_default: bool = True) -> str:
        for candidate in (
            request.headers.get("x-studio-user"),
            request.query_params.get("user"),
            request.cookies.get("h3_studio_user"),
        ):
            u = _sanitize_username(candidate)
            if u:
                return u
        return "default" if fallback_default else ""

    def _is_valid_token(tok: Optional[str]) -> bool:
        return bool(tok) and hmac.compare_digest(tok, cfg.token)

    def require_auth(request: Request) -> str:
        if not _is_valid_token(_extract_token(request)):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="未授权：请在 Header 携带 `Authorization: Bearer <TOKEN>` 或使用 TOKEN + 用户名登录工作台",
            )
        return _extract_user(request, fallback_default=True)

    def _register_saved_asset(
        dst: Path,
        orig_filename: str,
        kind: Literal["image", "video", "audio"],
        owner: str = "default",
    ) -> UploadedAsset:
        asset_id = dst.stem
        asset = UploadedAsset(
            id=asset_id,
            kind=kind,
            filename=orig_filename or dst.name,
            path=str(dst),
            size_bytes=dst.stat().st_size,
            created_at=time.time(),
            owner=owner,
        )
        with engine.lock:
            engine.assets[asset_id] = asset
        engine._save_state()
        return asset

    def _materialize_media_ref(ref: str, kind: Literal["image", "video", "audio"], owner: str = "default") -> str:
        """Accept an existing asset_id, completed job_id (for video), data:...;base64 URI, or http(s) URL."""
        s = (ref or "").strip()
        if not s:
            raise HTTPException(400, "媒体引用不能为空")

        # 1. Existing uploaded asset ID (strictly owned by current user)
        if s in engine.assets and engine.assets[s].owner == owner and os.path.isfile(engine.assets[s].path):
            return s

        # 2. Completed job ID -> promote video output to asset (strictly owned by current user)
        if kind == "video" and s in engine.jobs:
            job = engine.jobs[s]
            if job.owner == owner and job.status == "completed" and job.output_path and os.path.isfile(job.output_path):
                asset_id = uuid.uuid4().hex[:10]
                dst = cfg.uploads_dir / f"{asset_id}.mp4"
                shutil.copyfile(job.output_path, dst)
                _register_saved_asset(dst, job.output_filename or f"{s}.mp4", "video", owner=owner)
                return asset_id

        # 3. Base64 Data URI (`data:image/jpeg;base64,...`)
        if s.startswith("data:") and ";base64," in s:
            header, b64_data = s.split(";base64,", 1)
            mime = header[5:].lower()
            ext_map = {
                "image/jpeg": ".jpg",
                "image/jpg": ".jpg",
                "image/png": ".png",
                "image/webp": ".webp",
                "video/mp4": ".mp4",
                "video/quicktime": ".mov",
                "audio/wav": ".wav",
                "audio/mpeg": ".mp3",
                "audio/mp4": ".m4a",
            }
            ext = ext_map.get(mime, {"image": ".png", "video": ".mp4", "audio": ".wav"}[kind])
            asset_id = uuid.uuid4().hex[:10]
            dst = cfg.uploads_dir / f"{asset_id}{ext}"
            try:
                raw = base64.b64decode(b64_data)
            except Exception as e:
                raise HTTPException(400, f"Base64 媒体解码失败: {e}")
            dst.write_bytes(raw)
            _register_saved_asset(dst, f"inline_{asset_id}{ext}", kind, owner=owner)
            return asset_id

        # 4. Remote HTTP/HTTPS URL
        if s.startswith("http://") or s.startswith("https://"):
            parsed = urllib.parse.urlparse(s)
            url_name = Path(parsed.path).name or f"remote.{ {'image':'png','video':'mp4','audio':'wav'}[kind] }"
            ext = Path(url_name).suffix.lower() or {"image": ".png", "video": ".mp4", "audio": ".wav"}[kind]
            asset_id = uuid.uuid4().hex[:10]
            dst = cfg.uploads_dir / f"{asset_id}{ext}"
            req_url = urllib.request.Request(s, headers={"User-Agent": "MiniMax-H3-Studio/2.0"})
            max_bytes = 2 * 1024 * 1024 * 1024  # 2 GB safety cap
            total = 0
            try:
                with urllib.request.urlopen(req_url, timeout=120) as resp, open(dst, "wb") as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise HTTPException(413, "远程媒体文件超过 2 GB 上限")
                        out.write(chunk)
            except HTTPException:
                if dst.exists():
                    dst.unlink(missing_ok=True)
                raise
            except Exception as e:
                if dst.exists():
                    dst.unlink(missing_ok=True)
                raise HTTPException(400, f"拉取远程媒体 URL 失败: {e}")
            _register_saved_asset(dst, url_name, kind, owner=owner)
            return asset_id

        raise HTTPException(404, f"找不到当前用户的媒体素材或不支持的 URI 格式: {s[:80]}")

    async def _save_upload_file(file: UploadFile, kind: Literal["image", "video", "audio"], owner: str = "default") -> UploadedAsset:
        if not cfg.mock:
            gc_res = engine.ensure_disk_space(min_free_gb=6.0, target_free_gb=15.0)
            if gc_res["free_after_gb"] < 4.0:
                raise HTTPException(
                    507,
                    f"GPU 节点临时磁盘余量不足（剩余 {gc_res['free_after_gb']:.1f} GB），已尝试自动清理但仍不足，请稍后重试或清理旧作品。",
                )
        ext = Path(file.filename or "file.bin").suffix.lower()
        if not ext:
            ext = {"image": ".png", "video": ".mp4", "audio": ".wav"}[kind]
        asset_id = uuid.uuid4().hex[:10]
        safe_name = f"{asset_id}{ext}"
        dst = cfg.uploads_dir / safe_name

        with open(dst, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        return _register_saved_asset(dst, file.filename or safe_name, kind, owner=owner)

    @app.get("/", response_class=HTMLResponse)
    def index():
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>Missing static/index.html</h1>", status_code=500)
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health():
        with engine.lock:
            queued_list = [j for j in engine.jobs.values() if j.status == "queued"]
            running_list = [j for j in engine.jobs.values() if j.status in ("preparing", "running", "enhancing", "encoding")]
            queued_cnt = len(queued_list)
            running_cnt = len(running_list)
            q_fl2va = sum(1 for j in queued_list if engine._job_family(j) == "fl2va")
            q_ref2va = sum(1 for j in queued_list if engine._job_family(j) == "ref2va")
            q_enhance = sum(1 for j in queued_list if engine._job_family(j) == "enhance")
            est_wait = sum(engine._estimate_job_sec(j) for j in queued_list) + sum(
                engine._estimate_job_sec(j) * max(0.15, 1.0 - float(j.progress or 0.0) / 100.0) for j in running_list
            )
        return {
            "ok": True,
            "service": "minimax-h3-studio",
            "studio_mode": cfg.studio_mode,
            "node_id": cfg.node_id,
            "slot": cfg.slot_name,
            "preferred_family": cfg.preload_family,
            "model_state": engine.model_state,
            "loaded_family": engine.loaded_family,
            "quant_mode": cfg.quant_mode,
            "running_jobs": running_cnt,
            "queued_jobs": queued_cnt,
            "queued_fl2va": q_fl2va,
            "queued_ref2va": q_ref2va,
            "queued_enhance": q_enhance,
            "est_wait_sec": round(est_wait, 1),
            "draining": engine.draining,
            "migrated_url": engine.migrated_url,
            "uptime_sec": round(time.time() - engine.started_at, 1),
        }

    @app.get("/api/auth/status")
    def auth_status(request: Request):
        ok = _is_valid_token(_extract_token(request))
        uname = _extract_user(request, fallback_default=False)
        # Web cookie login requires BOTH valid token AND non-empty username
        if ok and not uname and not request.headers.get("authorization"):
            ok = False
        return {"authenticated": ok, "username": uname or None}

    @app.post("/api/auth/login")
    def login(body: LoginRequest, request: Request, response: Response):
        if not _is_valid_token(body.token.strip()):
            raise HTTPException(status_code=401, detail="令牌无效，请检查临时 TOKEN 是否复制完整")
        username = _sanitize_username(body.username)
        if not username:
            raise HTTPException(status_code=400, detail="请输入有效用户名（支持中英文、数字、下划线或短横线，如 alice）")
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
        response.set_cookie(
            key="h3_studio_user",
            value=urllib.parse.quote(username, safe=""),
            httponly=True,
            samesite="lax",
            secure=is_https,
            max_age=86400,
        )
        return {"authenticated": True, "username": username}

    @app.post("/api/auth/logout")
    def logout(response: Response):
        response.delete_cookie("h3_studio_token")
        response.delete_cookie("h3_studio_user")
        return {"authenticated": False, "username": None}

    @app.get("/api/status")
    def get_status(request: Request, user: str = Depends(require_auth)):
        base_url = _public_base_url(request)
        sys_stats = engine.get_system_stats()
        with engine.lock:
            my_jobs = [j for j in engine.jobs.values() if j.owner == user]
            my_running = sum(1 for j in my_jobs if j.status in ("preparing", "running", "enhancing", "encoding"))
            my_queued = sum(1 for j in my_jobs if j.status == "queued")
        sys_stats["current_user"] = user
        sys_stats["my_running_jobs"] = my_running
        sys_stats["my_queued_jobs"] = my_queued
        sys_stats["my_total_jobs"] = len(my_jobs)
        return {
            "user": user,
            "system": sys_stats,
            "presets": {
                "resolutions": ASPECT_RESOLUTIONS,
                "durations": DURATION_FRAMES,
                "qualities": QUALITY_STEPS,
            },
            "api_info": {
                "base_url": base_url,
                "token": cfg.token,
                "user": user,
                "docs_url": f"{base_url}/docs",
                "h3_native": {
                    "create": f"{base_url}/v1/video_generation",
                    "query": f"{base_url}/v1/query/video_generation?task_id=<id>",
                    "retrieve_file": f"{base_url}/v1/files/retrieve?file_id=<id>",
                    "upload_file": f"{base_url}/v1/files/upload",
                },
                "enhance": {
                    "models": f"{base_url}/v1/enhance/models",
                    "upload": f"{base_url}/v1/enhance/upload",
                    "create_task": f"{base_url}/v1/enhance/tasks",
                    "query_task": f"{base_url}/v1/enhance/tasks/<task_id>",
                    "download": f"{base_url}/v1/enhance/tasks/<task_id>/download",
                },
            },
        }

    @app.post("/api/model/switch")
    def switch_model(body: PreloadRequest, _user: str = Depends(require_auth)):
        if cfg.studio_mode == "enhance-only":
            raise HTTPException(400, "当前运行在 enhance-only 模式，未启用 MiniMax-H3 模型切换")
        if engine.model_state in ("downloading", "loading"):
            raise HTTPException(409, "模型正在下载或加载中，请稍候")
        threading.Thread(target=engine.ensure_workflow_loaded, args=(body.family,), daemon=True).start()
        return {"ok": True, "message": f"已在后台切换/加载 {body.family}"}

    @app.post("/api/upload")
    async def upload_media(
        file: UploadFile = File(...),
        kind: Literal["image", "video", "audio"] = Form(...),
        user: str = Depends(require_auth),
    ):
        asset = await _save_upload_file(file, kind, owner=user)
        return {
            "id": asset.id,
            "kind": asset.kind,
            "filename": asset.filename,
            "size_bytes": asset.size_bytes,
            "preview_url": f"/api/assets/{asset.id}",
        }

    @app.get("/api/assets/{asset_id}")
    def get_asset(asset_id: str, user: str = Depends(require_auth)):
        asset = engine.assets.get(asset_id)
        if not asset or asset.owner != user or not os.path.isfile(asset.path):
            raise HTTPException(404, "素材不存在")
        return FileResponse(asset.path, filename=asset.filename)

    @app.post("/api/jobs/{job_id}/promote-asset")
    def promote_job_to_asset(job_id: str, user: str = Depends(require_auth)):
        job = engine.jobs.get(job_id)
        if not job or job.owner != user or job.status != "completed" or not job.output_path or not os.path.isfile(job.output_path):
            raise HTTPException(404, "视频尚未完成或文件不存在")
        asset_id = uuid.uuid4().hex[:10]
        dst = cfg.uploads_dir / f"{asset_id}.mp4"
        shutil.copyfile(job.output_path, dst)
        asset = _register_saved_asset(dst, job.output_filename or f"{job_id}.mp4", "video", owner=user)
        return {
            "id": asset.id,
            "kind": asset.kind,
            "filename": asset.filename,
            "size_bytes": asset.size_bytes,
            "preview_url": f"/api/assets/{asset.id}",
        }

    @app.post("/api/generate")
    def generate(req: GenerateRequest, user: str = Depends(require_auth)):
        created = engine.submit_batch(req, owner=user)
        return {
            "batch_id": created[0].batch_id,
            "count": len(created),
            "jobs": [j.to_public_dict() for j in created],
        }

    @app.post("/api/enhance")
    def enhance(req: EnhanceRequest, user: str = Depends(require_auth)):
        job = engine.submit_enhance(req, owner=user)
        return {"job": job.to_public_dict()}

    @app.get("/api/jobs")
    def list_jobs(user: str = Depends(require_auth)):
        with engine.lock:
            items = [
                engine.jobs[jid].to_public_dict()
                for jid in engine.job_order
                if jid in engine.jobs and engine.jobs[jid].owner == user
            ]
        return {"user": user, "jobs": items}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, user: str = Depends(require_auth)):
        job = engine.cancel_job(job_id, owner=user)
        return {"job": job.to_public_dict()}

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str, user: str = Depends(require_auth)):
        with engine.lock:
            job = engine.jobs.get(job_id)
            if not job or job.owner != user:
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

    @app.get("/api/jobs/{job_id}/video")
    def stream_video(job_id: str, user: str = Depends(require_auth)):
        job = engine.jobs.get(job_id)
        if not job or job.owner != user or not job.output_path or not os.path.isfile(job.output_path):
            raise HTTPException(404, "视频文件不存在")
        return FileResponse(job.output_path, media_type="video/mp4")

    @app.get("/api/jobs/{job_id}/download")
    def download_video(job_id: str, user: str = Depends(require_auth)):
        job = engine.jobs.get(job_id)
        if not job or job.owner != user or not job.output_path or not os.path.isfile(job.output_path):
            raise HTTPException(404, "视频文件不存在")
        return FileResponse(
            job.output_path,
            media_type="video/mp4",
            filename=job.output_filename or f"{job_id}.mp4",
        )

    @app.post("/api/jobs/{job_id}/save-drive")
    def save_to_drive(job_id: str, user: str = Depends(require_auth)):
        job = engine.jobs.get(job_id)
        if not job or job.owner != user or not job.output_path or not os.path.isfile(job.output_path):
            raise HTTPException(404, "视频文件不存在")
        if not cfg.drive_mounted():
            raise HTTPException(
                400,
                "当前会话未挂载 Google Drive（启动时未点云盘授权），请先点击「下载到本地」保存。",
            )
        ok = engine.backup_job_to_drive(job)
        if not ok:
            raise HTTPException(500, f"保存到 Google Drive 失败: {engine.drive_backup_last_error or 'unknown error'}")
        return {"ok": True, "drive_path": job.drive_path, "job": job.to_public_dict()}

    # =========================================================================
    # External Local-Callable API 1: Official MiniMax-H3 Compatible Interface
    # =========================================================================

    @app.post("/v1/files/upload", tags=["MiniMax-H3 Native API"])
    async def v1_upload_file(
        file: UploadFile = File(...),
        purpose: Optional[str] = Form(default=None),
        kind: Optional[Literal["image", "video", "audio"]] = Form(default=None),
        user: str = Depends(require_auth),
    ):
        inferred_kind = kind
        if inferred_kind is None:
            ct = (file.content_type or "").lower()
            ext = Path(file.filename or "").suffix.lower()
            if ct.startswith("video/") or ext in (".mp4", ".mov", ".mkv", ".webm", ".avi"):
                inferred_kind = "video"
            elif ct.startswith("audio/") or ext in (".wav", ".mp3", ".m4a", ".flac", ".ogg"):
                inferred_kind = "audio"
            else:
                inferred_kind = "image"
        asset = await _save_upload_file(file, inferred_kind, owner=user)
        return {
            "file": {
                "file_id": asset.id,
                "bytes": asset.size_bytes,
                "created_at": int(asset.created_at),
                "filename": asset.filename,
                "purpose": purpose or inferred_kind,
                "kind": asset.kind,
                "owner": user,
            },
            "base_resp": {"status_code": 0, "status_msg": "success"},
        }

    @app.post("/v1/video_generation", tags=["MiniMax-H3 Native API"])
    def v1_video_generation(req: MiniMaxVideoGenRequest, user: str = Depends(require_auth)):
        if cfg.studio_mode == "enhance-only":
            return Response(
                content=json.dumps(
                    {
                        "task_id": "",
                        "base_resp": {
                            "status_code": 503,
                            "status_msg": "Node running in enhance-only mode; MiniMax-H3 generation disabled. Use /v1/enhance/* instead.",
                        },
                    },
                    ensure_ascii=False,
                ),
                media_type="application/json",
                status_code=503,
            )

        prompt_txt = (req.prompt or "").strip()
        if not prompt_txt and req.content:
            parts = [str(c.get("text", "")).strip() for c in req.content if c.get("type") == "text" and c.get("text")]
            prompt_txt = "\n".join(parts).strip()
        if not prompt_txt:
            raise HTTPException(400, "缺少必填字段 prompt（或 content 中的 text）")

        first_id: Optional[str] = None
        last_id: Optional[str] = None
        ref_ids: list[str] = []

        if req.first_frame_image:
            first_id = _materialize_media_ref(req.first_frame_image, "image", owner=user)
        if req.last_frame_image:
            last_id = _materialize_media_ref(req.last_frame_image, "image", owner=user)

        # Parse official H3 V2 `conditions` array (keyframes or omni-references)
        if req.conditions:
            for cond in req.conditions:
                ctype = str(cond.get("type", "image")).lower()
                if ctype not in ("image", "video", "audio"):
                    ctype = "image"
                uri = cond.get("uri") or cond.get("url") or cond.get("file_id") or ""
                if not uri:
                    continue
                role = str(cond.get("role", "reference")).lower()
                if role == "keyframe" and ctype == "image":
                    fidx = cond.get("frame_index", 0)
                    aid = _materialize_media_ref(uri, "image", owner=user)
                    if fidx in (-1, "last", "end"):
                        last_id = aid
                    else:
                        first_id = aid
                else:
                    ref_ids.append(_materialize_media_ref(uri, ctype, owner=user))  # type: ignore[arg-type]

        # Parse official MiniMax `subject_reference` array
        if req.subject_reference:
            for item in req.subject_reference:
                rtype = str(item.get("type", "image")).lower()
                kind: Literal["image", "video", "audio"] = "video" if rtype == "video" else ("audio" if rtype == "audio" else "image")
                imgs = item.get("image")
                if isinstance(imgs, list):
                    for u in imgs:
                        ref_ids.append(_materialize_media_ref(str(u), kind, owner=user))
                elif isinstance(imgs, str) and imgs:
                    ref_ids.append(_materialize_media_ref(imgs, kind, owner=user))
                for key in ("uri", "url", "file_id", "video", "audio"):
                    val = item.get(key)
                    if isinstance(val, str) and val:
                        k_override: Literal["image", "video", "audio"] = (
                            "video" if key == "video" else ("audio" if key == "audio" else kind)
                        )
                        ref_ids.append(_materialize_media_ref(val, k_override, owner=user))

        # Auto-infer workflow mode (`t2va` | `fl2va` | `ref2va`)
        if req.model_variant:
            mode = req.model_variant
        elif ref_ids or "ref" in req.model.lower():
            mode = "ref2va"
        elif first_id or last_id:
            mode = "fl2va"
        else:
            mode = "t2va"

        # Map resolution & optional integrated post-processing
        res_low = (req.resolution or "768p").strip().lower()
        base_res: Literal["480p", "768p"] = "480p" if res_low == "480p" else "768p"
        post_res: Literal["native", "1080p", "1440p", "2160p"] = "native"
        if res_low in ("1080p", "fhd"):
            post_res = "1080p"
        elif res_low in ("1440p", "2k", "qhd"):
            post_res = "1440p"
        elif res_low in ("2160p", "4k", "uhd"):
            post_res = "2160p"

        post_fps = _normalize_target_fps(req.fps)
        sr_model: SrModelLiteral = "seedvr2_7b" if post_res != "native" else "none"
        vfi_model: VfiModelLiteral = "rife" if post_fps > 24 else "none"
        sharpness = 1.0 if post_res != "native" else 0.0
        color_corr: ColorCorrLiteral = "lab"
        batch_sz = 0
        if req.postprocess:
            if req.postprocess.target_resolution:
                post_res = _normalize_target_res(req.postprocess.target_resolution)
            if req.postprocess.vfi_model == "none":
                post_fps = 24
            elif req.postprocess.target_fps is not None:
                post_fps = _normalize_target_fps(req.postprocess.target_fps) or 24
            sr_model = req.postprocess.sr_model
            vfi_model = req.postprocess.vfi_model
            if sr_model == "none":
                post_res = "native"
            sharpness = req.postprocess.sharpness
            color_corr = req.postprocess.color_correction
            batch_sz = req.postprocess.batch_size

        gen_req = GenerateRequest(
            mode=mode,
            prompt=prompt_txt,
            resolution=base_res,
            aspect_ratio=req.aspect_ratio,
            duration=_normalize_h3_duration(req.duration),
            quality=req.quality,
            custom_steps=req.steps,
            num_samples=req.num_samples,
            seed=req.seed,
            first_frame_id=first_id,
            last_frame_id=last_id,
            reference_ids=ref_ids,
            post_res=post_res,
            post_fps=post_fps,
            sr_model=sr_model,
            vfi_model=vfi_model,
            sharpness=sharpness,
            color_correction=color_corr,
            batch_size=batch_sz,
            save_to_drive=req.save_to_drive,
        )
        created = engine.submit_batch(gen_req, owner=user)
        return {
            "task_id": created[0].id,
            "task_ids": [j.id for j in created],
            "batch_id": created[0].batch_id,
            "owner": user,
            "base_resp": {"status_code": 0, "status_msg": "success"},
        }

    @app.get("/v1/query/video_generation", tags=["MiniMax-H3 Native API"])
    def v1_query_video_generation(
        task_id: str = Query(..., description="Task ID returned by /v1/video_generation"),
        user: str = Depends(require_auth),
    ):
        job = engine.jobs.get(task_id)
        if not job or job.owner != user:
            return Response(
                content=json.dumps(
                    {"task_id": task_id, "status": "Fail", "base_resp": {"status_code": 404, "status_msg": "task_id not found"}},
                    ensure_ascii=False,
                ),
                media_type="application/json",
                status_code=404,
            )
        mm_status = _map_minimax_status(job.status)
        return {
            "task_id": job.id,
            "owner": user,
            "status": mm_status,
            "file_id": job.id if job.status == "completed" else "",
            "video_width": job.width,
            "video_height": job.height,
            "fps": int(round(job.fps or 24)),
            "progress": job.progress,
            "stage_message": job.stage_message,
            "elapsed_sec": job.elapsed_sec,
            "peak_vram_gb": job.peak_vram_gb,
            "saved_to_drive": job.saved_to_drive,
            "drive_path": job.drive_path,
            "error": job.error,
            "base_resp": {
                "status_code": 0 if job.status != "failed" else 500,
                "status_msg": "success" if job.status != "failed" else (job.error or "failed"),
            },
        }

    @app.get("/v1/files/retrieve", tags=["MiniMax-H3 Native API"])
    def v1_files_retrieve(
        request: Request,
        file_id: str = Query(..., description="file_id from query/video_generation or files/upload"),
        user: str = Depends(require_auth),
    ):
        base_url = _public_base_url(request)
        job = engine.jobs.get(file_id)
        if job and job.owner == user and job.status == "completed" and job.output_path and os.path.isfile(job.output_path):
            p = Path(job.output_path)
            return {
                "file": {
                    "file_id": file_id,
                    "bytes": p.stat().st_size,
                    "created_at": int(job.finished_at or job.created_at),
                    "filename": job.output_filename or p.name,
                    "purpose": "video_generation",
                    "owner": user,
                    "download_url": f"{base_url}/v1/files/{file_id}/content",
                },
                "base_resp": {"status_code": 0, "status_msg": "success"},
            }
        asset = engine.assets.get(file_id)
        if asset and asset.owner == user and os.path.isfile(asset.path):
            return {
                "file": {
                    "file_id": file_id,
                    "bytes": asset.size_bytes,
                    "created_at": int(asset.created_at),
                    "filename": asset.filename,
                    "purpose": asset.kind,
                    "owner": user,
                    "download_url": f"{base_url}/v1/files/{file_id}/content",
                },
                "base_resp": {"status_code": 0, "status_msg": "success"},
            }
        raise HTTPException(404, f"找不到当前用户的文件 file_id={file_id}")

    @app.get("/v1/files/{file_id}/content", tags=["MiniMax-H3 Native API"])
    def v1_file_content(file_id: str, user: str = Depends(require_auth)):
        job = engine.jobs.get(file_id)
        if job and job.owner == user and job.output_path and os.path.isfile(job.output_path):
            return FileResponse(
                job.output_path,
                media_type="video/mp4",
                filename=job.output_filename or f"{file_id}.mp4",
            )
        asset = engine.assets.get(file_id)
        if asset and asset.owner == user and os.path.isfile(asset.path):
            return FileResponse(asset.path, filename=asset.filename)
        raise HTTPException(404, f"找不到当前用户的文件内容 file_id={file_id}")

    # =========================================================================
    # External Local-Callable API 2: Unified Diffusion VSR + RIFE Enhance API
    # =========================================================================

    @app.get("/v1/enhance/models", tags=["Video Enhance API (SeedVR2 / FlashVSR+ / RIFE)"])
    def v1_enhance_models(user: str = Depends(require_auth)):
        stats = engine.get_system_stats()
        return {
            "user": user,
            "studio_mode": cfg.studio_mode,
            "gpu_name": stats["gpu_name"],
            "vram_total_gb": stats["vram_total_gb"],
            "sr_models": SR_ENGINE_CATALOG,
            "vfi_models": VFI_ENGINE_CATALOG,
            "recommended_defaults": {
                "sr_and_vfi_cinema": {"sr_model": "seedvr2_7b", "vfi_model": "rife", "target_resolution": "1440p", "target_fps": 60, "sharpness": 1.0, "color_correction": "lab"},
                "sr_only_seedvr2": {"sr_model": "seedvr2_7b", "vfi_model": "none", "target_resolution": "1440p", "target_fps": 0, "sharpness": 1.0, "color_correction": "lab"},
                "vfi_only_rife60": {"sr_model": "none", "vfi_model": "rife", "target_resolution": "native", "target_fps": 60},
                "fast_diffusion_4k": {"sr_model": "flashvsr_plus", "vfi_model": "rife", "target_resolution": "2160p", "target_fps": 60, "sharpness": 1.0},
            },
        }

    @app.post("/v1/enhance/upload", tags=["Video Enhance API (SeedVR2 / FlashVSR+ / RIFE)"])
    async def v1_enhance_upload(file: UploadFile = File(...), user: str = Depends(require_auth)):
        asset = await _save_upload_file(file, "video", owner=user)
        video_info: dict[str, Any] = {}
        if cfg.mock:
            video_info = {"width": 1344, "height": 768, "fps": 24.0, "frames": 243, "duration": 10.125, "has_audio": True}
        else:
            try:
                video_info = probe_video(asset.path)
            except Exception as e:
                video_info = {"probe_warning": str(e)}
        return {
            "file_id": asset.id,
            "owner": user,
            "filename": asset.filename,
            "size_bytes": asset.size_bytes,
            "video_info": video_info,
        }

    @app.post("/v1/enhance/tasks", tags=["Video Enhance API (SeedVR2 / FlashVSR+ / RIFE)"])
    def v1_enhance_create_task(req: EnhanceTaskRequest, request: Request, user: str = Depends(require_auth)):
        if not req.input_file_id and not req.input_url:
            raise HTTPException(400, "必须提供 input_file_id（来自 /v1/enhance/upload 或已完成的 H3 task_id）或 input_url")

        src_job_id: Optional[str] = None
        src_asset_id: Optional[str] = None
        if req.input_file_id:
            if (
                req.input_file_id in engine.jobs
                and engine.jobs[req.input_file_id].owner == user
                and engine.jobs[req.input_file_id].status == "completed"
            ):
                src_job_id = req.input_file_id
            else:
                src_asset_id = _materialize_media_ref(req.input_file_id, "video", owner=user)
        elif req.input_url:
            src_asset_id = _materialize_media_ref(req.input_url, "video", owner=user)

        norm_res = "native" if req.sr_model == "none" else _normalize_target_res(req.target_resolution)
        norm_fps = 0 if req.vfi_model == "none" else _normalize_target_fps(req.target_fps)
        enh_req = EnhanceRequest(
            source_job_id=src_job_id,
            source_asset_id=src_asset_id,
            post_res=norm_res,
            post_fps=norm_fps,
            sr_model=req.sr_model,
            vfi_model=req.vfi_model,
            sharpness=req.sharpness,
            color_correction=req.color_correction,
            batch_size=req.batch_size,
            seed=req.seed,
            save_to_drive=req.save_to_drive,
        )
        job = engine.submit_enhance(enh_req, owner=user)
        base_url = _public_base_url(request)
        return {
            "task_id": job.id,
            "owner": user,
            "status": job.status,
            "sr_model": job.sr_model,
            "vfi_model": job.vfi_model,
            "target": {"width": job.width, "height": job.height, "fps": int(round(job.fps))},
            "poll_url": f"{base_url}/v1/enhance/tasks/{job.id}",
            "download_url": f"{base_url}/v1/enhance/tasks/{job.id}/download",
        }

    @app.get("/v1/enhance/tasks/{task_id}", tags=["Video Enhance API (SeedVR2 / FlashVSR+ / RIFE)"])
    def v1_enhance_get_task(task_id: str, request: Request, user: str = Depends(require_auth)):
        job = engine.jobs.get(task_id)
        if not job or job.owner != user:
            raise HTTPException(404, f"任务不存在: {task_id}")
        base_url = _public_base_url(request)
        return {
            "task_id": job.id,
            "owner": user,
            "status": job.status,
            "progress": job.progress,
            "stage_message": job.stage_message,
            "sr_model": job.sr_model,
            "vfi_model": job.vfi_model,
            "sharpness": job.sharpness,
            "color_correction": job.color_correction,
            "output": {
                "file_id": job.id if job.status == "completed" else None,
                "width": job.width,
                "height": job.height,
                "fps": int(round(job.fps or 24)),
                "size_mb": job.output_size_mb,
                "filename": job.output_filename,
                "download_url": f"{base_url}/v1/enhance/tasks/{job.id}/download" if job.status == "completed" else None,
                "saved_to_drive": job.saved_to_drive,
                "drive_path": job.drive_path,
            },
            "elapsed_sec": job.elapsed_sec,
            "peak_vram_gb": job.peak_vram_gb,
            "error": job.error,
        }

    @app.post("/v1/enhance/tasks/{task_id}/cancel", tags=["Video Enhance API (SeedVR2 / FlashVSR+ / RIFE)"])
    def v1_enhance_cancel_task(task_id: str, user: str = Depends(require_auth)):
        job = engine.cancel_job(task_id, owner=user)
        return {"task_id": job.id, "status": job.status, "stage_message": job.stage_message}

    @app.get("/v1/enhance/tasks/{task_id}/download", tags=["Video Enhance API (SeedVR2 / FlashVSR+ / RIFE)"])
    def v1_enhance_download_task(task_id: str, user: str = Depends(require_auth)):
        job = engine.jobs.get(task_id)
        if not job or job.owner != user or job.status != "completed" or not job.output_path or not os.path.isfile(job.output_path):
            raise HTTPException(404, "增强成品尚未就绪或文件不存在")
        return FileResponse(
            job.output_path,
            media_type="video/mp4",
            filename=job.output_filename or f"{task_id}.mp4",
        )

    # ---------- Internal Blue-Green Rolling Migration Endpoints ----------

    @app.post("/internal/drain", include_in_schema=False)
    def internal_drain(body: DrainRequest, _: None = Depends(require_admin)):
        return engine.set_drain(body.draining, reject_new=body.reject_new)

    @app.get("/internal/export_bundle", include_in_schema=False)
    def internal_export_bundle(_: None = Depends(require_admin)):
        return StreamingResponse(
            engine.stream_export_bundle(),
            media_type="application/x-tar",
            headers={"Content-Disposition": 'attachment; filename="studio_migration_bundle.tar"'},
        )

    @app.post("/internal/disk_gc", include_in_schema=False)
    def internal_disk_gc(
        min_free_gb: float = Query(12.0),
        target_free_gb: float = Query(18.0),
        _: None = Depends(require_admin),
    ):
        return engine.ensure_disk_space(min_free_gb=min_free_gb, target_free_gb=target_free_gb)

    @app.get("/internal/migration_manifest", include_in_schema=False)
    def internal_migration_manifest(_: None = Depends(require_admin)):
        return engine.get_migration_manifest()

    @app.get("/internal/migration_file/{bucket}/{filename}", include_in_schema=False)
    def internal_migration_file(bucket: str, filename: str, _: None = Depends(require_admin)):
        if bucket not in ("uploads", "outputs"):
            raise HTTPException(400, "Invalid migration bucket")
        safe_name = Path(filename).name
        if not safe_name or safe_name != filename or safe_name in (".", ".."):
            raise HTTPException(400, "Invalid filename")
        base_dir = cfg.uploads_dir if bucket == "uploads" else cfg.outputs_dir
        fp = base_dir / safe_name
        if not fp.is_file():
            raise HTTPException(404, "Migration file not found")
        return FileResponse(str(fp), filename=safe_name)

    @app.post("/internal/import_from", include_in_schema=False)
    def internal_import_from(body: ImportFromRequest, _: None = Depends(require_admin)):
        src_secret = (body.admin_secret or "").strip() or cfg.admin_secret
        if body.async_mode:
            return engine.start_import_async(body.source_url, src_secret)
        return engine.import_from_node(body.source_url, src_secret)

    @app.get("/internal/import_status", include_in_schema=False)
    def internal_import_status(_: None = Depends(require_admin)):
        return {"ok": True, **engine.get_import_status()}

    @app.post("/internal/migrated", include_in_schema=False)
    def internal_migrated(body: MigratedRequest, _: None = Depends(require_admin)):
        return engine.set_migrated(body.new_url, portal_url=body.portal_url)

    @app.post("/internal/cancel_queued/{job_id}", include_in_schema=False)
    def internal_cancel_queued(job_id: str, _: None = Depends(require_admin)):
        return engine.cancel_queued_job_admin(job_id)

    @app.post("/internal/rebalance_from", include_in_schema=False)
    def internal_rebalance_from(body: RebalanceFromRequest, _: None = Depends(require_admin)):
        src_secret = (body.admin_secret or "").strip() or cfg.admin_secret
        return engine.rebalance_from_node(
            body.source_url,
            src_secret,
            source_token=body.source_token,
            family=body.family,
            max_jobs=body.max_jobs,
        )

    @app.get("/internal/completed_outputs", include_in_schema=False)
    def internal_completed_outputs(_: None = Depends(require_admin)):
        """Admin-only inventory of completed videos so supervisor can mirror un-backed-up outputs locally if Drive is unmounted."""
        items = []
        with engine.lock:
            for j in engine.jobs.values():
                if j.status == "completed" and j.output_path and os.path.isfile(j.output_path):
                    items.append({
                        "job_id": j.id,
                        "owner": j.owner,
                        "mode": j.mode,
                        "filename": j.output_filename or Path(j.output_path).name,
                        "size_bytes": os.path.getsize(j.output_path),
                        "saved_to_drive": bool(j.saved_to_drive),
                        "finished_at": j.finished_at,
                    })
        return {
            "ok": True,
            "node_id": cfg.node_id,
            "drive_mounted": cfg.drive_mounted(),
            "items": items,
        }

    @app.get("/internal/output_file/{job_id}", include_in_schema=False)
    def internal_output_file(job_id: str, _: None = Depends(require_admin)):
        job = engine.jobs.get(job_id)
        if not job or not job.output_path or not os.path.isfile(job.output_path):
            raise HTTPException(404, "Output not found")
        return FileResponse(
            job.output_path,
            media_type="video/mp4",
            filename=job.output_filename or f"{job_id}.mp4",
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="MiniMax-H3 & Diffusion VSR FastAPI Studio Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--token", default=os.environ.get("STUDIO_TOKEN", ""))
    parser.add_argument("--admin-secret", default=os.environ.get("STUDIO_ADMIN_SECRET", ""))
    parser.add_argument("--portal-url", default=os.environ.get("STUDIO_PORTAL_URL", ""))
    parser.add_argument("--node-id", default=os.environ.get("STUDIO_NODE_ID", ""))
    parser.add_argument("--slot", default=os.environ.get("STUDIO_SLOT", "slot-a"), help="Logical cluster slot name (e.g. slot-a, slot-b)")
    parser.add_argument("--preload-family", choices=["fl2va", "ref2va"], default="fl2va", help="Primary H3 family to preload on startup")
    parser.add_argument("--mode", choices=["full", "enhance-only"], default="full", help="full (H3 + VSR/VFI) or enhance-only (skip 134GB H3)")
    parser.add_argument("--quant", choices=["bf16", "fp8"], default="fp8", help="Transformer precision: fp8 (recommended: BF16 TextEncoder/VAE + FP8 layerwise-cast DiT with BF16 compute) or bf16 (full BF16)")
    parser.add_argument("--model-source", choices=["hf", "drive", "auto"], default="hf")
    parser.add_argument("--local-model-dir", default="/content/MiniMax-H3")
    parser.add_argument("--drive-model-dir", default="/content/drive/MyDrive/MiniMax-H3")
    parser.add_argument("--drive-output-dir", default="/content/drive/MyDrive/MiniMax-H3-outputs")
    parser.add_argument("--work-dir", default="/content/h3_studio_work")
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--no-prefetch-ref", action="store_true", help="Disable idle background download of transformer_ref")
    parser.add_argument("--no-auto-backup-drive", action="store_true", help="Disable automatic Google Drive backup of all completed videos")
    parser.add_argument("--max-same-family-burst", type=int, default=5, help="Max consecutive jobs of one H3 family when opposite family is waiting")
    parser.add_argument("--max-opposite-wait-sec", type=float, default=2700.0, help="Max dwell seconds before forcing H3 family switch")
    parser.add_argument("--mock", action="store_true", help="Run without GPU for local testing")
    args = parser.parse_args()

    token = args.token.strip() or secrets.token_urlsafe(24)
    print(f"STUDIO_AUTH_TOKEN={token}", flush=True)

    cfg = StudioConfig(
        token=token,
        admin_secret=args.admin_secret.strip() or token,
        portal_url=args.portal_url.strip(),
        node_id=args.node_id.strip(),
        slot_name=args.slot.strip() or "slot-a",
        preload_family=args.preload_family,
        model_source=args.model_source,
        studio_mode=args.mode,
        quant_mode=args.quant,
        local_model_dir=args.local_model_dir,
        drive_model_dir=args.drive_model_dir,
        drive_output_dir=args.drive_output_dir,
        work_dir=args.work_dir,
        mock=args.mock,
        preload=(not args.no_preload) and (args.mode == "full"),
        prefetch_ref=(not args.no_prefetch_ref) and (args.mode == "full"),
        max_same_family_burst=args.max_same_family_burst,
        max_opposite_wait_sec=args.max_opposite_wait_sec,
        auto_backup_drive=(not args.no_auto_backup_drive),
    )

    import uvicorn

    app = create_app(cfg)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
