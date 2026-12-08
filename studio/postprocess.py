"""MiniMax-H3 & Starlight-Class Open-Source Video Post-Processing Pipeline:
- Generative Diffusion Video Super-Resolution ("Starlight 2.6" Open-Source Class):
  * SeedVR2-7B / SeedVR2-3B (ByteDance DiT + 3D Causal VAE one-step diffusion restoration)
  * FlashVSR+ / FlashVSR+ Turbo (OpenImagingLab streaming sparse-attention one-step VSR)
- Fast Neural Super-Resolution:
  * Real-ESRGAN via Spandrel (x4plus, x2plus, x4plus_anime_6B) with FP16 tiling + Lanczos
- AI Frame Interpolation:
  * Practical-RIFE v4.25 (arbitrary timestep 24 -> 30 / 50 / 60 FPS, scene-cut aware)
  * FFmpeg minterpolate fallback
- Isolated diffusion subprocesses guarantee 100% GPU VRAM reclamation between H3 and VSR passes,
  preserving original stereo audio losslessly with optional Starlight-style sharpness control.
"""

from __future__ import annotations

import gc
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import numpy as np
except ImportError:  # pragma: no cover - allows server.py --mock without numpy
    np = None  # type: ignore

try:
    import torch
    import torch.nn.functional as F

    _inference_mode = torch.inference_mode()
except ImportError:  # pragma: no cover - allows server.py --mock without torch
    torch = None  # type: ignore
    F = None  # type: ignore

    def _inference_mode(fn):
        return fn

POST_MODELS_DIR = Path(os.environ.get("H3_POST_MODELS_DIR", "/content/h3_post_models"))
ESRGAN_DIR = POST_MODELS_DIR / "esrgan"
RIFE_DIR = POST_MODELS_DIR / "rife"
REPOS_DIR = POST_MODELS_DIR / "repos"
SEEDVR2_REPO_DIR = REPOS_DIR / "ComfyUI-SeedVR2_VideoUpscaler"
FLASHVSR_REPO_DIR = REPOS_DIR / "FlashVSR_Plus"

ESRGAN_FILES = {
    "realesrgan_x4": (
        "RealESRGAN_x4plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    ),
    "realesrgan_x2": (
        "RealESRGAN_x2plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    ),
    "realesrgan_anime": (
        "RealESRGAN_x4plus_anime_6B.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    ),
}

DIFFUSION_SR_MODELS = {"seedvr2_7b", "seedvr2_3b", "flashvsr_plus", "flashvsr_turbo"}
ALL_SR_MODELS = set(ESRGAN_FILES.keys()) | DIFFUSION_SR_MODELS | {"lanczos", "none"}

SR_ENGINE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "seedvr2_7b",
        "name": "SeedVR2-7B（星光级扩散重构·最强画质）",
        "family": "diffusion_vsr",
        "min_vram_gb": 16,
        "recommended_vram_gb": 24,
        "supports_color_correction": True,
        "supports_sharpness": True,
        "description": "字节跳动 7B DiT + 3D 因果 VAE 一步扩散视频修复，皮肤/毛发/文字细节重构与时序稳定性最接近星光 2.6。",
    },
    {
        "id": "seedvr2_3b",
        "name": "SeedVR2-3B（轻量星光级扩散超分）",
        "family": "diffusion_vsr",
        "min_vram_gb": 10,
        "recommended_vram_gb": 16,
        "supports_color_correction": True,
        "supports_sharpness": True,
        "description": "字节跳动 3B 一步扩散视频超分，兼顾电影级纹理重构与更快推理速度（L4 / T4 友好）。",
    },
    {
        "id": "flashvsr_plus",
        "name": "FlashVSR+（极速流式扩散超分·Base）",
        "family": "diffusion_vsr",
        "min_vram_gb": 16,
        "recommended_vram_gb": 24,
        "supports_color_correction": False,
        "supports_sharpness": True,
        "description": "OpenImagingLab 一步流式稀疏注意力扩散超分，单卡 24GB 可无分块直出 2K/4K，大批量片段首选。",
    },
    {
        "id": "flashvsr_turbo",
        "name": "FlashVSR+ Turbo（超快流式扩散超分）",
        "family": "diffusion_vsr",
        "min_vram_gb": 14,
        "recommended_vram_gb": 24,
        "supports_color_correction": False,
        "supports_sharpness": True,
        "description": "FlashVSR+ Turbo 加速档位，极致速度下保留扩散纹理与清晰边缘。",
    },
    {
        "id": "realesrgan_x2",
        "name": "Real-ESRGAN x2plus（写实柔和极速 2×）",
        "family": "gan_sr",
        "min_vram_gb": 6,
        "recommended_vram_gb": 12,
        "supports_color_correction": False,
        "supports_sharpness": True,
        "description": "经典保真写实超分，几乎零脑补漂移，速度快。",
    },
    {
        "id": "realesrgan_x4",
        "name": "Real-ESRGAN x4plus（写实影视 4×）",
        "family": "gan_sr",
        "min_vram_gb": 6,
        "recommended_vram_gb": 12,
        "supports_color_correction": False,
        "supports_sharpness": True,
        "description": "4× 写实锐利放大，适合 480p→2K/4K 快速放大。",
    },
    {
        "id": "realesrgan_anime",
        "name": "Real-ESRGAN anime6B（动漫/二次元首选）",
        "family": "gan_sr",
        "min_vram_gb": 4,
        "recommended_vram_gb": 8,
        "supports_color_correction": False,
        "supports_sharpness": True,
        "description": "专为动漫线条与赛璐璐平涂优化的极速超分。",
    },
    {
        "id": "lanczos",
        "name": "Lanczos 快速锐化（无 AI 超分）",
        "family": "classic",
        "min_vram_gb": 0,
        "recommended_vram_gb": 0,
        "supports_color_correction": False,
        "supports_sharpness": True,
        "description": "纯 FFmpeg Lanczos 缩放与轻锐化，耗时最短。",
    },
    {
        "id": "none",
        "name": "关闭超分（仅做插帧时选用）",
        "family": "none",
        "min_vram_gb": 0,
        "recommended_vram_gb": 0,
        "supports_color_correction": False,
        "supports_sharpness": True,
        "description": "保持源分辨率不做超分，适合纯 RIFE 插帧组合。",
    },
]

VFI_ENGINE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "rife",
        "name": "Practical-RIFE v4.25（AI 深度光流任意帧率插帧）",
        "min_vram_gb": 2,
        "description": "支持 24→30/50/60 FPS 任意时间步插帧，内置转场检测防重影。",
    },
    {
        "id": "ffmpeg_mci",
        "name": "FFmpeg MCI 传统光流插帧",
        "min_vram_gb": 0,
        "description": "CPU 传统运动补偿插帧兜底方案。",
    },
    {
        "id": "none",
        "name": "关闭插帧（保持源视频帧率）",
        "min_vram_gb": 0,
        "description": "仅做超分修复，完整保留原始帧率。",
    },
]

TARGET_SHORT_EDGES = {
    "native": 0,
    "1080p": 1080,
    "1440p": 1440,
    "2160p": 2160,
}

_CLI_HELP_CACHE: dict[str, str] = {}


class PostProcessCancelled(Exception):
    pass


def compute_target_size(in_w: int, in_h: int, target_res: str) -> tuple[int, int]:
    """Compute even-aligned (out_w, out_h) keeping aspect ratio with short edge == target_res."""
    short_target = TARGET_SHORT_EDGES.get(target_res, 0)
    if short_target <= 0:
        return (in_w - (in_w % 2), in_h - (in_h % 2))
    cur_short = min(in_w, in_h)
    scale = short_target / max(cur_short, 1)
    out_w = int(round(in_w * scale / 2.0) * 2)
    out_h = int(round(in_h * scale / 2.0) * 2)
    return max(2, out_w), max(2, out_h)


def probe_video(path: str) -> dict:
    """Inspect width, height, fps, frame_count, duration, and audio presence via PyAV."""
    import av

    with av.open(path) as container:
        vstream = container.streams.video[0]
        fps = float(vstream.average_rate) if vstream.average_rate else 24.0
        w = int(vstream.codec_context.width)
        h = int(vstream.codec_context.height)
        has_audio = len(container.streams.audio) > 0
        duration = float(container.duration / av.time_base) if container.duration else 0.0
        frames = int(vstream.frames or round(duration * fps))
    return {
        "width": w,
        "height": h,
        "fps": fps,
        "frames": frames,
        "duration": duration,
        "has_audio": has_audio,
    }


def _install_warplayer_shim():
    """Inject lightweight `model.warplayer.warp` needed by Practical-RIFE IFNet_HDv3.py."""
    if "model.warplayer" in sys.modules:
        return

    backwarp_grid: dict[tuple, torch.Tensor] = {}

    def warp(tenInput: torch.Tensor, tenFlow: torch.Tensor) -> torch.Tensor:
        k = (str(tenFlow.device), tuple(tenFlow.size()))
        if k not in backwarp_grid:
            tenH = (
                torch.linspace(-1.0, 1.0, tenFlow.shape[3], device=tenFlow.device)
                .view(1, 1, 1, tenFlow.shape[3])
                .expand(tenFlow.shape[0], -1, tenFlow.shape[2], -1)
            )
            tenV = (
                torch.linspace(-1.0, 1.0, tenFlow.shape[2], device=tenFlow.device)
                .view(1, 1, tenFlow.shape[2], 1)
                .expand(tenFlow.shape[0], -1, -1, tenFlow.shape[3])
            )
            backwarp_grid[k] = torch.cat([tenH, tenV], 1).to(tenFlow.device)

        tenFlow_norm = torch.cat(
            [
                tenFlow[:, 0:1, :, :] / ((tenInput.shape[3] - 1.0) / 2.0),
                tenFlow[:, 1:2, :, :] / ((tenInput.shape[2] - 1.0) / 2.0),
            ],
            1,
        )
        g = (backwarp_grid[k] + tenFlow_norm).permute(0, 2, 3, 1)
        return F.grid_sample(
            input=tenInput,
            grid=g.to(tenInput.dtype),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    pkg = types.ModuleType("model")
    mod = types.ModuleType("model.warplayer")
    mod.warp = warp
    pkg.warplayer = mod
    sys.modules["model"] = pkg
    sys.modules["model.warplayer"] = mod


def ensure_rife_weights() -> Path:
    train_log = RIFE_DIR / "train_log"
    if (train_log / "flownet.pkl").exists() and (train_log / "IFNet_HDv3.py").exists():
        return train_log
    RIFE_DIR.mkdir(parents=True, exist_ok=True)
    import zipfile
    from huggingface_hub import hf_hub_download

    zip_path = hf_hub_download(
        repo_id="Bash2X/RIFE-Models",
        filename="RIFE_v4.25.zip",
        local_dir=str(RIFE_DIR),
    )
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RIFE_DIR)
    return train_log


def load_rife_v425(device: str = "cuda", half: bool = True):
    """Load Practical-RIFE v4.25 IFNet cleanly in pure PyTorch."""
    import importlib.util

    train_log = ensure_rife_weights()
    _install_warplayer_shim()

    spec = importlib.util.spec_from_file_location("rife_ifnet_hdv3", str(train_log / "IFNet_HDv3.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    net = mod.IFNet()
    raw = torch.load(str(train_log / "flownet.pkl"), map_location="cpu")
    cleaned = {k.replace("module.", ""): v for k, v in raw.items()}
    net.load_state_dict(cleaned, strict=False)
    net.eval().to(device)
    if half and device.startswith("cuda"):
        net.half()
    return net


@_inference_mode
def rife_infer_pair(net, f0_rgb: Any, f1_rgb: Any, t: float, device="cuda", half=True) -> Any:
    """Interpolate intermediate frame at arbitrary timestep t in (0, 1) using RIFE v4.25."""
    h, w, _ = f0_rgb.shape
    dtype = torch.float16 if (half and device.startswith("cuda")) else torch.float32

    i0 = torch.from_numpy(f0_rgb).to(device=device, dtype=dtype).permute(2, 0, 1).unsqueeze(0) / 255.0
    i1 = torch.from_numpy(f1_rgb).to(device=device, dtype=dtype).permute(2, 0, 1).unsqueeze(0) / 255.0

    # Pad to multiple of 128 for RIFE v4.25 pyramid scales [16, 8, 4, 2, 1]
    pad_h = ((h - 1) // 128 + 1) * 128 - h
    pad_w = ((w - 1) // 128 + 1) * 128 - w
    if pad_h > 0 or pad_w > 0:
        i0 = F.pad(i0, (0, pad_w, 0, pad_h), mode="replicate")
        i1 = F.pad(i1, (0, pad_w, 0, pad_h), mode="replicate")

    imgs = torch.cat((i0, i1), 1)
    scale = 1.0 if min(h, w) <= 1080 else 0.5
    scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]
    _, _, merged = net(imgs, t, scale_list)
    out = merged[-1][:, :, :h, :w].clamp(0.0, 1.0)
    return (out[0].permute(1, 2, 0).float().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def ensure_esrgan_weights(sr_model: str) -> Path:
    if sr_model not in ESRGAN_FILES:
        raise ValueError(f"Unknown Real-ESRGAN model: {sr_model}")
    fname, url = ESRGAN_FILES[sr_model]
    ESRGAN_DIR.mkdir(parents=True, exist_ok=True)
    dst = ESRGAN_DIR / fname
    if not dst.exists() or dst.stat().st_size < 1_000_000:
        subprocess.check_call(["curl", "-sL", url, "-o", str(dst)])
    return dst


def load_esrgan_model(sr_model: str, device: str = "cuda", half: bool = True):
    from spandrel import ModelLoader

    weight_path = ensure_esrgan_weights(sr_model)
    desc = ModelLoader().load_from_file(str(weight_path))
    desc.eval().to(device)
    if half and device.startswith("cuda"):
        desc.half()
    return desc


@_inference_mode
def upscale_frame_tiled(
    model_desc,
    frame_rgb: Any,
    target_w: int,
    target_h: int,
    device: str = "cuda",
    half: bool = True,
    tile: int = 640,
    tile_pad: int = 32,
) -> Any:
    """Run Real-ESRGAN with overlap tiling in FP16, then GPU Lanczos/bicubic AA resize to exact target."""
    h, w, _ = frame_rgb.shape
    scale = int(getattr(model_desc, "scale", 4))
    dtype = torch.float16 if (half and device.startswith("cuda")) else torch.float32

    img = torch.from_numpy(frame_rgb).to(device=device, dtype=dtype).permute(2, 0, 1).unsqueeze(0) / 255.0

    # Fast path: no tiling needed if image fits in one tile
    if h <= tile and w <= tile:
        out = model_desc(img).clamp(0.0, 1.0)
    else:
        out_h, out_w = h * scale, w * scale
        out = torch.zeros((1, 3, out_h, out_w), device=device, dtype=dtype)
        tiles_x = math.ceil(w / tile)
        tiles_y = math.ceil(h / tile)

        for y in range(tiles_y):
            for x in range(tiles_x):
                ofs_x = x * tile
                ofs_y = y * tile
                in_start_x = ofs_x
                in_end_x = min(ofs_x + tile, w)
                in_start_y = ofs_y
                in_end_y = min(ofs_y + tile, h)

                pad_start_x = max(in_start_x - tile_pad, 0)
                pad_end_x = min(in_end_x + tile_pad, w)
                pad_start_y = max(in_start_y - tile_pad, 0)
                pad_end_y = min(in_end_y + tile_pad, h)

                patch = img[:, :, pad_start_y:pad_end_y, pad_start_x:pad_end_x]
                patch_out = model_desc(patch).clamp(0.0, 1.0)

                crop_start_x = (in_start_x - pad_start_x) * scale
                crop_end_x = (in_end_x - pad_start_x) * scale
                crop_start_y = (in_start_y - pad_start_y) * scale
                crop_end_y = (in_end_y - pad_start_y) * scale

                out[
                    :,
                    :,
                    in_start_y * scale : in_end_y * scale,
                    in_start_x * scale : in_end_x * scale,
                ] = patch_out[:, :, crop_start_y:crop_end_y, crop_start_x:crop_end_x]

    # Supersampled anti-aliased resize to exact target resolution on GPU
    if out.shape[2] != target_h or out.shape[3] != target_w:
        out = F.interpolate(
            out.float(),
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0.0, 1.0)

    return (out[0].permute(1, 2, 0).float().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def _read_all_frames_rgb(video_path: str) -> tuple[list[np.ndarray], float]:
    import av

    frames: list[np.ndarray] = []
    with av.open(video_path) as container:
        vstream = container.streams.video[0]
        fps = float(vstream.average_rate) if vstream.average_rate else 24.0
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    return frames, fps


def _has_nvenc() -> bool:
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return "h264_nvenc" in res.stdout
    except Exception:
        return False


def _get_gpu_vram_gb() -> float:
    if torch is not None:
        try:
            if torch.cuda.is_available():
                return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        except Exception:
            pass
    return 0.0


def _snap_4n_plus_1(val: int, minimum: int = 5, maximum: int = 41) -> int:
    v = max(minimum, min(maximum, int(val)))
    n = max(1, round((v - 1) / 4))
    return 4 * n + 1


def _sharpness_vf(sharpness: float) -> Optional[str]:
    """Map Starlight-style sharpness dial [0.0 .. 5.0] to a clean halo-free FFmpeg unsharp filter."""
    s = max(0.0, min(5.0, float(sharpness or 0.0)))
    if s < 0.05:
        return None
    amount = round(0.18 * s, 2)  # 1.0 -> 0.18 (subtle), 2.5 -> 0.45 (cinema crisp), 5.0 -> 0.90 (max sharp)
    return f"unsharp=5:5:{amount:.2f}:5:5:0.0"


def _inspect_cli_help(cache_key: str, cmd: list[str], cwd: Optional[Path] = None) -> str:
    if cache_key in _CLI_HELP_CACHE:
        return _CLI_HELP_CACHE[cache_key]
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=45,
        )
        txt = (res.stdout or "") + "\n" + (res.stderr or "")
        _CLI_HELP_CACHE[cache_key] = txt
        return txt
    except Exception:
        return ""


def _run_cancellable_subprocess(
    cmd: list[str],
    cwd: Optional[Path] = None,
    env: Optional[dict[str, str]] = None,
    cancel_ev: Optional[threading.Event] = None,
    on_line: Optional[Callable[[str], None]] = None,
    label: str = "diffusion_sr",
) -> str:
    """Run an isolated GPU worker subprocess with live output streaming and clean cancellation."""
    merged_env = os.environ.copy()
    merged_env.setdefault("PYTHONUNBUFFERED", "1")
    merged_env.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    merged_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if env:
        merged_env.update(env)

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    tail_lines: list[str] = []

    def _reader():
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.strip()
            if not line:
                continue
            tail_lines.append(line)
            if len(tail_lines) > 80:
                tail_lines.pop(0)
            if on_line:
                try:
                    on_line(line)
                except Exception:
                    pass

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    while proc.poll() is None:
        if cancel_ev and cancel_ev.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise PostProcessCancelled(f"用户取消了 {label} 推理任务")
        time.sleep(0.25)

    t.join(timeout=5)
    if proc.returncode != 0:
        tail = "\n".join(tail_lines[-18:])
        raise RuntimeError(f"{label} 子进程退出码 {proc.returncode}:\n{tail}")
    return "\n".join(tail_lines)


def ensure_seedvr2_repo(progress_cb: Optional[Callable[[float, str], None]] = None) -> Path:
    """Clone numz/ComfyUI-SeedVR2_VideoUpscaler (with standalone inference_cli.py) and install light deps."""
    cli_py = SEEDVR2_REPO_DIR / "inference_cli.py"
    if cli_py.exists():
        return SEEDVR2_REPO_DIR

    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(4.0, "首次使用 SeedVR2：正在拉取开源推理仓库与依赖...")

    if SEEDVR2_REPO_DIR.exists():
        shutil.rmtree(SEEDVR2_REPO_DIR, ignore_errors=True)
    subprocess.check_call(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git",
            str(SEEDVR2_REPO_DIR),
        ]
    )
    req_file = SEEDVR2_REPO_DIR / "requirements.txt"
    deps = ["omegaconf", "rotary-embedding-torch", "opencv-python-headless", "einops", "safetensors", "psutil"]
    if req_file.exists():
        # Filter out torch/torchvision/torchaudio so we NEVER clobber Colab's Blackwell/CUDA preinstalled torch
        for line in req_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            low = re.split(r"[<>=!~;\s]", s, maxsplit=1)[0].lower()
            if low in ("torch", "torchvision", "torchaudio", "xformers", "triton"):
                continue
            if s not in deps:
                deps.append(s)
    r = subprocess.run(["uv", "pip", "install", "--system", "-q"] + deps)
    if r.returncode != 0:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + deps)
    return SEEDVR2_REPO_DIR


def ensure_flashvsr_repo(progress_cb: Optional[Callable[[float, str], None]] = None) -> Path:
    """Clone OpenImagingLab/FlashVSR_Plus and prepare pretrained weights via hf_xet."""
    marker = FLASHVSR_REPO_DIR / ".ready_v1"
    if marker.exists() and FLASHVSR_REPO_DIR.exists():
        return FLASHVSR_REPO_DIR

    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(4.0, "首次使用 FlashVSR+：正在拉取开源流式扩散超分仓库与权重...")

    if not FLASHVSR_REPO_DIR.exists():
        subprocess.check_call(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/OpenImagingLab/FlashVSR_Plus.git",
                str(FLASHVSR_REPO_DIR),
            ]
        )

    deps = ["omegaconf", "einops", "opencv-python-headless", "safetensors", "imageio[ffmpeg]", "tqdm", "scipy"]
    req_file = FLASHVSR_REPO_DIR / "requirements.txt"
    if req_file.exists():
        for line in req_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            low = re.split(r"[<>=!~;\s]", s, maxsplit=1)[0].lower()
            if low in ("torch", "torchvision", "torchaudio", "xformers", "triton", "flash-attn", "flash_attn"):
                continue
            if s not in deps:
                deps.append(s)
    r = subprocess.run(["uv", "pip", "install", "--system", "-q"] + deps)
    if r.returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + deps, check=False)

    # Install pure-Triton block-sparse attention operator bundled in repo (required for >=1080p without SDPA mask OOM)
    triton_op = FLASHVSR_REPO_DIR / "operators" / "flashvsr_attn"
    if triton_op.exists():
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-e", str(triton_op), "--no-build-isolation", "--no-deps"],
            check=False,
        )

    # Pre-fetch weights cleanly via hf_xet if weights dir is empty
    weights_dir = POST_MODELS_DIR / "flashvsr_plus_weights"
    if not weights_dir.exists() or not any(weights_dir.iterdir()):
        if progress_cb:
            progress_cb(8.0, "正在通过 hf_xet 8 线程拉取 FlashVSR+ 开源权重...")
        from huggingface_hub import snapshot_download

        weights_dir.mkdir(parents=True, exist_ok=True)
        for repo_cand in ("ruchangyao/FlashVSR_plus", "JunhaoZhuang/FlashVSR-v1.1"):
            try:
                snapshot_download(repo_id=repo_cand, local_dir=str(weights_dir), max_workers=8)
                break
            except Exception as e:
                print(f"[flashvsr] candidate {repo_cand} skipped: {e}", flush=True)

    marker.write_text("ok", encoding="utf-8")
    return FLASHVSR_REPO_DIR


def _run_seedvr2_upscale(
    input_path: str,
    sr_out_path: str,
    sr_model: str,
    short_edge: int,
    color_correction: str = "lab",
    batch_size: int = 0,
    seed: int = 42,
    cancel_ev: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    pct_range: tuple[float, float] = (5.0, 88.0),
):
    """Run ByteDance SeedVR2 (7B/3B) in an isolated GPU subprocess so 100% VRAM is freed after SR."""
    repo_dir = ensure_seedvr2_repo(progress_cb=progress_cb)
    cli_py = repo_dir / "inference_cli.py"
    help_txt = _inspect_cli_help("seedvr2_cli", [sys.executable, str(cli_py), "--help"], cwd=repo_dir)

    vram_gb = _get_gpu_vram_gb()
    is_7b = sr_model == "seedvr2_7b"

    # Choose precision & VRAM safety flags automatically based on actual GPU memory
    if is_7b:
        if vram_gb >= 36:
            ckpt = "seedvr2_ema_7b_fp16.safetensors"
            auto_bs = 17
            use_tiled_vae = short_edge >= 2160
            swap_blocks = 0
        else:
            ckpt = "seedvr2_ema_7b_fp8_e4m3fn.safetensors"
            auto_bs = 9 if vram_gb >= 20 else 5
            use_tiled_vae = True
            swap_blocks = 16 if vram_gb < 22 else 8
    else:
        if vram_gb >= 24:
            ckpt = "seedvr2_ema_3b_fp16.safetensors"
            auto_bs = 21 if vram_gb >= 40 else 13
            use_tiled_vae = short_edge >= 2160
            swap_blocks = 0
        else:
            ckpt = "seedvr2_ema_3b_fp8_e4m3fn.safetensors"
            auto_bs = 9 if vram_gb >= 14 else 5
            use_tiled_vae = True
            swap_blocks = 8 if vram_gb < 14 else 0

    eff_bs = _snap_4n_plus_1(batch_size) if batch_size and batch_size > 0 else auto_bs
    model_dir = POST_MODELS_DIR / "seedvr2"
    model_dir.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "-u", str(cli_py), str(input_path)]
    if "--output" in help_txt:
        cmd += ["--output", str(sr_out_path)]
    elif "-o" in help_txt:
        cmd += ["-o", str(sr_out_path)]

    if "--dit_model" in help_txt:
        cmd += ["--dit_model", ckpt]
    elif "--model" in help_txt:
        cmd += ["--model", ckpt]

    if "--model_dir" in help_txt:
        cmd += ["--model_dir", str(model_dir)]
    if "--resolution" in help_txt and short_edge > 0:
        cmd += ["--resolution", str(short_edge)]
    if "--batch_size" in help_txt:
        cmd += ["--batch_size", str(eff_bs)]
    if "--seed" in help_txt and seed is not None and seed >= 0:
        cmd += ["--seed", str(int(seed))]
    if "--color_correction" in help_txt and color_correction:
        cmd += ["--color_correction", color_correction]
    if use_tiled_vae:
        if "--vae_encode_tiled" in help_txt:
            cmd.append("--vae_encode_tiled")
        if "--vae_decode_tiled" in help_txt:
            cmd.append("--vae_decode_tiled")
    if swap_blocks > 0:
        if "--blocks_to_swap" in help_txt:
            cmd += ["--blocks_to_swap", str(swap_blocks)]
        elif "--block_swap" in help_txt:
            cmd += ["--block_swap", str(swap_blocks)]

    p0, p1 = pct_range
    if progress_cb:
        progress_cb(
            p0 + 2.0,
            f"启动 SeedVR2 扩散重构 [{ckpt.replace('.safetensors', '')}, batch={eff_bs}, color={color_correction}]...",
        )

    last_pct = [p0 + 3.0]

    def _on_line(line: str):
        m_pct = re.search(r"(\d{1,3})\s*%", line)
        m_batch = re.search(r"batch\s+(\d+)\s*/\s*(\d+)", line, re.IGNORECASE)
        if m_batch:
            cur_b, tot_b = int(m_batch.group(1)), max(1, int(m_batch.group(2)))
            frac = min(1.0, cur_b / tot_b)
            last_pct[0] = round(p0 + (p1 - p0) * frac, 1)
            if progress_cb:
                progress_cb(last_pct[0], f"SeedVR2 扩散超分中 (批次 {cur_b}/{tot_b})...")
        elif m_pct:
            frac = min(1.0, int(m_pct.group(1)) / 100.0)
            cand = round(p0 + (p1 - p0) * frac, 1)
            if cand > last_pct[0]:
                last_pct[0] = cand
            if progress_cb:
                progress_cb(last_pct[0], f"SeedVR2 扩散重构中 ({m_pct.group(1)}%)...")
        elif any(k in line.lower() for k in ("download", "loading", "encoding", "decoding", "saving")):
            if progress_cb:
                progress_cb(last_pct[0], f"SeedVR2: {line[:78]}")

    _run_cancellable_subprocess(
        cmd=cmd,
        cwd=repo_dir,
        cancel_ev=cancel_ev,
        on_line=_on_line,
        label=sr_model,
    )

    # Locate output if CLI saved into a directory or suffixed filename
    out_p = Path(sr_out_path)
    if not out_p.exists() or out_p.stat().st_size < 10_000:
        cands = sorted(out_p.parent.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        cands = [c for c in cands if c.resolve() != Path(input_path).resolve()]
        if cands:
            shutil.move(str(cands[0]), str(out_p))
        else:
            raise RuntimeError("SeedVR2 推理结束但未找到输出 MP4 文件")


def _run_flashvsr_upscale(
    input_path: str,
    sr_out_path: str,
    sr_model: str,
    out_w: int,
    out_h: int,
    seed: int = 42,
    cancel_ev: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    pct_range: tuple[float, float] = (5.0, 88.0),
):
    """Run OpenImagingLab FlashVSR+ streaming diffusion VSR in an isolated GPU subprocess."""
    repo_dir = ensure_flashvsr_repo(progress_cb=progress_cb)
    help_txt = _inspect_cli_help(
        "flashvsr_stream",
        [sys.executable, "-m", "inference.run_stream", "--help"],
        cwd=repo_dir,
    )
    weights_dir = POST_MODELS_DIR / "flashvsr_plus_weights"
    mode_val = "turbo" if sr_model == "flashvsr_turbo" else "base"

    # Ensure repo/ckpts has symlinks to every weight file/dir in weights_dir (repo ships an empty ckpts/ dir!)
    if weights_dir.exists():
        ckpts_dir = repo_dir / "ckpts"
        try:
            if ckpts_dir.is_symlink() and ckpts_dir.resolve() != weights_dir.resolve():
                ckpts_dir.unlink()
            if not ckpts_dir.exists():
                os.symlink(weights_dir, ckpts_dir)
            elif ckpts_dir.is_dir() and not ckpts_dir.is_symlink():
                for child in weights_dir.iterdir():
                    if child.name.startswith("."):
                        continue
                    dst_child = ckpts_dir / child.name
                    if not dst_child.exists() and not dst_child.is_symlink():
                        os.symlink(child, dst_child)
        except OSError:
            pass

    cmd = [sys.executable, "-u", "-m", "inference.run_stream", "--input", str(input_path)]
    if "--output" in help_txt:
        cmd += ["--output", str(sr_out_path)]
    elif "--out" in help_txt:
        cmd += ["--out", str(sr_out_path)]
    if "--mode" in help_txt:
        cmd += ["--mode", mode_val]
    mode_ckpt_dir = weights_dir / mode_val
    if "--ckpt-dir" in help_txt and mode_ckpt_dir.exists():
        cmd += ["--ckpt-dir", str(mode_ckpt_dir)]
    elif "--model_dir" in help_txt and weights_dir.exists():
        cmd += ["--model_dir", str(weights_dir)]
    elif "--checkpoint_dir" in help_txt and weights_dir.exists():
        cmd += ["--checkpoint_dir", str(weights_dir)]
    if "--cache-offload-mode" in help_txt:
        cmd += ["--cache-offload-mode", "auto"]
    if "--width" in help_txt and "--height" in help_txt and out_w > 0 and out_h > 0:
        # FlashVSR+ stream runner requires width & height divisible by 128; _finalize_aligned_video aligns exact output size
        fv_w = max(128, int(math.ceil(out_w / 128.0) * 128))
        fv_h = max(128, int(math.ceil(out_h / 128.0) * 128))
        cmd += ["--width", str(fv_w), "--height", str(fv_h)]
    if "--seed" in help_txt and seed is not None and seed >= 0:
        cmd += ["--seed", str(int(seed))]

    p0, p1 = pct_range
    if progress_cb:
        progress_cb(p0 + 2.0, f"启动 FlashVSR+ ({mode_val}) 一步流式扩散超分...")

    last_pct = [p0 + 3.0]

    def _on_line(line: str):
        m_pct = re.search(r"(\d{1,3})\s*%", line)
        if m_pct:
            frac = min(1.0, int(m_pct.group(1)) / 100.0)
            last_pct[0] = max(last_pct[0], round(p0 + (p1 - p0) * frac, 1))
            if progress_cb:
                progress_cb(last_pct[0], f"FlashVSR+ 流式扩散超分中 ({m_pct.group(1)}%)...")
        elif any(k in line.lower() for k in ("load", "stream", "chunk", "save", "done")):
            if progress_cb:
                progress_cb(last_pct[0], f"FlashVSR+: {line[:78]}")

    _run_cancellable_subprocess(
        cmd=cmd,
        cwd=repo_dir,
        cancel_ev=cancel_ev,
        on_line=_on_line,
        label=sr_model,
    )

    out_p = Path(sr_out_path)
    if not out_p.exists() or out_p.stat().st_size < 10_000:
        cands = sorted(out_p.parent.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        cands = [c for c in cands if c.resolve() != Path(input_path).resolve()]
        if cands:
            shutil.move(str(cands[0]), str(out_p))
        else:
            raise RuntimeError("FlashVSR+ 推理结束但未找到输出 MP4 文件")


def _finalize_aligned_video(
    sr_video_path: str,
    audio_source_path: str,
    output_path: str,
    out_w: int,
    out_h: int,
    sharpness: float = 0.0,
):
    """Align diffusion-SR output to exact even-aligned (out_w, out_h), apply optional sharpness, and mux original audio."""
    sr_info = probe_video(sr_video_path)
    filters = []
    if sr_info["width"] != out_w or sr_info["height"] != out_h:
        filters.append(f"scale={out_w}:{out_h}:flags=lanczos")
    sharp_f = _sharpness_vf(sharpness)
    if sharp_f:
        filters.append(sharp_f)

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", sr_video_path,
        "-i", audio_source_path,
        "-map", "0:v:0",
        "-map", "1:a:0?",
    ]
    if filters:
        cmd += [
            "-vf", ",".join(filters),
            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-pix_fmt", "yuv420p",
        ]
    else:
        cmd += ["-c:v", "copy"]
    cmd += [
        "-c:a", "copy",
        "-shortest",
        "-movflags", "+faststart",
        output_path,
    ]
    subprocess.check_call(cmd)


def _open_ffmpeg_writer(
    output_path: str,
    audio_source_path: str,
    width: int,
    height: int,
    fps: float,
    sharpness: float = 0.0,
) -> subprocess.Popen:
    # Always produce universally playable H.264 yuv420p MP4 with faststart for web preview
    # Prefer libx264 CRF 17 (crisp 4K/60fps quality, zero NVENC driver quirks across containers)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", f"{fps:.6f}",
        "-i", "-",
        "-i", audio_source_path,
        "-map", "0:v:0",
        "-map", "1:a:0?",
    ]
    sharp_f = _sharpness_vf(sharpness)
    if sharp_f:
        cmd += ["-vf", sharp_f]
    cmd += [
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-shortest",
        "-movflags", "+faststart",
        output_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _run_ffmpeg_only_enhance(
    input_path: str,
    output_path: str,
    target_w: int,
    target_h: int,
    target_fps: int,
    use_mci_vfi: bool,
    sharpness: float = 2.5,
    progress_cb: Optional[Callable[[float, str], None]] = None,
):
    filters = []
    if use_mci_vfi and target_fps > 0:
        filters.append(f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    filters.append(f"scale={target_w}:{target_h}:flags=lanczos")
    sharp_f = _sharpness_vf(sharpness if sharpness is not None else 2.5)
    if sharp_f:
        filters.append(sharp_f)
    vf = ",".join(filters)

    if progress_cb:
        progress_cb(25.0, f"FFmpeg 高质量增强中 ({target_w}×{target_h}, {target_fps or 24} FPS)...")

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", input_path,
        "-vf", vf,
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-movflags", "+faststart",
        output_path,
    ]
    subprocess.check_call(cmd)
    if progress_cb:
        progress_cb(98.0, "FFmpeg 封装完成")


def enhance_video(
    input_path: str,
    output_path: str,
    target_res: str = "2160p",
    target_fps: int = 60,
    sr_model: str = "realesrgan_anime",
    vfi_model: str = "rife",
    device: str = "cuda",
    sharpness: float = 0.0,
    color_correction: str = "lab",
    batch_size: int = 0,
    seed: int = 42,
    cancel_ev: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Enhance a video via Diffusion VSR (SeedVR2 / FlashVSR+) or Real-ESRGAN + RIFE v4.25 AI VFI.

    - For Diffusion VSR models (`seedvr2_7b`, `seedvr2_3b`, `flashvsr_plus`, `flashvsr_turbo`):
      runs isolated-VRAM diffusion restoration at native FPS FIRST (2.5x faster & stronger temporal coherence),
      then chains Practical-RIFE v4.25 (or FFmpeg align/sharpness) + lossless original audio muxing.
    - For Real-ESRGAN / Lanczos: streams PyAV -> RIFE -> ESRGAN -> FFmpeg pipe directly with zero disk bloat.
    """
    t0 = time.time()
    info = probe_video(input_path)
    in_w, in_h, src_fps = info["width"], info["height"], info["fps"]
    sr_disabled = (sr_model == "none")
    vfi_disabled = (vfi_model == "none") or (not target_fps) or (target_fps <= 0)

    eff_target_res = "native" if sr_disabled else target_res
    out_w, out_h = compute_target_size(in_w, in_h, eff_target_res)
    out_fps = src_fps if vfi_disabled else float(target_fps)

    is_diffusion_sr = (not sr_disabled) and (sr_model in DIFFUSION_SR_MODELS)
    need_vfi = (not vfi_disabled) and (out_fps > src_fps + 0.5)
    if sr_disabled:
        need_sr = False
    elif is_diffusion_sr:
        # Diffusion restoration is useful even at same resolution (e.g. 1080p -> 1080p detail/face rebuild)
        need_sr = (eff_target_res != "native") or (not need_vfi)
    else:
        need_sr = eff_target_res != "native" and (out_w > in_w or out_h > in_h)

    if not need_vfi and not need_sr:
        shutil.copyfile(input_path, output_path)
        return {
            "width": in_w,
            "height": in_h,
            "fps": src_fps,
            "elapsed_sec": round(time.time() - t0, 1),
        }

    # Path 1: Generative Diffusion VSR (SeedVR2-7B / 3B / FlashVSR+ / FlashVSR+ Turbo)
    if is_diffusion_sr and need_sr:
        short_edge = TARGET_SHORT_EDGES.get(target_res, 0) or min(out_w, out_h)
        tmp_dir = Path(tempfile.mkdtemp(prefix="vsr_diff_"))
        sr_tmp_mp4 = str(tmp_dir / "sr_native_fps.mp4")
        try:
            # Make sure PyTorch frees any idle VRAM before launching isolated diffusion subprocess
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

            sr_pct_range = (4.0, 62.0) if need_vfi else (4.0, 92.0)
            if sr_model in ("seedvr2_7b", "seedvr2_3b"):
                _run_seedvr2_upscale(
                    input_path=input_path,
                    sr_out_path=sr_tmp_mp4,
                    sr_model=sr_model,
                    short_edge=short_edge,
                    color_correction=color_correction,
                    batch_size=batch_size,
                    seed=seed,
                    cancel_ev=cancel_ev,
                    progress_cb=progress_cb,
                    pct_range=sr_pct_range,
                )
            else:
                _run_flashvsr_upscale(
                    input_path=input_path,
                    sr_out_path=sr_tmp_mp4,
                    sr_model=sr_model,
                    out_w=out_w,
                    out_h=out_h,
                    seed=seed,
                    cancel_ev=cancel_ev,
                    progress_cb=progress_cb,
                    pct_range=sr_pct_range,
                )

            if not need_vfi:
                if progress_cb:
                    progress_cb(94.0, "正在对齐目标分辨率并无损合入原始立体声音轨...")
                _finalize_aligned_video(
                    sr_video_path=sr_tmp_mp4,
                    audio_source_path=input_path,
                    output_path=output_path,
                    out_w=out_w,
                    out_h=out_h,
                    sharpness=sharpness,
                )
                fin = probe_video(output_path)
                if progress_cb:
                    progress_cb(99.0, "扩散超分与封装完成")
                return {
                    "width": fin["width"],
                    "height": fin["height"],
                    "fps": fin["fps"],
                    "frames": fin["frames"],
                    "elapsed_sec": round(time.time() - t0, 1),
                }

            # Chain RIFE v4.25 (or FFmpeg MCI) interpolation onto the crisp diffusion-upscaled video!
            if progress_cb:
                progress_cb(64.0, f"扩散超分完成，开始 {vfi_model.upper()} 插帧 ({src_fps:.0f}→{out_fps:.0f} FPS)...")

            def _vfi_prog(p: float, msg: str):
                if progress_cb:
                    progress_cb(round(64.0 + (p / 100.0) * 35.0, 1), msg)

            # First ensure exact audio is muxed into sr_tmp_mp4 so downstream RIFE preserves original audio
            sr_with_audio = str(tmp_dir / "sr_with_audio.mp4")
            _finalize_aligned_video(
                sr_video_path=sr_tmp_mp4,
                audio_source_path=input_path,
                output_path=sr_with_audio,
                out_w=out_w,
                out_h=out_h,
                sharpness=0.0,  # apply sharpness once in final VFI encode pass
            )
            vfi_res = enhance_video(
                input_path=sr_with_audio,
                output_path=output_path,
                target_res="native",
                target_fps=int(round(out_fps)),
                sr_model="lanczos",
                vfi_model=vfi_model,
                device=device,
                sharpness=sharpness,
                cancel_ev=cancel_ev,
                progress_cb=_vfi_prog,
            )
            vfi_res["elapsed_sec"] = round(time.time() - t0, 1)
            return vfi_res
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Path 2: Fast pure-FFmpeg path when neither RIFE nor Real-ESRGAN is selected
    if (not need_vfi or vfi_model == "ffmpeg_mci") and (not need_sr or sr_model in ("lanczos", "none")):
        _run_ffmpeg_only_enhance(
            input_path,
            output_path,
            out_w,
            out_h,
            int(round(out_fps)) if need_vfi else 0,
            use_mci_vfi=(need_vfi and vfi_model == "ffmpeg_mci"),
            sharpness=sharpness if sharpness > 0 else 2.5,
            progress_cb=progress_cb,
        )
        return {
            "width": out_w,
            "height": out_h,
            "fps": out_fps,
            "elapsed_sec": round(time.time() - t0, 1),
        }

    # Path 3: Streaming PyAV -> RIFE v4.25 -> Real-ESRGAN -> FFmpeg pipe
    if progress_cb:
        progress_cb(3.0, f"解码源视频 ({in_w}×{in_h} @ {src_fps:.1f} FPS)...")
    src_frames, src_fps = _read_all_frames_rgb(input_path)
    n_src = len(src_frames)
    if n_src == 0:
        raise RuntimeError("无法从源视频中解码出任何帧")

    use_gpu = device.startswith("cuda") and torch.cuda.is_available()
    dev = "cuda" if use_gpu else "cpu"
    use_half = use_gpu

    rife_net = None
    esrgan_desc = None
    writer = None

    try:
        # 1. Load RIFE v4.25 if AI frame interpolation is requested
        if need_vfi and vfi_model == "rife":
            if progress_cb:
                progress_cb(6.0, f"加载 RIFE v4.25 AI 光流插帧模型 ({src_fps:.0f}→{out_fps:.0f} FPS)...")
            rife_net = load_rife_v425(device=dev, half=use_half)

        # 2. Load Real-ESRGAN if AI super-resolution is requested
        if need_sr and sr_model in ESRGAN_FILES:
            if progress_cb:
                progress_cb(10.0, f"加载超分模型 {sr_model} ({in_w}×{in_h}→{out_w}×{out_h})...")
            esrgan_desc = load_esrgan_model(sr_model, device=dev, half=use_half)

        # Compute exact output frame timeline preserving exact duration
        if need_vfi:
            duration_sec = (n_src - 1) / max(src_fps, 1e-3)
            n_out = max(n_src, int(round(duration_sec * out_fps)) + 1)
        else:
            n_out = n_src
            out_fps = src_fps

        # Open streaming FFmpeg encoder (pipes frames directly to H.264 MP4 + copies original audio)
        writer = _open_ffmpeg_writer(output_path, input_path, out_w, out_h, out_fps, sharpness=sharpness)
        assert writer.stdin is not None

        # Pick fast large tile on high-VRAM GPUs (A100/G4/H100 >= 40 GB -> zero tiling for 768p!)
        tile_sz = 640
        if use_gpu:
            try:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if vram_gb >= 40:
                    tile_sz = 1536
            except Exception:
                pass

        # Scene-cut threshold (mean abs diff in [0, 255]) to avoid ghosting across hard cuts
        scene_cut_thresh = 42.0

        for k in range(n_out):
            if cancel_ev and cancel_ev.is_set():
                raise PostProcessCancelled("用户取消了后处理任务")

            # Step A: Produce frame k at source resolution via RIFE (or direct frame)
            if not need_vfi:
                frame = src_frames[k]
            else:
                src_pos = (k / out_fps) * src_fps
                i0 = int(math.floor(src_pos))
                i0 = min(max(i0, 0), n_src - 1)
                i1 = min(i0 + 1, n_src - 1)
                t = src_pos - i0

                if i0 == i1 or t < 1e-3:
                    frame = src_frames[i0]
                elif t > 1.0 - 1e-3:
                    frame = src_frames[i1]
                elif rife_net is not None:
                    # Quick scene-cut check
                    mad = float(
                        np.abs(
                            src_frames[i0][::8, ::8].astype(np.float32)
                            - src_frames[i1][::8, ::8].astype(np.float32)
                        ).mean()
                    )
                    if mad > scene_cut_thresh:
                        frame = src_frames[i0] if t < 0.5 else src_frames[i1]
                    else:
                        frame = rife_infer_pair(rife_net, src_frames[i0], src_frames[i1], t, device=dev, half=use_half)
                else:
                    frame = src_frames[i0] if t < 0.5 else src_frames[i1]

            # Step B: Super-Resolution to target (out_w, out_h)
            if need_sr and esrgan_desc is not None:
                out_frame = upscale_frame_tiled(
                    esrgan_desc,
                    frame,
                    out_w,
                    out_h,
                    device=dev,
                    half=use_half,
                    tile=tile_sz,
                    tile_pad=32,
                )
            elif frame.shape[1] != out_w or frame.shape[0] != out_h:
                # High-quality GPU bicubic+AA resize when Lanczos/fast selected alongside RIFE
                ten = torch.from_numpy(frame).to(device=dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
                ten = F.interpolate(ten, size=(out_h, out_w), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
                out_frame = (ten[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            else:
                out_frame = frame

            writer.stdin.write(out_frame.tobytes())

            if progress_cb and (k % 5 == 0 or k == n_out - 1):
                pct = 12.0 + (k + 1) / max(n_out, 1) * 85.0
                stage_parts = []
                if need_vfi:
                    stage_parts.append(f"RIFE {int(round(out_fps))}FPS")
                if need_sr:
                    stage_parts.append(f"{sr_model} {target_res}")
                progress_cb(
                    round(pct, 1),
                    f"AI 增强处理中 [{' + '.join(stage_parts)}] {k + 1}/{n_out} 帧...",
                )

        writer.stdin.close()
        ret = writer.wait()
        writer = None
        if ret != 0:
            raise RuntimeError(f"FFmpeg 封装返回异常码 {ret}")

        if progress_cb:
            progress_cb(99.0, "音视频封装完毕")

        return {
            "width": out_w,
            "height": out_h,
            "fps": out_fps,
            "frames": n_out,
            "elapsed_sec": round(time.time() - t0, 1),
        }
    finally:
        if writer is not None:
            try:
                if writer.stdin:
                    writer.stdin.close()
                writer.terminate()
            except Exception:
                pass
        del rife_net, esrgan_desc, src_frames
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
