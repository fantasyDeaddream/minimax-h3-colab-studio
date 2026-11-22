"""MiniMax-H3 Video Post-Processing Pipeline:
- AI Frame Interpolation: Practical-RIFE v4.25 (arbitrary timestep 24 -> 30 / 50 / 60 FPS, scene-cut aware)
  + FFmpeg minterpolate fallback
- AI Super-Resolution: Real-ESRGAN via Spandrel (x4plus, x2plus, x4plus_anime_6B) with FP16 tiling +
  supersampled Lanczos resize to exact 1080p / 1440p / 2160p (aspect-ratio preserving, even-aligned)
- Zero disk bloat: streams frames directly via PyAV -> GPU -> FFmpeg pipe, preserving original stereo audio losslessly.
"""

from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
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

TARGET_SHORT_EDGES = {
    "native": 0,
    "1080p": 1080,
    "1440p": 1440,
    "2160p": 2160,
}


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


def _open_ffmpeg_writer(
    output_path: str,
    audio_source_path: str,
    width: int,
    height: int,
    fps: float,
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
    progress_cb: Optional[Callable[[float, str], None]] = None,
):
    filters = []
    if use_mci_vfi and target_fps > 0:
        filters.append(f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    filters.append(f"scale={target_w}:{target_h}:flags=lanczos")
    filters.append("unsharp=5:5:0.45:5:5:0.0")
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
    cancel_ev: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Enhance a video via RIFE v4.25 AI Frame Interpolation + Real-ESRGAN AI Super-Resolution.

    Streams frames directly into FFmpeg pipe to avoid temporary disk bloat, preserving original
    32 kHz stereo audio losslessly.
    """
    t0 = time.time()
    info = probe_video(input_path)
    in_w, in_h, src_fps = info["width"], info["height"], info["fps"]
    out_w, out_h = compute_target_size(in_w, in_h, target_res)
    out_fps = float(target_fps) if (target_fps and target_fps > 0) else src_fps

    need_vfi = out_fps > src_fps + 0.5
    need_sr = target_res != "native" and (out_w > in_w or out_h > in_h)

    if not need_vfi and not need_sr:
        import shutil

        shutil.copyfile(input_path, output_path)
        return {
            "width": in_w,
            "height": in_h,
            "fps": src_fps,
            "elapsed_sec": round(time.time() - t0, 1),
        }

    # Fast pure-FFmpeg path when neither RIFE nor Real-ESRGAN is selected
    if (not need_vfi or vfi_model == "ffmpeg_mci") and (not need_sr or sr_model == "lanczos"):
        _run_ffmpeg_only_enhance(
            input_path,
            output_path,
            out_w,
            out_h,
            int(round(out_fps)) if need_vfi else 0,
            use_mci_vfi=(need_vfi and vfi_model == "ffmpeg_mci"),
            progress_cb=progress_cb,
        )
        return {
            "width": out_w,
            "height": out_h,
            "fps": out_fps,
            "elapsed_sec": round(time.time() - t0, 1),
        }

    # Decode source video frames (at 768p 5-15s, 124-362 frames ~= 0.35-1.1 GB RAM — tiny on 176 GB host)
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
        writer = _open_ffmpeg_writer(output_path, input_path, out_w, out_h, out_fps)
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
