"""Deploy MiniMax-H3 (native BF16) on a single Colab GPU (G4 96GB / A100 80GB / H100 80GB)
using Hugging Face Diffusers ModularPipeline + ComponentsManager auto CPU offload,
and generate a synchronized 768p stereo audio-video clip.
"""

import argparse
import inspect
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
try:
    import hf_transfer  # noqa: F401
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
except ImportError:
    pass

import torch
from diffusers import ComponentsManager, ModularPipeline
from diffusers.utils import load_image
from diffusers.utils.export_utils import encode_video, export_to_video
from huggingface_hub import snapshot_download

REPO_ID = "MiniMaxAI/MiniMax-H3"


def ensure_local_model(model_dir: str, workflow: str) -> str:
    """Download only the required native BF16 diffusers components (~134 GB for t2va/fl2va)
    directly into `model_dir` using parallel workers if not already present.
    """
    dst = Path(model_dir)
    needed_transformer = "transformer_ref" if workflow == "ref2va" else "transformer"
    if (dst / needed_transformer).exists() and (dst / "text_encoder").exists() and (dst / "vae").exists():
        print(f"[download] Using existing local model directory: {dst}", flush=True)
        return str(dst)

    allow_patterns = [
        "model_index.json",
        "modular_model_index.json",
        "text_encoder/*",
        f"{needed_transformer}/*",
        "vae/*",
        "audio_vae/*",
        "processor/*",
        "tokenizer/*",
        "scheduler/*",
        "audio_scheduler/*",
    ]
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(
        f"[download] Pulling {REPO_ID} ({workflow} subset, ~134 GB) -> {dst} "
        f"(max_workers=8, HF_XET_HP={os.environ.get('HF_XET_HIGH_PERFORMANCE', '0')})...",
        flush=True,
    )
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(dst),
        allow_patterns=allow_patterns,
        max_workers=8,
    )
    free_gb = shutil.disk_usage("/").free / (1024 ** 3)
    print(
        f"[download] Finished in {(time.time() - t0)/60:.1f} min. Free disk: {free_gb:.1f} GB",
        flush=True,
    )
    return str(dst)


def prepare_local_modular_entry(model_dir: str) -> str:
    """Create a zero-copy symlink entry directory with `modular_model_index.json`
    rewritten to point `pretrained_model_name_or_path` at the local directory,
    so `ModularPipeline.load_components()` loads 100% locally without re-downloading.
    """
    src_root = Path(model_dir).resolve()
    entry_dir = Path("/tmp/minimax_h3_local_entry")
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
        for k, v in data.items():
            if isinstance(v, list) and len(v) >= 3 and isinstance(v[2], dict):
                if v[2].get("pretrained_model_name_or_path") == REPO_ID:
                    v[2]["pretrained_model_name_or_path"] = str(src_root)
        (entry_dir / idx_name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    return str(entry_dir)


def save_video_with_audio(video, audio, sampling_rate: int, output_path: str, fps: int = 24):
    """Robustly export video + stereo audio with fallbacks so a finished render is never lost."""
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

    last_err = None
    for idx, cand in enumerate(candidates):
        try:
            kwargs = {"fps": fps, "output_path": output_path}
            if cand is not None:
                kwargs["audio"] = cand
                kwargs[sr_key] = int(sampling_rate)
            encode_video(video, **kwargs)
            print(f"[save] encode_video succeeded (candidate #{idx}, shape={getattr(cand, 'shape', None)})", flush=True)
            return
        except Exception as e:
            last_err = e
            print(f"[save] encode_video candidate #{idx} failed: {e}", flush=True)

    # Fallback: export silent video + wav + ffmpeg mux
    print(f"[save] Falling back to export_to_video + ffmpeg mux (last err: {last_err})", flush=True)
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
            arr = arr.T  # (samples, channels)
        arr = np.clip(arr, -1.0, 1.0)
        pcm = (arr * 32767.0).astype(np.int16)
        n_channels = 1 if pcm.ndim == 1 else pcm.shape[1]
        with wave.open(tmp_wav, "wb") as wf:
            wf.setnchannels(n_channels)
            wf.setsampwidth(2)
            wf.setframerate(int(sampling_rate))
            wf.writeframes(pcm.tobytes())
        subprocess.check_call([
            "ffmpeg", "-y", "-i", tmp_vid, "-i", tmp_wav,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            output_path,
        ])
        os.remove(tmp_vid)
        os.remove(tmp_wav)
    else:
        os.replace(tmp_vid, output_path)


def main():
    parser = argparse.ArgumentParser(description="Run MiniMax-H3 on single Colab GPU")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/content/MiniMax-H3",
        help="Path to local/Drive MiniMax-H3 diffusers directory",
    )
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Auto-download required workflow subset from HF if model-path is missing",
    )
    parser.add_argument(
        "--workflow",
        type=str,
        default="t2va",
        choices=["t2va", "fl2va", "ref2va"],
        help="Workflow to run (t2va, fl2va, ref2va)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Anime cinematic medium shot in the vibrant cel-shaded art style of Genshin Impact, "
            "slowly pushing in on a bright, sunny afternoon in a Liyue terrace garden. "
            "Hu Tao from Genshin Impact—a cheerful young girl with long dark brown twin-tails, "
            "bright crimson eyes with distinctive plum-blossom pupils, wearing her iconic dark brown "
            "mandarin-collared funeral parlor hat adorned with red plum blossoms and a dark coat "
            "with crimson and gold trim—holds an open traditional Chinese crimson-and-ivory painted "
            "oil-paper umbrella resting gently over her shoulder. Warm golden sunlight filters softly "
            "through the translucent oiled paper, casting a luminous warm glow across her playful smiling "
            "face. She pauses beside lush blooming crimson Silk Flowers (霓裳花) along a carved stone "
            "balustrade, gently reaching out with one hand to admire the glowing red petals swaying in "
            "the warm breeze as a few delicate petals drift slowly through the sunlit air. "
            "Overall soundscape: gentle warm spring breeze rustling silk flower leaves, soft distant "
            "birdsong, faint wooden wind chimes, accompanied by a light, peaceful Liyue-style guzheng "
            "and bamboo flute melody."
        ),
    )
    parser.add_argument("--image", type=str, default=None, help="Optional first-frame image path/URL")
    parser.add_argument("--num-frames", type=int, default=124, help="Number of frames (~5.17s at 24fps, 17*7+5)")
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="/content/minimax_h3_hutao.mp4")
    parser.add_argument(
        "--drive-output-dir",
        type=str,
        default="/content/drive/MyDrive/MiniMax-H3-outputs",
    )
    args = parser.parse_args()

    print(f"[env] PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(
            f"[env] GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB VRAM)",
            flush=True,
        )

    # Prefer mounted Google Drive copy if present and user didn't override
    drive_model = "/content/drive/MyDrive/MiniMax-H3"
    if not os.path.isdir(args.model_path) and os.path.isdir(drive_model):
        print(f"[load] Found mounted Drive model at {drive_model}", flush=True)
        args.model_path = drive_model
    elif args.auto_download:
        ensure_local_model(args.model_path, args.workflow)

    t0 = time.time()
    print("[load] Initializing ComponentsManager with auto CPU offload (memory_reserve_margin=6GB)...", flush=True)
    manager = ComponentsManager()
    manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="6GB")

    is_local = os.path.isdir(args.model_path)
    load_path = prepare_local_modular_entry(args.model_path) if is_local else args.model_path
    print(f"[load] Loading ModularPipeline from {load_path} (source={args.model_path}, workflow={args.workflow})...", flush=True)
    pipe = ModularPipeline.from_pretrained(
        load_path,
        components_manager=manager,
        local_files_only=is_local,
    )
    pipe.load_components(workflow=args.workflow, dtype=torch.bfloat16)
    print(f"[load] Loaded components in {time.time() - t0:.1f}s", flush=True)

    call_kwargs = {
        "prompt": args.prompt,
        "num_frames": args.num_frames,
        "height": args.height,
        "width": args.width,
        "num_inference_steps": args.steps,
        "generator": torch.Generator("cpu").manual_seed(args.seed),
        "output": ["videos", "audio", "sampling_rate"],
    }
    if args.image:
        call_kwargs["image"] = load_image(args.image)

    print(
        f"[infer] Generating {args.num_frames} frames ({args.width}x{args.height}, {args.steps} steps)...",
        flush=True,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    results = pipe(**call_kwargs)
    gen_sec = time.time() - t1
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    print(f"[infer] Generation finished in {gen_sec:.1f}s (peak VRAM: {peak_gb:.2f} GB)", flush=True)

    videos = results["videos"]
    video = videos[0] if isinstance(videos, (list, tuple)) else videos
    audio = results.get("audio")
    sampling_rate = results.get("sampling_rate", 32000)
    print(
        f"[infer] Output shapes: video len={len(video) if hasattr(video, '__len__') else type(video)}, "
        f"audio={getattr(audio, 'shape', type(audio))}, sr={sampling_rate}",
        flush=True,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_video_with_audio(video, audio, sampling_rate, str(out_path), fps=24)
    print(f"[save] Saved local video: {out_path} ({out_path.stat().st_size / 1024**2:.2f} MB)", flush=True)

    if args.drive_output_dir and Path("/content/drive/MyDrive").exists():
        drive_dir = Path(args.drive_output_dir)
        drive_dir.mkdir(parents=True, exist_ok=True)
        drive_out = drive_dir / out_path.name
        shutil.copyfile(out_path, drive_out)
        os.sync()
        print(f"[save] Copied to Google Drive: {drive_out}", flush=True)


if __name__ == "__main__":
    main()
