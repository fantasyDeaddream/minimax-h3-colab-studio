"""Local launcher for MiniMax-H3 FastAPI Studio on Google Colab (via `colab` CLI).

Usage:
  # Recommended hybrid mode: fast 8-worker HF NVMe model pull (~8 min) + optional Drive mount for saving outputs
  python studio/launch_colab_studio.py --model-source hf --mount-drive

  # Zero-popup unattended mode (no Drive popup; browser download only, ~8 min model pull)
  python studio/launch_colab_studio.py --model-source hf

  # Direct Google Drive model mode (reads /content/drive/MyDrive/MiniMax-H3, ~26-35 min load)
  python studio/launch_colab_studio.py --model-source drive --mount-drive

  # Stop studio and release GPU
  python studio/launch_colab_studio.py --stop
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

STUDIO_DIR = Path(__file__).resolve().parent
SESSION_NAME = "h3-studio"


def run(cmd: list[str], env=None, check=True) -> subprocess.CompletedProcess:
    print(f"[launcher] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, env=env, check=check)


def provision_gpu(prefer: str) -> str:
    env = os.environ.copy()
    env["COLAB_CLI_RETRY_BACKOFF"] = "2"
    env["COLAB_CLI_RETRIES"] = "1"

    order = [
        ("G4", ["--gpu", "G4"]),
        ("A100-HM", ["--gpu", "A100", "--high-mem"]),
        ("H100", ["--gpu", "H100"]),
    ]
    if prefer != "auto":
        order = [x for x in order if x[0].lower().startswith(prefer.lower())] + [
            x for x in order if not x[0].lower().startswith(prefer.lower())
        ]

    for label, flags in order:
        print(f"[launcher] Trying {label}...", flush=True)
        res = run(["colab", "new", "-s", SESSION_NAME] + flags, env=env, check=False)
        if res.returncode == 0:
            print(f"[launcher] Provisioned {label}!", flush=True)
            return label
    raise RuntimeError("G4 / A100 High-RAM / H100 are all currently unavailable (503). Please retry shortly.")


def install_deps():
    code = r"""
import subprocess, sys
pkgs = [
    "git+https://github.com/huggingface/diffusers.git",
    "transformers>=4.57.0",
    "accelerate",
    "safetensors",
    "librosa",
    "av",
    "imageio[ffmpeg]",
    "sentencepiece",
    "einops",
    "ftfy",
    "hf_xet",
    "hf_transfer",
    "fastapi",
    "uvicorn[standard]",
    "python-multipart",
    "spandrel",
]
print("[setup] Installing dependencies via uv...", flush=True)
r = subprocess.run(["uv", "pip", "install", "--system", "--upgrade"] + pkgs)
if r.returncode != 0:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U"] + pkgs)
import torch
cu_ver = (torch.version.cuda or "").replace(".", "")
idx_url = f"https://download.pytorch.org/whl/cu{cu_ver}" if cu_ver else None
if idx_url:
    r2 = subprocess.run(["uv", "pip", "install", "--system", "--upgrade", "torchaudio", "torchvision", "--index-url", idx_url])
else:
    r2 = subprocess.CompletedProcess([], 1)
if r2.returncode != 0:
    subprocess.run(["uv", "pip", "install", "--system", "--upgrade", "torchaudio", "torchvision"])
print("[setup] Dependencies ready!", flush=True)
"""
    subprocess.run(
        ["colab", "exec", "-s", SESSION_NAME, "--timeout", "0"],
        input=code,
        text=True,
        check=True,
    )
    run(["colab", "restart-kernel", "-s", SESSION_NAME])


def upload_studio_files():
    prep = "import os; os.makedirs('/content/studio/static', exist_ok=True); print('dirs ok')"
    subprocess.run(
        ["colab", "exec", "-s", SESSION_NAME, "--timeout", "60"],
        input=prep,
        text=True,
        check=True,
    )
    for rel in ["server.py", "postprocess.py", "bootstrap_colab.py", "static/index.html"]:
        local_file = STUDIO_DIR / rel
        remote_file = f"/content/studio/{rel}"
        run(["colab", "upload", "-s", SESSION_NAME, str(local_file), remote_file])


def main():
    parser = argparse.ArgumentParser(description="Launch MiniMax-H3 Studio on Colab")
    parser.add_argument("--gpu", default="auto", choices=["auto", "g4", "a100", "h100"])
    parser.add_argument("--model-source", default="hf", choices=["hf", "drive", "auto"])
    parser.add_argument("--mount-drive", action="store_true", help="Mount Google Drive for saving outputs / reading Drive models")
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--idle-shutdown-min", type=int, default=120, help="Auto-release keepalive after N idle minutes (0 disables)")
    parser.add_argument("--skip-provision", action="store_true", help="Reuse already running h3-studio session")
    parser.add_argument("--stop", action="store_true", help="Stop h3-studio session and release GPU")
    args = parser.parse_args()

    if args.stop:
        run(["colab", "stop", "-s", SESSION_NAME], check=False)
        run(["colab", "sessions"], check=False)
        run(["colab", "usage"], check=False)
        return

    if not args.skip_provision:
        provision_gpu(args.gpu)
        install_deps()

    if args.mount_drive or args.model_source == "drive":
        run(["colab", "drivemount", "-s", SESSION_NAME])

    upload_studio_files()

    argv_items = [
        "/content/studio/bootstrap_colab.py",
        "--model-source", args.model_source,
        "--idle-shutdown-min", str(args.idle_shutdown_min),
    ]
    if args.no_preload:
        argv_items.append("--no-preload")
    bootstrap_cmd = (
        f"import runpy, sys; sys.argv = {argv_items!r}; "
        "runpy.run_path('/content/studio/bootstrap_colab.py', run_name='__main__')"
    )
    subprocess.run(
        ["colab", "exec", "-s", SESSION_NAME, "--timeout", "0"],
        input=bootstrap_cmd,
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()
