"""Local launcher for MiniMax-H3 & Starlight-Class Diffusion VSR Studio on Google Colab (via `colab` CLI).

Usage:
  # 1) Full Mode (MiniMax-H3 + SeedVR2/FlashVSR+/Real-ESRGAN + RIFE v4.25 + Dual REST APIs)
  python studio/launch_colab_studio.py --mode full --model-source hf --mount-drive

  # 2) Standalone Enhance-Only Mode (skips 134 GB H3 pull; runs on cheaper L4 / A100 / G4!)
  python studio/launch_colab_studio.py --mode enhance-only --gpu auto

  # 3) Stop studio and release GPU
  python studio/launch_colab_studio.py --stop [--mode enhance-only]
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

STUDIO_DIR = Path(__file__).resolve().parent


class TooManyAssignmentsQuotaError(RuntimeError):
    """Raised when Colab reports concurrent GPU assignment limit (exit code 42)."""


def run(cmd: list[str], env=None, check=True, timeout: Optional[float] = 180.0) -> subprocess.CompletedProcess:
    print(f"[launcher] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, timeout=timeout, check=check)


def _run_capture_and_echo(cmd: list[str], env=None, timeout: float = 120.0) -> tuple[int, str]:
    print(f"[launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    out = (res.stdout or b"").decode("utf-8", errors="replace")
    if out:
        print(out, end="" if out.endswith("\n") else "\n", flush=True)
    return res.returncode, out


def provision_gpu(
    session_name: str,
    prefer: str,
    mode: str,
    strict_gpu: bool = False,
    retry_rounds: int = 4,
    quant: str = "fp8",
) -> str:
    env = os.environ.copy()
    # Outer loop handles retries cleanly; keep inner retry=0 so each G4 attempt cycles ~4x faster (~40s vs ~170s)
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_RETRY_BACKOFF"] = "3"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "120"

    if mode == "enhance-only":
        order = [
            ("L4", ["--gpu", "L4"]),
            ("A100", ["--gpu", "A100"]),
            ("G4", ["--gpu", "G4"]),
            ("H100", ["--gpu", "H100"]),
            ("T4", ["--gpu", "T4", "--high-mem"]),
        ]
    elif quant == "fp8":
        # Native FP8 Tensor Cores (_scaled_mm) + 70GB Qwen3-VL require SM_90/SM_120 >= 80GB (G4 95GB or H100 80GB).
        # Never fall back to Ampere A100 SM_80 in fp8 mode!
        order = [
            ("G4", ["--gpu", "G4"]),
            ("H100", ["--gpu", "H100"]),
        ]
    else:
        order = [
            ("G4", ["--gpu", "G4"]),
            ("H100", ["--gpu", "H100"]),
            ("A100-HM", ["--gpu", "A100", "--high-mem"]),
        ]

    if prefer != "auto":
        matched = [x for x in order if x[0].lower().startswith(prefer.lower())]
        if strict_gpu and matched:
            order = matched
        else:
            order = matched + [x for x in order if not x[0].lower().startswith(prefer.lower())]

    for rnd in range(1, max(1, retry_rounds) + 1):
        quota_refused_count = 0
        for label, flags in order:
            ts = time.strftime("%H:%M:%S")
            print(f"[launcher {ts}] Round {rnd}/{retry_rounds} Trying {label} (session={session_name}, mode={mode})...", flush=True)
            try:
                rc, out = _run_capture_and_echo(["colab", "new", "-s", session_name] + flags, env=env, timeout=120.0)
                if rc == 0:
                    print(f"[launcher] Provisioned {label}!", flush=True)
                    return label
                low = out.lower()
                # Match colab-cli's ACTUAL 412 handler output (never match 'TooManyAssignmentsError' which
                # appears in Rich traceback source-context lines even on ordinary HTTP 503 errors!).
                if "allocation refused (precondition failed)" in low or "too many active sessions" in low:
                    quota_refused_count += 1
                    print(f"[launcher] {label} returned HTTP 412 Allocation Refused (precondition failed).", flush=True)
            except subprocess.TimeoutExpired:
                print(f"[launcher] Round {rnd} ({label}) timed out after 120s (transient network/auth stall), retrying...", flush=True)
        if quota_refused_count == len(order):
            print("[launcher] QUOTA_LIMIT: All target accelerators returned HTTP 412 (too many active sessions / quota limit)!", flush=True)
            raise TooManyAssignmentsQuotaError("All target accelerators refused with HTTP 412 (too many active sessions)")
        if rnd < retry_rounds:
            print(f"[launcher] Round {rnd} unavailable (503), sleeping 10s before retry...", flush=True)
            time.sleep(10)
    raise RuntimeError("Target Colab GPUs are currently unavailable (503). Please retry shortly.")


def install_deps(session_name: str, mode: str):
    if mode == "enhance-only":
        pkgs = [
            "accelerate",
            "safetensors",
            "av",
            "imageio[ffmpeg]",
            "einops",
            "omegaconf",
            "rotary-embedding-torch",
            "opencv-python-headless",
            "hf_xet",
            "hf_transfer",
            "huggingface_hub",
            "fastapi",
            "uvicorn[standard]",
            "python-multipart",
            "spandrel",
        ]
    else:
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
            "omegaconf",
            "rotary-embedding-torch",
            "opencv-python-headless",
            "hf_xet",
            "hf_transfer",
            "fastapi",
            "uvicorn[standard]",
            "python-multipart",
            "spandrel",
        ]

    code = f"""
import subprocess, sys
pkgs = {pkgs!r}
print("[setup] Installing dependencies ({mode}) via uv...", flush=True)
r = subprocess.run(["uv", "pip", "install", "--system", "--upgrade"] + pkgs)
if r.returncode != 0:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U"] + pkgs)
if {mode!r} == "full":
    import torch
    cu_ver = (torch.version.cuda or "").replace(".", "")
    idx_url = f"https://download.pytorch.org/whl/cu{{cu_ver}}" if cu_ver else None
    if idx_url:
        r2 = subprocess.run(["uv", "pip", "install", "--system", "--upgrade", "torchaudio", "torchvision", "--index-url", idx_url])
    else:
        r2 = subprocess.CompletedProcess([], 1)
    if r2.returncode != 0:
        subprocess.run(["uv", "pip", "install", "--system", "--upgrade", "torchaudio", "torchvision"])
print("[setup] Dependencies ready!", flush=True)
"""
    subprocess.run(
        ["colab", "exec", "-s", session_name, "--timeout", "0"],
        input=code,
        text=True,
        timeout=600,
        check=True,
    )
    run(["colab", "restart-kernel", "-s", session_name], timeout=60.0)
    time.sleep(5)


def exec_with_retry(session_name: str, code: str, timeout: str = "60", retries: int = 5, wall_timeout: Optional[int] = 120):
    for attempt in range(1, retries + 1):
        try:
            res = subprocess.run(
                ["colab", "exec", "-s", session_name, "--timeout", timeout],
                input=code,
                text=True,
                timeout=wall_timeout,
                check=False,
            )
            if res.returncode == 0:
                return
            rc_info = f"rc={res.returncode}"
        except subprocess.TimeoutExpired:
            rc_info = f"wall_timeout={wall_timeout}s"
        if attempt < retries:
            print(f"[launcher] colab exec failed (attempt {attempt}/{retries}, {rc_info}), restarting kernel & retrying in 8s...", flush=True)
            try:
                subprocess.run(["colab", "restart-kernel", "-s", session_name], stdin=subprocess.DEVNULL, timeout=45, check=False)
            except subprocess.TimeoutExpired:
                pass
            time.sleep(8)
        else:
            raise RuntimeError(f"colab exec failed after {retries} attempts ({rc_info})")


def mount_google_drive_safe(session_name: str, timeout_sec: int = 90) -> bool:
    """Attempt non-blocking Google Drive mount inside the Colab VM.

    Never hangs waiting for interactive stdin, avoids Windows UTF-8 pipe decode
    deadlocks (`errors='replace'`), and never aborts G4 boot if Google requires
    one-time interactive re-authorization.
    """
    check_code = (
        "import os, pathlib; "
        "ok = pathlib.Path('/content/drive/MyDrive').is_dir() and "
        "(os.path.ismount('/content/drive') or os.path.ismount('/content/drive/MyDrive')); "
        "print('DRIVE_MOUNTED=' + ('1' if ok else '0'))"
    )

    def _is_mounted() -> bool:
        try:
            chk = subprocess.run(
                ["colab", "exec", "-s", session_name, "--timeout", "20"],
                input=check_code,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=35,
                check=False,
            )
            return "DRIVE_MOUNTED=1" in (chk.stdout or "")
        except Exception:
            return False

    if _is_mounted():
        print(f"[launcher] Google Drive already mounted at /content/drive/MyDrive on {session_name}.", flush=True)
        return True

    for attempt in range(1, 3):
        print(
            f"[launcher] Auto-mounting Google Drive on {session_name} "
            f"(attempt {attempt}/2, timeout={timeout_sec}s, non-blocking)...",
            flush=True,
        )
        try:
            res = subprocess.run(
                ["colab", "drivemount", "-s", session_name],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=timeout_sec,
                check=False,
            )
            out = (
                (res.stdout or b"").decode("utf-8", errors="replace")
                + "\n"
                + (res.stderr or b"").decode("utf-8", errors="replace")
            )
            if "Mounted at /content/drive" in out:
                print(f"[launcher] Google Drive auto-mounted OK at /content/drive/MyDrive on {session_name}!", flush=True)
                return True
            if "REQUIRED: Google Drive Authorization needed" in out and "Mounted at" not in out:
                print(
                    "[launcher] WARNING: Google Drive needs one-time interactive browser consent "
                    f"(continuing G4 boot without blocking; run `colab drivemount -s {session_name}` once to authorize).",
                    flush=True,
                )
        except subprocess.TimeoutExpired:
            print(f"[launcher] WARNING: colab drivemount timed out after {timeout_sec}s (attempt {attempt}/2).", flush=True)
        except Exception as e:
            print(f"[launcher] WARNING: colab drivemount error: {e} (attempt {attempt}/2).", flush=True)

        if _is_mounted():
            print(f"[launcher] Google Drive auto-mounted OK at /content/drive/MyDrive on {session_name}!", flush=True)
            return True
        if attempt < 2:
            time.sleep(4)

    print(f"[launcher] Google Drive not mounted on {session_name}; continuing with local/migration backup.", flush=True)
    return False


def upload_studio_files(session_name: str):
    prep = "import os; os.makedirs('/content/studio/static', exist_ok=True); print('dirs ok')"
    exec_with_retry(session_name, prep, timeout="60", retries=5)
    for rel in ["server.py", "postprocess.py", "bootstrap_colab.py", "static/index.html"]:
        local_file = STUDIO_DIR / rel
        remote_file = f"/content/studio/{rel}"
        run(["colab", "upload", "-s", session_name, str(local_file), remote_file])


def main():
    parser = argparse.ArgumentParser(description="Launch MiniMax-H3 & Diffusion VSR Studio on Colab")
    parser.add_argument("--mode", default="full", choices=["full", "enhance-only"])
    parser.add_argument("--quant", default="fp8", choices=["bf16", "fp8"])
    parser.add_argument("--session", default="", help="Colab session name (defaults: h3-studio or enhance-studio)")
    parser.add_argument("--gpu", default="auto", choices=["auto", "l4", "t4", "g4", "a100", "h100"])
    parser.add_argument("--strict-gpu", action="store_true", help="Only allocate the requested --gpu without falling back")
    parser.add_argument("--retry-rounds", type=int, default=4, help="Max provisioning retry rounds on transient 503")
    parser.add_argument("--model-source", default="hf", choices=["hf", "drive", "auto"])
    parser.add_argument("--mount-drive", action="store_true", help="Mount Google Drive for saving outputs / reading Drive models")
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--no-prefetch-ref", action="store_true")
    parser.add_argument("--token", default="", help="Optional fixed Bearer token instead of random token")
    parser.add_argument("--admin-secret", default="", help="Admin secret for Blue-Green migration & portal registration")
    parser.add_argument("--portal-url", default="", help="Permanent portal URL (e.g. https://minimaxh3.battlesc2.top)")
    parser.add_argument("--portal-secret", default="", help="Shared secret for portal heartbeat registration")
    parser.add_argument("--node-id", default="", help="Logical node identifier (e.g. g4-blue / g4-green)")
    parser.add_argument("--slot", default="slot-a", help="Cluster GPU slot name (slot-a | slot-b)")
    parser.add_argument("--preload-family", default="fl2va", choices=["fl2va", "ref2va"], help="Primary model family to preload on boot")
    parser.add_argument("--standby", action="store_true", help="Register as standby node until promoted")
    parser.add_argument("--daemon-in-vm", action="store_true", help="Run bootstrap_colab.py as detached daemon inside VM and return after STUDIO_URL prints")
    parser.add_argument("--idle-shutdown-min", type=int, default=120, help="Auto-release keepalive after N idle minutes (0 disables)")
    parser.add_argument("--skip-provision", action="store_true", help="Reuse already running session")
    parser.add_argument("--stop", action="store_true", help="Stop session and release GPU")
    args = parser.parse_args()

    session_name = args.session.strip() or ("enhance-studio" if args.mode == "enhance-only" else "h3-studio")

    if args.stop:
        run(["colab", "stop", "-s", session_name], check=False)
        run(["colab", "sessions"], check=False)
        run(["colab", "usage"], check=False)
        return

    if not args.skip_provision:
        try:
            provision_gpu(
                session_name,
                args.gpu,
                args.mode,
                strict_gpu=args.strict_gpu,
                retry_rounds=args.retry_rounds,
                quant=args.quant,
            )
        except TooManyAssignmentsQuotaError as e:
            print(f"[launcher] Exiting with code 42 (TooManyAssignmentsError): {e}", flush=True)
            sys.exit(42)
        install_deps(session_name, args.mode)
    else:
        # Ensure any previous keepalive cell on the reused kernel is cleared before running exec
        run(["colab", "restart-kernel", "-s", session_name], check=False)
        time.sleep(5)

    if args.mount_drive or (args.mode == "full" and args.model_source == "drive"):
        mount_google_drive_safe(session_name, timeout_sec=90)

    upload_studio_files(session_name)

    argv_items = [
        "/content/studio/bootstrap_colab.py",
        "--mode", args.mode,
        "--quant", args.quant,
        "--model-source", args.model_source,
        "--slot", args.slot,
        "--preload-family", args.preload_family,
        "--idle-shutdown-min", str(args.idle_shutdown_min),
    ]
    if args.no_preload:
        argv_items.append("--no-preload")
    if args.no_prefetch_ref:
        argv_items.append("--no-prefetch-ref")
    if args.token:
        argv_items += ["--token", args.token]
    if args.admin_secret:
        argv_items += ["--admin-secret", args.admin_secret]
    if args.portal_url:
        argv_items += ["--portal-url", args.portal_url]
    if args.portal_secret:
        argv_items += ["--portal-secret", args.portal_secret]
    if args.node_id:
        argv_items += ["--node-id", args.node_id]
    if args.standby:
        argv_items.append("--standby")
    if args.daemon_in_vm:
        # Start bootstrap_colab.py as a detached Linux daemon inside the Colab VM so transient
        # Windows WebSocket hiccups never interrupt FastAPI, cloudflared, or 20s portal heartbeats.
        daemon_cmd = f"""
import re, subprocess, sys, time
from pathlib import Path
subprocess.run("pkill -f 'bootstrap_colab.py' || true", shell=True)
time.sleep(1)
log_p = Path('/content/h3_bootstrap.log')
fh = open(log_p, 'w', encoding='utf-8')
cmd = [sys.executable, '-u'] + {argv_items!r}
subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
for _ in range(90):
    time.sleep(1)
    txt = log_p.read_text(encoding='utf-8', errors='replace')
    if 'STUDIO_URL=' in txt and '========================================' in txt:
        print(txt, flush=True)
        break
else:
    print(log_p.read_text(encoding='utf-8', errors='replace'), flush=True)
    raise SystemExit(1)
"""
        exec_with_retry(session_name, daemon_cmd, timeout="120", retries=4, wall_timeout=180)
    else:
        bootstrap_cmd = (
            f"import runpy, sys; sys.argv = {argv_items!r}; "
            "runpy.run_path('/content/studio/bootstrap_colab.py', run_name='__main__')"
        )
        exec_with_retry(session_name, bootstrap_cmd, timeout="0", retries=5, wall_timeout=None)


if __name__ == "__main__":
    main()
