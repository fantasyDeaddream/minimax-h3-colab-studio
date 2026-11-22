"""Run inside a Colab GPU VM to start & supervise MiniMax-H3 FastAPI Studio + Cloudflare Quick Tunnel.

By default (`--keepalive`, enabled unless `--detach` is passed), this script keeps the
Colab Jupyter kernel actively running (just like `gradio.launch()`), preventing Colab's
~25-minute idle-kernel reaper from recycling the VM while you are using the web UI.
It also auto-restarts `cloudflared` if the tunnel drops and cleanly exits if the server
receives zero activity for `--idle-shutdown-min` minutes (default: 120 min) to protect
your compute units.
"""

import argparse
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def ensure_cloudflared() -> str:
    bin_path = Path("/tmp/cloudflared")
    if bin_path.exists() and bin_path.stat().st_size > 1_000_000:
        return str(bin_path)
    print("[bootstrap] Downloading cloudflared binary...", flush=True)
    subprocess.check_call(
        "curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
        "-o /tmp/cloudflared && chmod +x /tmp/cloudflared",
        shell=True,
    )
    return str(bin_path)


def kill_existing():
    subprocess.run("pkill -f 'studio/server.py' || true", shell=True)
    subprocess.run("pkill -f '/tmp/cloudflared' || true", shell=True)
    time.sleep(1)


def start_tunnel(cf_bin: str, port: int) -> tuple[subprocess.Popen, str]:
    cf_log = open("/content/h3_studio_tunnel.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [cf_bin, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=cf_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    tunnel_url = None
    for _ in range(40):
        time.sleep(1)
        txt = Path("/content/h3_studio_tunnel.log").read_text(encoding="utf-8", errors="replace")
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", txt)
        if m:
            tunnel_url = m.group(0)
            break
    if not tunnel_url:
        raise RuntimeError(
            "cloudflared failed to allocate tunnel URL:\n"
            + Path("/content/h3_studio_tunnel.log").read_text(encoding="utf-8", errors="replace")
        )
    return proc, tunnel_url


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model-source", choices=["hf", "drive", "auto"], default="hf")
    parser.add_argument("--token", default="")
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--detach", action="store_true", help="Exit immediately instead of keeping kernel alive")
    parser.add_argument(
        "--idle-shutdown-min",
        type=int,
        default=120,
        help="Auto-exit keepalive loop after N minutes with 0 server log activity (0 disables)",
    )
    args = parser.parse_args()

    token = args.token.strip() or secrets.token_urlsafe(24)
    kill_existing()

    server_log_path = Path("/content/h3_studio_server.log")
    server_log = open(server_log_path, "w", encoding="utf-8")
    cmd = [
        sys.executable, "-u", "/content/studio/server.py",
        "--host", "0.0.0.0",
        "--port", str(args.port),
        "--token", token,
        "--model-source", args.model_source,
    ]
    if args.no_preload:
        cmd.append("--no-preload")

    print(f"[bootstrap] Starting FastAPI server on port {args.port} (model_source={args.model_source})...", flush=True)
    server_proc = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)

    ready = False
    for _ in range(45):
        time.sleep(1)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            pass
    if not ready:
        print("[bootstrap] ERROR: FastAPI server failed to start! Server log:", flush=True)
        print(server_log_path.read_text(encoding="utf-8", errors="replace"), flush=True)
        sys.exit(1)

    print("[bootstrap] FastAPI health OK!", flush=True)

    cf_bin = ensure_cloudflared()
    cf_proc, tunnel_url = start_tunnel(cf_bin, args.port)

    print("========================================", flush=True)
    print(f"STUDIO_URL={tunnel_url}", flush=True)
    print(f"STUDIO_TOKEN={token}", flush=True)
    print(f"STUDIO_LOGIN_URL={tunnel_url}/?token={token}", flush=True)
    print("========================================", flush=True)

    if args.detach:
        return

    # Keep the Colab Jupyter kernel actively running (just like gradio.launch()) so Colab
    # does not reclaim the VM for idle-kernel inactivity while you use the web UI.
    print(f"[keepalive] Supervising FastAPI + Cloudflare Tunnel (auto-idle cutoff: {args.idle_shutdown_min}m)...", flush=True)
    last_log_mtime = server_log_path.stat().st_mtime if server_log_path.exists() else time.time()
    heartbeat_n = 0
    while True:
        time.sleep(30)
        heartbeat_n += 1

        if server_proc.poll() is not None:
            print(f"[keepalive] FastAPI server exited with code {server_proc.returncode}; stopping supervisor.", flush=True)
            break

        if cf_proc.poll() is not None:
            print("[keepalive] cloudflared exited unexpectedly, restarting tunnel...", flush=True)
            try:
                cf_proc, tunnel_url = start_tunnel(cf_bin, args.port)
                print(f"STUDIO_URL={tunnel_url}", flush=True)
                print(f"STUDIO_LOGIN_URL={tunnel_url}/?token={token}", flush=True)
            except Exception as e:
                print(f"[keepalive] Tunnel restart failed: {e}", flush=True)

        if server_log_path.exists():
            cur_mtime = server_log_path.stat().st_mtime
            if cur_mtime > last_log_mtime:
                last_log_mtime = cur_mtime

        idle_min = (time.time() - last_log_mtime) / 60.0
        if args.idle_shutdown_min > 0 and idle_min >= args.idle_shutdown_min:
            print(f"[keepalive] No web/server activity for {idle_min:.1f}m >= {args.idle_shutdown_min}m; releasing keepalive.", flush=True)
            break

        if heartbeat_n % 4 == 0:  # Every 2 minutes print lightweight heartbeat
            print(f"[keepalive] Studio alive | {tunnel_url} | idle={idle_min:.1f}m", flush=True)


if __name__ == "__main__":
    main()
