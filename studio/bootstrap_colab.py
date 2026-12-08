"""Run inside a Colab GPU VM to start & supervise MiniMax-H3 FastAPI Studio + Cloudflare Quick Tunnel.

Features:
- Keeps the Colab Jupyter kernel actively running (preventing ~25m idle-kernel reclamation).
- Auto-restarts `cloudflared` if the tunnel drops and immediately re-registers the new URL with the
  permanent Aliyun portal (`--portal-url https://minimaxh3.battlesc2.top`).
- Supports Blue-Green 20-hour zero-downtime rolling handover via `--node-id`, `--admin-secret`, and
  `--standby` (so a newly warming Green node does not take live traffic until migration completes).
"""

import argparse
import json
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


def start_tunnel(cf_bin: str, port: int, protocol: str = "http2") -> tuple[subprocess.Popen, str]:
    cf_log = open("/content/h3_studio_tunnel.log", "w", encoding="utf-8")
    cmd = [cf_bin, "tunnel", "--no-autoupdate"]
    if protocol and protocol != "auto":
        cmd += ["--protocol", protocol]
    cmd += ["--url", f"http://127.0.0.1:{port}"]
    proc = subprocess.Popen(
        cmd,
        stdout=cf_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    tunnel_url = None
    for _ in range(45):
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


def fetch_local_health(port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3) as r:
            if r.status == 200:
                return json.loads(r.read().decode("utf-8"))
    except Exception:
        pass
    return {}


def send_portal_heartbeat(
    portal_url: str,
    portal_secret: str,
    *,
    slot: str = "slot-a",
    preferred_family: str = "fl2va",
    quant_mode: str = "fp8",
    node_id: str,
    direct_url: str,
    token: str,
    studio_mode: str,
    standby: bool,
    health: dict,
) -> dict:
    if not portal_url:
        return {}
    payload = {
        "slot": slot,
        "preferred_family": preferred_family,
        "quant_mode": health.get("quant_mode", quant_mode),
        "node_id": node_id,
        "direct_url": direct_url,
        "token": token,
        "studio_mode": studio_mode,
        "standby": standby,
        "model_state": health.get("model_state", "loading"),
        "loaded_family": health.get("loaded_family"),
        "running_jobs": health.get("running_jobs", 0),
        "queued_jobs": health.get("queued_jobs", 0),
        "queued_fl2va": health.get("queued_fl2va", 0),
        "queued_ref2va": health.get("queued_ref2va", 0),
        "queued_enhance": health.get("queued_enhance", 0),
        "est_wait_sec": health.get("est_wait_sec"),
        "draining": health.get("draining", False),
        "uptime_sec": health.get("uptime_sec", 0),
    }
    url = portal_url.rstrip("/") + "/internal/heartbeat"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Portal-Secret": portal_secret,
            "User-Agent": "MiniMax-H3-Colab-Agent/2.2",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read().decode("utf-8", errors="replace")
            if r.status == 200:
                try:
                    return json.loads(raw)
                except Exception:
                    return {"ok": True}
            return {}
    except Exception as e:
        print(f"[portal] heartbeat warning ({url}): {e}", flush=True)
        return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--mode", choices=["full", "enhance-only"], default="full")
    parser.add_argument("--quant", choices=["bf16", "fp8"], default="fp8")
    parser.add_argument("--model-source", choices=["hf", "drive", "auto"], default="hf")
    parser.add_argument("--token", default="")
    parser.add_argument("--admin-secret", default="")
    parser.add_argument("--portal-url", default="")
    parser.add_argument("--portal-secret", default="")
    parser.add_argument("--node-id", default="")
    parser.add_argument("--slot", default="slot-a", help="Cluster GPU slot name (slot-a | slot-b)")
    parser.add_argument("--preload-family", default="fl2va", choices=["fl2va", "ref2va"], help="Primary model family to preload on boot")
    parser.add_argument("--standby", action="store_true", help="Register as standby node until promoted")
    parser.add_argument("--tunnel-protocol", default="http2", choices=["http2", "quic", "auto"], help="cloudflared transport protocol (http2 avoids Colab UDP 416KiB QUIC stalls)")
    parser.add_argument("--attach-server", action="store_true", help="Attach to already-running local FastAPI server without restarting it (zero-downtime tunnel swap)")
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--no-prefetch-ref", action="store_true")
    parser.add_argument("--detach", action="store_true", help="Exit immediately instead of keeping kernel alive")
    parser.add_argument(
        "--idle-shutdown-min",
        type=int,
        default=120,
        help="Auto-exit keepalive loop after N minutes with 0 server log activity (0 disables)",
    )
    args = parser.parse_args()

    token = args.token.strip() or secrets.token_urlsafe(24)
    admin_secret = args.admin_secret.strip() or token
    portal_url = args.portal_url.strip().rstrip("/")
    portal_secret = args.portal_secret.strip() or admin_secret
    slot_name = (args.slot or "slot-a").strip().lower() or "slot-a"
    preload_family = (args.preload_family or ("ref2va" if slot_name == "slot-b" else "fl2va")).strip().lower()
    node_id = args.node_id.strip() or f"g4-{secrets.token_hex(3)}"

    server_log_path = Path("/content/h3_studio_server.log")
    server_proc = None
    if args.attach_server:
        print(f"[bootstrap] Attaching to already-running FastAPI server on port {args.port} (slot={slot_name}, tunnel_protocol={args.tunnel_protocol})...", flush=True)
        subprocess.run("pkill -f '/tmp/cloudflared' || true", shell=True)
        time.sleep(1)
    else:
        kill_existing()

        server_log = open(server_log_path, "w", encoding="utf-8")
        cmd = [
            sys.executable, "-u", "/content/studio/server.py",
            "--host", "0.0.0.0",
            "--port", str(args.port),
            "--token", token,
            "--admin-secret", admin_secret,
            "--node-id", node_id,
            "--slot", slot_name,
            "--preload-family", preload_family,
            "--mode", args.mode,
            "--quant", args.quant,
            "--model-source", args.model_source,
        ]
        if portal_url:
            cmd += ["--portal-url", portal_url]
        if args.no_preload:
            cmd.append("--no-preload")
        if args.no_prefetch_ref:
            cmd.append("--no-prefetch-ref")

        server_env = os.environ.copy()
        server_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        print(
            f"[bootstrap] Starting FastAPI server on port {args.port} "
            f"(slot={slot_name}, preload={preload_family}, node={node_id}, mode={args.mode}, quant={args.quant}, standby={args.standby}, model_source={args.model_source})...",
            flush=True,
        )
        server_proc = subprocess.Popen(
            cmd, stdout=server_log, stderr=subprocess.STDOUT, env=server_env, start_new_session=True
        )

    health = {}
    for _ in range(45):
        time.sleep(1)
        health = fetch_local_health(args.port)
        if health.get("ok"):
            break
    if not health.get("ok"):
        print("[bootstrap] ERROR: FastAPI server failed to start! Server log:", flush=True)
        if server_log_path.exists():
            print(server_log_path.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
        sys.exit(1)

    print("[bootstrap] FastAPI health OK!", flush=True)

    cf_bin = ensure_cloudflared()
    cf_proc, tunnel_url = start_tunnel(cf_bin, args.port, protocol=args.tunnel_protocol)

    is_standby = bool(args.standby)
    # CRITICAL v1-portal safety guard: non-primary slots (e.g. slot-b) send standby=True until the portal
    # confirms `cluster_v2: True`, so a v1 single-slot portal's live slot-a is NEVER overwritten!
    v2_confirmed = slot_name == "slot-a"
    heartbeat_paused_migrated = False
    if portal_url:
        effective_standby = True if (not v2_confirmed) else is_standby
        hb_res = send_portal_heartbeat(
            portal_url,
            portal_secret,
            slot=slot_name,
            preferred_family=preload_family,
            quant_mode=args.quant,
            node_id=node_id,
            direct_url=tunnel_url,
            token=token,
            studio_mode=args.mode,
            standby=effective_standby,
            health=health,
        )
        ok = bool(hb_res.get("ok"))
        if hb_res.get("cluster_v2"):
            v2_confirmed = True
            if effective_standby and not is_standby:
                # Immediately re-send with active registration now that cluster_v2 is confirmed!
                hb_res = send_portal_heartbeat(
                    portal_url,
                    portal_secret,
                    slot=slot_name,
                    preferred_family=preload_family,
                    quant_mode=args.quant,
                    node_id=node_id,
                    direct_url=tunnel_url,
                    token=token,
                    studio_mode=args.mode,
                    standby=False,
                    health=health,
                )
        if hb_res.get("role") == "active" and is_standby:
            is_standby = False
        print(
            f"[portal] Initial registration to {portal_url} "
            f"(slot={slot_name}, preload={preload_family}, standby={effective_standby}, v2={v2_confirmed}): ok={ok}",
            flush=True,
        )

    print("========================================", flush=True)
    print(f"STUDIO_SLOT={slot_name}", flush=True)
    print(f"STUDIO_PRELOAD_FAMILY={preload_family}", flush=True)
    print(f"STUDIO_NODE_ID={node_id}", flush=True)
    print(f"STUDIO_MODE={args.mode}", flush=True)
    print(f"STUDIO_URL={tunnel_url}", flush=True)
    print(f"STUDIO_TOKEN={token}", flush=True)
    print(f"STUDIO_LOGIN_URL={tunnel_url}/?token={token}", flush=True)
    print(f"STUDIO_DOCS_URL={tunnel_url}/docs", flush=True)
    if portal_url:
        print(f"STUDIO_PORTAL_URL={portal_url}", flush=True)
        print(f"STUDIO_PORTAL_LOGIN_URL={portal_url}/?token={token}", flush=True)
    if args.mode == "full":
        print(f"H3_NATIVE_API={tunnel_url}/v1/video_generation", flush=True)
    print(f"ENHANCE_API={tunnel_url}/v1/enhance/tasks", flush=True)
    print("========================================", flush=True)

    if args.detach:
        return

    print(
        f"[keepalive] Supervising FastAPI + Cloudflare Tunnel "
        f"(node={node_id}, auto-idle cutoff: {args.idle_shutdown_min}m, portal={portal_url or 'none'})...",
        flush=True,
    )
    last_log_mtime = server_log_path.stat().st_mtime if server_log_path.exists() else time.time()
    heartbeat_n = 0
    while True:
        time.sleep(20)
        heartbeat_n += 1

        if server_proc is not None and server_proc.poll() is not None:
            print(f"[keepalive] FastAPI server exited with code {server_proc.returncode}; stopping supervisor.", flush=True)
            break

        if cf_proc.poll() is not None:
            print("[keepalive] cloudflared exited unexpectedly, restarting tunnel...", flush=True)
            try:
                cf_proc, tunnel_url = start_tunnel(cf_bin, args.port, protocol=args.tunnel_protocol)
                print(f"STUDIO_URL={tunnel_url}", flush=True)
                print(f"STUDIO_LOGIN_URL={tunnel_url}/?token={token}", flush=True)
            except Exception as e:
                print(f"[keepalive] Tunnel restart failed: {e}", flush=True)

        health = fetch_local_health(args.port)
        if portal_url:
            if health.get("migrated_url"):
                if not heartbeat_paused_migrated:
                    heartbeat_paused_migrated = True
                    print(
                        f"[portal] Node {node_id} marked migrated -> {health.get('migrated_url')}; "
                        "stopping portal heartbeats so promoted successor is never overwritten.",
                        flush=True,
                    )
            elif not heartbeat_paused_migrated:
                effective_standby = True if (not v2_confirmed) else is_standby
                hb_res = send_portal_heartbeat(
                    portal_url,
                    portal_secret,
                    slot=slot_name,
                    preferred_family=preload_family,
                    quant_mode=args.quant,
                    node_id=node_id,
                    direct_url=tunnel_url,
                    token=token,
                    studio_mode=args.mode,
                    standby=effective_standby,
                    health=health,
                )
                if hb_res.get("cluster_v2") and not v2_confirmed:
                    v2_confirmed = True
                    print(f"[portal] Portal upgraded to cluster_v2! Unlocking active heartbeats for {slot_name}.", flush=True)
                role = hb_res.get("role")
                if role == "active" and is_standby and v2_confirmed:
                    is_standby = False
                    print(f"[portal] Node {node_id} ({slot_name}) promoted to ACTIVE by portal!", flush=True)
                elif role == "demoted":
                    heartbeat_paused_migrated = True
                    print(f"[portal] Portal marked {node_id} ({slot_name}) demoted; stopping portal heartbeats.", flush=True)

        if server_log_path.exists():
            cur_mtime = server_log_path.stat().st_mtime
            if cur_mtime > last_log_mtime:
                last_log_mtime = cur_mtime

        idle_min = (time.time() - last_log_mtime) / 60.0
        if args.idle_shutdown_min > 0 and idle_min >= args.idle_shutdown_min:
            print(f"[keepalive] No web/server activity for {idle_min:.1f}m >= {args.idle_shutdown_min}m; releasing keepalive.", flush=True)
            break

        if heartbeat_n % 6 == 0:  # Every 2 minutes print lightweight heartbeat
            print(
                f"[keepalive] Studio alive | node={node_id} | {tunnel_url} | "
                f"state={health.get('model_state','?')} | q={health.get('queued_jobs',0)} | idle={idle_min:.1f}m",
                flush=True,
            )


if __name__ == "__main__":
    main()
