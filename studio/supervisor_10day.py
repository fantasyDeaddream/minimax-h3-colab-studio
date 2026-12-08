"""10-Day Unattended Blue-Green Rolling Supervisor for MiniMax-H3 Colab G4 Studio.

Lifecycle:
  1. Launches active Slot A (`h3-studio-blue`) on Colab G4 (fallback H100/A100-HM) with
     `--idle-shutdown-min 0`, fixed `STUDIO_TOKEN`, and live registration to the zero-traffic
     Aliyun permanent portal (`https://minimaxh3.battlesc2.top`).
  2. Monitors node health every 30s. If an unexpected crash occurs before Hour 20, immediately
     respawns a replacement G4 and updates the portal.
  3. At Hour 20 (`--rotate-hours 20`), starts pre-warming Slot B (`h3-studio-green`) in parallel
     (`--standby`) while Slot A continues serving users uninterrupted.
  4. Once Slot B reaches `model_state == "ready"`:
     - Drains Slot A cleanly (waits for the 1 currently running GPU job to complete).
     - Migrates ALL user outputs, uploads, history, and queued jobs directly server-to-server
       (Slot A -> Slot B over GCP/Cloudflare, 0 Aliyun/local bandwidth).
     - Atomically promotes Slot B on `https://minimaxh3.battlesc2.top`.
     - Signals Slot A (`/internal/migrated`) so open user tabs auto-teleport to Slot B.
     - Waits 60s grace period, then releases Slot A (`colab stop`) to avoid double billing!
  5. Repeats seamlessly for `--days 10` (240 hours).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

STUDIO_DIR = Path(__file__).resolve().parent
LOG_DIR = STUDIO_DIR / "logs"
SECRETS_FILE = STUDIO_DIR / ".supervisor_secrets.json"
_ACTIVE_SLOT: str = "slot-a"


@dataclass
class NodeHandle:
    session_name: str
    node_id: str
    direct_url: str
    proc: Optional[subprocess.Popen]
    log_path: Optional[Path]
    started_at: float


def _log_file_path() -> Path:
    return LOG_DIR / ("supervisor_10day.log" if _ACTIVE_SLOT == "slot-a" else f"supervisor_{_ACTIVE_SLOT}.log")


def _pid_file_path() -> Path:
    return LOG_DIR / ("supervisor_10day.pid" if _ACTIVE_SLOT == "slot-a" else f"supervisor_{_ACTIVE_SLOT}.pid")


def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    tag = "supervisor" if _ACTIVE_SLOT == "slot-a" else f"supervisor:{_ACTIVE_SLOT}"
    line = f"[{tag} {ts}] {msg}"
    print(line, flush=True)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(_log_file_path(), "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def query_vm_uptime_hours(session_name: str, retries: int = 3) -> Optional[float]:
    """Query actual Linux VM /proc/uptime in hours (also resets Colab's idle-kernel timer)."""
    for attempt in range(1, max(1, retries) + 1):
        try:
            res = subprocess.run(
                ["colab", "exec", "-s", session_name, "--timeout", "20"],
                input="import pathlib; print('VM_UPTIME_SEC=' + pathlib.Path('/proc/uptime').read_text().split()[0])",
                text=True,
                capture_output=True,
                timeout=40,
                check=False,
            )
            m = re.search(r"VM_UPTIME_SEC=([0-9]+(?:\.[0-9]+)?)", (res.stdout or "") + "\n" + (res.stderr or ""))
            if m:
                return float(m.group(1)) / 3600.0
        except Exception as e:
            log(f"Warning: failed to query VM uptime for {session_name} (attempt {attempt}/{retries}): {e}")
        if attempt < retries:
            time.sleep(3)
    return None


def _state_file_path() -> Path:
    return LOG_DIR / ("supervisor_state.json" if _ACTIVE_SLOT == "slot-a" else f"supervisor_state_{_ACTIVE_SLOT}.json")


def _save_vm_boot_ts(node_id: str, session_name: str, boot_ts: float) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = {}
        sf = _state_file_path()
        if sf.exists():
            data = json.loads(sf.read_text(encoding="utf-8"))
        data[node_id] = {"session_name": session_name, "boot_ts": boot_ts, "updated_at": time.time()}
        sf.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


def _load_vm_boot_ts(node_id: str) -> Optional[float]:
    try:
        sf = _state_file_path()
        if sf.exists():
            data = json.loads(sf.read_text(encoding="utf-8"))
            rec = data.get(node_id)
            if isinstance(rec, dict) and isinstance(rec.get("boot_ts"), (int, float)):
                return float(rec["boot_ts"])
    except Exception:
        pass
    return None


def attach_existing_node(args, sec: dict[str, str]) -> Optional[tuple[NodeHandle, int, int]]:
    """Zero-downtime attach to an already-live studio node via the permanent portal.

    Returns `(NodeHandle, next_slot_idx, current_gen)` or `None` if no healthy live node is found.
    """
    if not args.portal_url:
        log("Cannot --attach-existing without --portal-url.")
        return None
    slot_name = getattr(args, "slot_name", "slot-a") or "slot-a"
    if slot_name != "slot-a":
        pc, pst = http_json(
            "GET",
            f"{args.portal_url.rstrip('/')}/api/portal/status?slot={slot_name}",
            timeout=15.0,
        )
        if pc != 200 or not pst.get("cluster_v2"):
            log(f"[v1-guard] Portal not upgraded to cluster_v2 yet; skipping --attach-existing for {slot_name} (never attach to slot-a).")
            return None
        if pst.get("slot") != slot_name or not pst.get("online") or not pst.get("direct_url"):
            log(f"Portal reports no active online node for {slot_name} to attach (online={pst.get('online')}).")
            return None
    else:
        pc, pst = http_json(
            "GET",
            f"{args.portal_url.rstrip('/')}/api/endpoint?slot={slot_name}",
            headers={"Authorization": f"Bearer {sec['token']}"},
            timeout=15.0,
        )
        if pc != 200 or not pst.get("online") or not pst.get("direct_url"):
            log(f"Portal reports no active online node to attach (HTTP {pc}, online={pst.get('online')}).")
            return None
        if pst.get("cluster_v2") and pst.get("slot") and pst.get("slot") != slot_name:
            log(f"Portal returned slot={pst.get('slot')} instead of {slot_name}; skipping attach.")
            return None

    direct_url = str(pst["direct_url"]).rstrip("/")
    hc, h = http_json("GET", f"{direct_url}/api/health", timeout=15.0)
    if hc != 200 or not h.get("ok"):
        log(f"Live node health check failed during attach (HTTP {hc}: {h}).")
        return None

    mstate = str(h.get("model_state") or "")
    if mstate not in ("ready", "loading"):
        log(f"Live node model_state={mstate!r} is not attachable; falling back to normal boot.")
        return None

    default_nid = "g4-blue-01" if slot_name == "slot-a" else f"g4-{slot_name.replace('-', '')}-blue-01"
    node_id = str(h.get("node_id") or pst.get("node_id") or default_nid)
    is_green = "green" in node_id.lower()
    session_name = args.green_session if is_green else args.blue_session
    next_slot_idx = 0 if is_green else 1
    m_gen = re.search(r"(\d+)$", node_id)
    current_gen = int(m_gen.group(1)) if m_gen else 1

    vm_age_h: Optional[float] = None
    if args.initial_age_hours >= 0:
        vm_age_h = float(args.initial_age_hours)
    else:
        vm_age_h = query_vm_uptime_hours(session_name, retries=3)
    if vm_age_h is None:
        saved_boot = _load_vm_boot_ts(node_id)
        if saved_boot is not None:
            vm_age_h = max(0.0, (time.time() - saved_boot) / 3600.0)
            log(f"VM /proc/uptime unavailable; restored persisted VM age {vm_age_h:.2f}h from supervisor_state.json.")
        else:
            vm_age_h = float(h.get("uptime_sec") or 0.0) / 3600.0
            log(f"VM /proc/uptime unavailable; falling back to server uptime {vm_age_h:.2f}h.")

    started_at = time.time() - vm_age_h * 3600.0
    _save_vm_boot_ts(node_id, session_name, started_at)
    rem_rot = max(0.0, args.rotate_hours - vm_age_h)
    log(
        f"ZERO-DOWNTIME ATTACH OK: node={node_id} session={session_name} url={direct_url} "
        f"model_state={mstate} quant={h.get('quant_mode')} running={h.get('running_jobs')} "
        f"vm_age={vm_age_h:.2f}h next_rotation_in={rem_rot:.2f}h"
    )
    handle = NodeHandle(
        session_name=session_name,
        node_id=node_id,
        direct_url=direct_url,
        proc=None,
        log_path=None,
        started_at=started_at,
    )
    return handle, next_slot_idx, current_gen


def http_json(
    method: str,
    url: str,
    payload: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"User-Agent": "MiniMax-H3-Supervisor/2.1"}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": raw}
    except Exception as e:
        return 0, {"error": str(e)}


def load_or_create_secrets(args) -> dict[str, str]:
    saved: dict[str, str] = {}
    if SECRETS_FILE.exists():
        try:
            saved = json.loads(SECRETS_FILE.read_text(encoding="utf-8"))
        except Exception:
            saved = {}
    token = (args.token or "").strip() or saved.get("token") or secrets.token_urlsafe(24)
    admin_secret = (args.admin_secret or "").strip() or saved.get("admin_secret") or secrets.token_urlsafe(24)
    portal_secret = (args.portal_secret or "").strip() or saved.get("portal_secret") or admin_secret
    out = {"token": token, "admin_secret": admin_secret, "portal_secret": portal_secret}
    SECRETS_FILE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def post_portal(portal_url: str, portal_secret: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    if not portal_url:
        return {"ok": False, "skipped": True}
    code, body = http_json(
        "POST",
        portal_url.rstrip("/") + path,
        payload=payload,
        headers={"X-Portal-Secret": portal_secret},
        timeout=15.0,
    )
    if code != 200:
        log(f"Portal POST {path} returned HTTP {code}: {body}")
    return body


def portal_supports_cluster_v2(portal_url: str) -> bool:
    if not portal_url:
        return False
    code, body = http_json("GET", portal_url.rstrip("/") + "/api/portal/status", timeout=10.0)
    return bool(code == 200 and body.get("cluster_v2") is True)


def post_portal_slot(args, sec: dict[str, str], path: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Slot-aware portal POST with strict v1-portal safety guard for non-primary slots."""
    if not args.portal_url:
        return {"ok": False, "skipped": True}
    slot_name = getattr(args, "slot_name", "slot-a") or "slot-a"
    pref_fam = getattr(args, "preload_family", "fl2va") or "fl2va"
    enriched = dict(payload)
    enriched.setdefault("slot", slot_name)
    enriched.setdefault("preferred_family", pref_fam)
    if slot_name != "slot-a" and not portal_supports_cluster_v2(args.portal_url):
        log(f"[v1-guard] Portal {args.portal_url} not upgraded to cluster_v2 yet; skipping {path} for {slot_name} so live slot-a is untouched.")
        return {"ok": False, "v1_guarded": True}
    return post_portal(args.portal_url, sec["portal_secret"], path, enriched)


def trigger_auto_rebalance(
    target_node: NodeHandle,
    source_slot: str,
    family: str,
    args,
    sec: dict[str, str],
) -> dict[str, Any]:
    """Pull queued jobs matching `family` (plus their uploaded assets) from `source_slot` onto `target_node`.

    Works even against a live v1 portal and an older source `server.py` (uses legacy cancel fallback),
    zero restart of `source_slot` required!
    """
    if not args.portal_url or not source_slot:
        return {"ok": False, "skipped": True}
    pc, pst = http_json(
        "GET",
        f"{args.portal_url.rstrip('/')}/api/portal/status?slot={source_slot}",
        timeout=15.0,
    )
    if pc != 200 or not pst.get("online") or not pst.get("direct_url"):
        log(f"[rebalance] Source slot '{source_slot}' not online on portal (HTTP {pc}); skipping auto-rebalance.")
        return {"ok": False, "reason": "source_offline"}
    src_url = str(pst["direct_url"]).rstrip("/")
    if src_url == target_node.direct_url.rstrip("/"):
        return {"ok": False, "reason": "same_node"}
    log(
        f"[rebalance] Offloading queued family='{family}' jobs from {source_slot} ({pst.get('node_id')}, {src_url}) "
        f"-> {target_node.node_id} ({target_node.direct_url})..."
    )
    code, res = 0, {}
    for attempt in range(1, 4):
        code, res = http_json(
            "POST",
            f"{target_node.direct_url}/internal/rebalance_from",
            payload={
                "source_url": src_url,
                "admin_secret": sec["admin_secret"],
                "source_token": sec["token"],
                "family": family,
                "max_jobs": 0,
            },
            headers={"X-Admin-Secret": sec["admin_secret"]},
            timeout=300.0,
        )
        if code == 200 and res.get("ok"):
            break
        log(f"[rebalance] Attempt {attempt}/3 returned HTTP {code}: {res}")
        if attempt < 3:
            time.sleep(5)
    if code == 200 and res.get("ok"):
        log(
            f"[rebalance] SUCCESS: moved={res.get('rebalanced_jobs', 0)} queued '{family}' jobs, "
            f"assets={res.get('assets_pulled', 0)}, skipped={res.get('skipped', 0)} "
            f"in {res.get('elapsed_sec', 0)}s."
        )
    else:
        log(f"[rebalance] Warning: /internal/rebalance_from returned HTTP {code}: {res}")
    return res


def perform_sibling_offload_rotation(old_node: NodeHandle, args, sec: dict[str, str]) -> bool:
    """Graceful single-slot rotation when single-account concurrency blocks spawning a 3rd VM.

    1. Drains `old_node` so its 1 running GPU job finishes cleanly (up to Hour 23.5).
    2. Offloads ALL remaining queued jobs + assets onto the live sibling GPU slot via `/internal/rebalance_from`.
    3. Clears ONLY this slot on the portal and stops `old_node` so the main loop immediately respawns a fresh G4
       while the sibling slot keeps the website 100% online.
    """
    admin_hdr = {"X-Admin-Secret": sec["admin_secret"]}
    sibling = getattr(args, "sibling_slot", "") or ("slot-a" if args.slot_name == "slot-b" else "slot-b")
    log(f"[sibling-rotate] Starting graceful single-account rotation for {old_node.node_id} (sibling={sibling})...")

    http_json(
        "POST",
        f"{old_node.direct_url}/internal/drain",
        payload={"draining": True, "reject_new": True},
        headers=admin_hdr,
    )
    old_age_sec = max(0.0, time.time() - old_node.started_at)
    max_wait = max(120.0, 23.5 * 3600.0 - old_age_sec)
    deadline = time.time() + min(float(args.drain_timeout_sec), max_wait)
    while time.time() < deadline:
        hc, h = http_json("GET", f"{old_node.direct_url}/api/health", timeout=15.0)
        if hc != 200 or int(h.get("running_jobs") or 0) == 0:
            break
        log(f"[sibling-rotate] Waiting for {h.get('running_jobs')} running job on {old_node.node_id} to complete...")
        time.sleep(10)

    # Offload any remaining queued jobs to the live sibling GPU slot
    if args.portal_url and sibling and sibling != args.slot_name:
        pc, pst = http_json("GET", f"{args.portal_url.rstrip('/')}/api/portal/status?slot={sibling}", timeout=15.0)
        if pc == 200 and pst.get("online") and pst.get("direct_url"):
            sib_url = str(pst["direct_url"]).rstrip("/")
            if sib_url != old_node.direct_url.rstrip("/"):
                log(f"[sibling-rotate] Offloading remaining queued jobs from {old_node.node_id} -> sibling {sibling} ({sib_url})...")
                rc_reb, res_reb = http_json(
                    "POST",
                    f"{sib_url}/internal/rebalance_from",
                    payload={
                        "source_url": old_node.direct_url,
                        "admin_secret": sec["admin_secret"],
                        "source_token": sec["token"],
                        "family": "any",
                        "max_jobs": 0,
                    },
                    headers=admin_hdr,
                    timeout=300.0,
                )
                log(f"[sibling-rotate] Sibling offload result (HTTP {rc_reb}): {res_reb}")

    post_portal_slot(
        args,
        sec,
        "/internal/status_note",
        {
            "phase": "rebuilding",
            "status_message": f"槽位 {args.slot_name} 满 23h 轮换中（另一张 G4 继续正常服务），约 10 分钟后恢复双卡...",
            "clear_active": True,
        },
    )
    stop_colab_session(old_node.session_name, old_node.proc)
    return True


def stop_colab_session(session_name: str, proc: Optional[subprocess.Popen] = None):
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    log(f"Releasing Colab session '{session_name}'...")
    try:
        subprocess.run(["colab", "stop", "-s", session_name], stdin=subprocess.DEVNULL, timeout=45, check=False)
    except subprocess.TimeoutExpired:
        log(f"Warning: colab stop -s {session_name} timed out after 45s.")


def ping_colab_kernel(session_name: str, label: str = "") -> tuple[int, Optional[float]]:
    """Send a lightweight `colab exec` keepalive ping and return `(returncode, vm_uptime_sec)`."""
    try:
        ping_res = subprocess.run(
            ["colab", "exec", "-s", session_name, "--timeout", "20"],
            input="import pathlib; print('VM_UPTIME_SEC=' + pathlib.Path('/proc/uptime').read_text().split()[0])",
            text=True,
            capture_output=True,
            timeout=35,
            check=False,
        )
        m_up = re.search(
            r"VM_UPTIME_SEC=([0-9]+(?:\.[0-9]+)?)",
            (ping_res.stdout or "") + "\n" + (ping_res.stderr or ""),
        )
        up_sec = float(m_up.group(1)) if m_up else None
        if label:
            up_str = f", vm_age={up_sec/3600:.2f}h" if up_sec is not None else ""
            log(f"Keepalive ping ({label}) -> {session_name} (rc={ping_res.returncode}{up_str})")
        return ping_res.returncode, up_sec
    except Exception as e:
        log(f"Keepalive ping warning ({label or session_name}): {e}")
        return -1, None


def sync_tunnel_url_from_vm(node: NodeHandle) -> Optional[str]:
    """Read latest trycloudflare URL from inside the Colab VM in case cloudflared restarted."""
    try:
        res = subprocess.run(
            ["colab", "exec", "-s", node.session_name, "--timeout", "20"],
            input=(
                "import pathlib, re; "
                "p = pathlib.Path('/content/h3_studio_tunnel.log'); "
                "ms = re.findall(r'https://[a-z0-9-]+\\.trycloudflare\\.com', p.read_text(errors='replace')) if p.exists() else []; "
                "print('TUNNEL_URL=' + (ms[-1] if ms else ''))"
            ),
            text=True,
            capture_output=True,
            timeout=35,
            check=False,
        )
        m = re.search(r"TUNNEL_URL=(https://[a-z0-9-]+\.trycloudflare\.com)", res.stdout or "")
        if m:
            return m.group(1)
    except Exception as e:
        log(f"Warning: failed to read tunnel URL from {node.session_name}: {e}")
    return None


def check_vm_local_fastapi_alive(session_name: str) -> bool:
    """Check directly inside the Colab VM whether FastAPI on 127.0.0.1:7860 is still alive."""
    try:
        res = subprocess.run(
            ["colab", "exec", "-s", session_name, "--timeout", "20"],
            input=(
                "import urllib.request, json; "
                "d = json.loads(urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=5).read().decode()); "
                "print('LOCAL_API_OK=' + ('1' if d.get('ok') else '0'))"
            ),
            text=True,
            capture_output=True,
            timeout=35,
            check=False,
        )
        return "LOCAL_API_OK=1" in (res.stdout or "")
    except Exception:
        return False


def confirm_node_truly_dead(
    active: NodeHandle,
    portal_url: str,
    portal_code: int,
    portal_status: dict[str, Any],
) -> tuple[bool, str]:
    """3-Way Quorum Death Verification: NEVER kill a healthy G4 due to a local Windows/VPN/Cloudflare hiccup!

    Returns `(is_truly_dead, reason)`.
    """
    # 1. Independent Aliyun ECS Portal vantage point
    if portal_url:
        if portal_code == 0:
            return False, "local network/VPN outage (both Cloudflare and Aliyun Portal unreachable from this PC)"
        if portal_code == 200 and portal_status.get("node_id") == active.node_id:
            hb_age = portal_status.get("heartbeat_age_sec")
            probe_ok = bool(portal_status.get("probe_ok"))
            hb_fresh = isinstance(hb_age, (int, float)) and hb_age < 120.0
            if portal_status.get("online") and (probe_ok or hb_fresh):
                return (
                    False,
                    f"Aliyun Portal confirms {active.node_id} is ALIVE (probe_ok={probe_ok}, heartbeat_age={hb_age}s); ignoring local PC network blip",
                )

    # 2. Direct Colab VM verification + rotated tunnel URL sync
    rc_vm, up_sec = ping_colab_kernel(active.session_name, label=f"death-verify:{active.node_id}")
    if rc_vm == 0:
        if up_sec is not None:
            active.started_at = time.time() - up_sec
        new_url = sync_tunnel_url_from_vm(active)
        if new_url and new_url != active.direct_url:
            log(f"[quorum] Synced rotated tunnel URL from VM for {active.node_id}: {new_url}")
            active.direct_url = new_url
            return False, f"Colab VM alive and rotated tunnel URL synced ({new_url})"
        if check_vm_local_fastapi_alive(active.session_name):
            return False, "Colab VM + in-VM FastAPI (127.0.0.1:7860) are ALIVE; only Cloudflare tunnel/route is transient"

    # 3. Confirmed dead across local probe, independent Aliyun Portal, and direct Colab VM check
    return True, f"confirmed dead across local probe, Aliyun Portal (http={portal_code}, online={portal_status.get('online')}), and Colab VM (rc={rc_vm})"


def verify_node_alive_and_ready(node: NodeHandle, require_ready: bool = True) -> bool:
    """Strictly verify a node's FastAPI health endpoint (and auto-sync rotated tunnel URL if needed)."""
    for attempt in range(3):
        code, h = http_json("GET", f"{node.direct_url}/api/health", timeout=15.0)
        if code == 200 and h.get("ok"):
            if not require_ready or h.get("model_state") == "ready":
                return True
            log(f"[health-gate] {node.node_id} reachable but model_state={h.get('model_state')!r} (attempt {attempt+1}/3)")
        else:
            log(f"[health-gate] {node.node_id} health check failed HTTP {code} (attempt {attempt+1}/3): {h}")
            if attempt == 0:
                new_url = sync_tunnel_url_from_vm(node)
                if new_url and new_url != node.direct_url:
                    log(f"[health-gate] Synced rotated tunnel URL for {node.node_id}: {new_url}")
                    node.direct_url = new_url
                    continue
        time.sleep(4)
    return False


def spawn_and_wait_ready(
    *,
    session_name: str,
    node_id: str,
    standby: bool,
    args,
    sec: dict[str, str],
    wait_model_ready_sec: int = 1800,
    skip_provision: bool = False,
    strict_gpu: bool = False,
    retry_rounds_override: Optional[int] = None,
) -> Optional[NodeHandle]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{node_id}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    rounds = int(retry_rounds_override) if retry_rounds_override is not None else int(args.retry_rounds)

    cmd = [
        sys.executable, "-u", str(STUDIO_DIR / "launch_colab_studio.py"),
        "--mode", args.mode,
        "--quant", args.quant,
        "--session", session_name,
        "--gpu", args.gpu,
        "--retry-rounds", str(rounds),
        "--model-source", args.model_source,
        "--idle-shutdown-min", "0",
        "--token", sec["token"],
        "--admin-secret", sec["admin_secret"],
        "--node-id", node_id,
        "--slot", getattr(args, "slot_name", "slot-a"),
        "--preload-family", getattr(args, "preload_family", "fl2va"),
        "--daemon-in-vm",
    ]
    spawn_and_wait_ready.last_rc = 0  # type: ignore[attr-defined]
    if strict_gpu:
        cmd.append("--strict-gpu")
    if skip_provision:
        cmd.append("--skip-provision")
    if args.portal_url:
        cmd += ["--portal-url", args.portal_url, "--portal-secret", sec["portal_secret"]]
    if standby:
        cmd.append("--standby")
    if not getattr(args, "no_mount_drive", False):
        cmd.append("--mount-drive")
    if args.no_prefetch_ref:
        cmd.append("--no-prefetch-ref")

    log(f"Spawning {node_id} (session={session_name}, standby={standby}, strict_gpu={strict_gpu}, rounds={rounds}, daemon_in_vm=True) -> log: {log_path}")
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log_fh, stderr=subprocess.STDOUT)

    # Phase 1: wait for launcher (--daemon-in-vm) to finish and emit STUDIO_URL
    direct_url = None
    t0 = time.time()
    url_deadline = t0 + max(1800, rounds * 240)
    while time.time() < url_deadline:
        rc = proc.poll()
        try:
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            matches = re.findall(r"STUDIO_URL=(https://[a-z0-9-]+\.trycloudflare\.com)", txt)
            if matches:
                direct_url = matches[-1]
                if rc is not None:
                    break
        except Exception:
            pass
        if rc is not None:
            spawn_and_wait_ready.last_rc = rc  # type: ignore[attr-defined]
            if rc != 0 or not direct_url:
                log(f"Launcher for {node_id} exited with code {rc} (see {log_path})")
                log_fh.close()
                return None
            break
        time.sleep(4)
    log_fh.close()

    if not direct_url:
        log(f"Timed out waiting for STUDIO_URL on {node_id}; cleaning up...")
        stop_colab_session(session_name, proc)
        return None

    started_at = time.time()
    if skip_provision:
        vm_age_h = query_vm_uptime_hours(session_name)
        if vm_age_h is not None:
            started_at = time.time() - vm_age_h * 3600.0
            log(f"{node_id} reused existing VM with true uptime {vm_age_h:.2f}h.")
    _save_vm_boot_ts(node_id, session_name, started_at)
    log(f"{node_id} in-VM daemon online: {direct_url} (waiting for model_state == 'ready'...)")

    # Phase 2: wait for model_state == "ready" (with continuous 6-min kernel keepalive!)
    ready_deadline = time.time() + wait_model_ready_sec
    last_phase2_ping = time.time()
    while time.time() < ready_deadline:
        # Prevent Colab's ~25m idle-kernel reaper from killing the newly spawned VM during long model downloads!
        if time.time() - last_phase2_ping >= 360.0:
            last_phase2_ping = time.time()
            ping_colab_kernel(session_name, label=f"preload:{node_id}")
        code, h = http_json("GET", f"{direct_url}/api/health", timeout=15.0)
        if code == 200 and h.get("ok"):
            mstate = h.get("model_state")
            if mstate == "ready":
                # Refresh keepalive immediately on ready before handing off to drain phase!
                ping_colab_kernel(session_name, label=f"ready:{node_id}")
                log(f"{node_id} is READY! (loaded_family={h.get('loaded_family')}, boot={time.time()-t0:.0f}s)")
                return NodeHandle(
                    session_name=session_name,
                    node_id=node_id,
                    direct_url=direct_url,
                    proc=proc,
                    log_path=log_path,
                    started_at=started_at,
                )
            if mstate == "error":
                log(f"{node_id} reported model_state=error; aborting standby!")
                stop_colab_session(session_name, proc)
                return None
        time.sleep(12)

    log(f"Timed out waiting for {node_id} model preload; cleaning up...")
    stop_colab_session(session_name, proc)
    return None


def mirror_unbacked_outputs_locally(node: NodeHandle, sec: dict[str, str]) -> int:
    """Zero-auth disaster fallback: if a live node does NOT have Google Drive mounted,
    mirror any completed videos not yet backed up to Drive into `studio/backups/<owner>/` on local disk.
    Uses ZERO bandwidth whenever Google Drive IS mounted and backing up videos!
    """
    code, res = http_json(
        "GET",
        f"{node.direct_url}/internal/completed_outputs",
        headers={"X-Admin-Secret": sec["admin_secret"]},
        timeout=20.0,
    )
    if code != 200 or not res.get("ok"):
        return 0
    if res.get("drive_mounted"):
        return 0
    items = res.get("items") or []
    if not items:
        return 0
    backup_root = STUDIO_DIR / "backups"
    mirrored = 0
    for it in items:
        if it.get("saved_to_drive"):
            continue
        jid = it.get("job_id")
        fname = Path(str(it.get("filename") or f"{jid}.mp4")).name
        expected_sz = int(it.get("size_bytes") or 0)
        owner = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", str(it.get("owner") or "default")).strip("_") or "default"
        dst_dir = backup_root / owner
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / fname
        if dst.is_file() and expected_sz > 0 and dst.stat().st_size == expected_sz:
            continue
        try:
            req = urllib.request.Request(
                f"{node.direct_url}/internal/output_file/{jid}",
                headers={"X-Admin-Secret": sec["admin_secret"], "User-Agent": "MiniMax-H3-Supervisor/2.1"},
            )
            tmp = dst.with_name(fname + ".tmp")
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp, dst)
            mirrored += 1
            log(f"[local-fallback-backup] Mirrored {jid} ({dst.stat().st_size/(1024**2):.2f} MB) -> {dst}")
        except Exception as e:
            log(f"[local-fallback-backup] warning on {jid}: {e}")
    return mirrored


def perform_blue_green_handover(
    old_node: NodeHandle,
    new_node: NodeHandle,
    args,
    sec: dict[str, str],
) -> bool:
    """Drain old node -> verify standby alive -> direct Blue->Green migration -> promote portal -> release old.

    CRITICAL SAFETY INVARIANTS:
      1. Continuously pings `new_node.session_name` every 5 min during drain so Colab NEVER idle-reaps standby!
      2. Strictly verifies `new_node` is ALIVE & READY right before freezing/migrating/promoting; if `new_node`
         died, ABORTS handover, UN-DRAINS `old_node` immediately, releases dead `new_node`, and returns False!
    """
    admin_hdr = {"X-Admin-Secret": sec["admin_secret"]}

    def _abort_and_undrain(reason: str) -> bool:
        log(f"[handover] ABORTING CUTOVER ({reason})! Restoring {old_node.node_id} to live service & releasing dead {new_node.node_id}...")
        http_json(
            "POST",
            f"{old_node.direct_url}/internal/drain",
            payload={"draining": False, "reject_new": False},
            headers=admin_hdr,
        )
        stop_colab_session(new_node.session_name, new_node.proc)
        return False

    # 0. Pre-drain sanity ping & check on standby
    ping_colab_kernel(new_node.session_name, label=f"standby-pre-drain:{new_node.node_id}")
    if not verify_node_alive_and_ready(new_node, require_ready=True):
        return _abort_and_undrain(f"standby {new_node.node_id} failed pre-drain health check")

    # 1. Start draining old node (finish 1 in-flight GPU job, hold queued jobs for migration)
    log(f"[handover] Step 1/5 Draining {old_node.node_id}...")
    code, res = http_json(
        "POST",
        f"{old_node.direct_url}/internal/drain",
        payload={"draining": True, "reject_new": False},
        headers=admin_hdr,
    )
    log(f"[handover] Drain response ({code}): {res}")

    # Dynamically cap drain timeout so we never run past Hour 23.5 of old_node's 24h Colab limit
    old_age_sec = max(0.0, time.time() - old_node.started_at)
    max_safe_wait = max(120.0, 23.5 * 3600.0 - old_age_sec)
    effective_drain_sec = min(float(args.drain_timeout_sec), max_safe_wait)
    drain_deadline = time.time() + effective_drain_sec
    last_standby_ping = time.time()
    old_node_alive = True

    while time.time() < drain_deadline:
        # Keep BOTH standby and active alive during long 15s ref2va drain waits!
        if time.time() - last_standby_ping >= 300.0:
            last_standby_ping = time.time()
            rc_sb, _ = ping_colab_kernel(new_node.session_name, label=f"standby-drain:{new_node.node_id}")
            if rc_sb != 0 and not verify_node_alive_and_ready(new_node, require_ready=True):
                return _abort_and_undrain(f"standby {new_node.node_id} died mid-drain")

        hc, h = http_json("GET", f"{old_node.direct_url}/api/health", timeout=15.0)
        if hc != 200:
            log(f"[handover] Old node health check failed ({hc}); proceeding directly to cutover.")
            old_node_alive = False
            break
        running = int(h.get("running_jobs") or 0)
        if running == 0:
            log(f"[handover] {old_node.node_id} finished all in-flight GPU jobs (queued={h.get('queued_jobs', 0)}).")
            break
        log(f"[handover] Waiting for {running} in-flight GPU job on {old_node.node_id} to complete...")
        time.sleep(10)

    # HARD PRE-CUTOVER HEALTH GATE: confirm standby is 100% alive BEFORE freezing/migrating/releasing old_node!
    ping_colab_kernel(new_node.session_name, label=f"standby-pre-cutover:{new_node.node_id}")
    if not verify_node_alive_and_ready(new_node, require_ready=True):
        return _abort_and_undrain(f"standby {new_node.node_id} unreachable before cutover")

    # 2. Freeze new submissions on old node during atomic bundle transfer (~5s)
    if old_node_alive:
        http_json(
            "POST",
            f"{old_node.direct_url}/internal/drain",
            payload={"draining": True, "reject_new": True},
            headers=admin_hdr,
        )

    # 3. Direct Blue -> Green state + uploads + outputs + queued jobs migration (ASYNC + polled, zero 524!)
    if old_node_alive:
        log(f"[handover] Step 2/5 Migrating state/videos/queue directly {old_node.node_id} -> {new_node.node_id} (async)...")
        ic, ires = http_json(
            "POST",
            f"{new_node.direct_url}/internal/import_from",
            payload={
                "source_url": old_node.direct_url,
                "admin_secret": sec["admin_secret"],
                "async_mode": True,
            },
            headers=admin_hdr,
            timeout=90.0,
        )
        if ic == 200 and (ires.get("started") or ires.get("already_running")):
            imp_deadline = time.time() + 900.0
            last_imp_ping = time.time()
            last_imp_log = 0.0
            imp_done = False
            while time.time() < imp_deadline:
                if time.time() - last_imp_ping >= 240.0:
                    last_imp_ping = time.time()
                    ping_colab_kernel(new_node.session_name, label=f"import-new:{new_node.node_id}")
                    ping_colab_kernel(old_node.session_name, label=f"import-old:{old_node.node_id}")
                sc, st = http_json(
                    "GET",
                    f"{new_node.direct_url}/internal/import_status",
                    headers=admin_hdr,
                    timeout=20.0,
                )
                if sc == 200 and st.get("ok"):
                    istate = st.get("state")
                    if istate == "done":
                        log(
                            f"[handover] Migration OK ({st.get('mode', '?')}): "
                            f"{st.get('bytes', 0)/(1024**2):.1f} MB in {st.get('elapsed_sec')}s "
                            f"(files={st.get('files_done')}/{st.get('files_total')}, drive_hits={st.get('drive_hits', 0)}, "
                            f"failed={st.get('failed_files', 0)}, jobs={st.get('imported_jobs')}, "
                            f"requeued={st.get('requeued_jobs')}, assets={st.get('imported_assets')})"
                        )
                        imp_done = True
                        break
                    if istate == "error":
                        log(f"[handover] WARNING: Async migration reported error: {st.get('error')}")
                        imp_done = True
                        break
                    if time.time() - last_imp_log >= 15.0:
                        last_imp_log = time.time()
                        log(
                            f"[handover] Migration in progress ({st.get('mode', '?')}): "
                            f"{st.get('files_done', 0)}/{st.get('files_total', 0)} files, "
                            f"{st.get('bytes', 0)/(1024**2):.1f} MB, elapsed={st.get('elapsed_sec', 0)}s..."
                        )
                time.sleep(5)
            if not imp_done:
                log(f"[handover] WARNING: Async migration timed out after 900s on {new_node.node_id}.")
            if not verify_node_alive_and_ready(new_node, require_ready=True):
                return _abort_and_undrain(f"standby {new_node.node_id} failed during async import")
        elif ic != 200 or not ires.get("ok"):
            log(f"[handover] WARNING: Direct migration returned HTTP {ic}: {ires}. Re-verifying {new_node.node_id} health...")
            if not verify_node_alive_and_ready(new_node, require_ready=True):
                return _abort_and_undrain(f"standby {new_node.node_id} failed during import_from (HTTP {ic})")
            log(f"[handover] {new_node.node_id} is confirmed healthy despite import warning; continuing cutover.")
        else:
            log(
                f"[handover] Migration OK: {ires.get('bytes', 0)/(1024**2):.1f} MB in {ires.get('elapsed_sec')}s "
                f"(jobs={ires.get('imported_jobs')}, requeued={ires.get('requeued_jobs')}, assets={ires.get('imported_assets')})"
            )

    # Final health verify on new_node before promoting & killing old_node
    if not verify_node_alive_and_ready(new_node, require_ready=True):
        return _abort_and_undrain(f"standby {new_node.node_id} failed final pre-promote gate")

    promote_payload = {
        "slot": getattr(args, "slot_name", "slot-a"),
        "preferred_family": getattr(args, "preload_family", "fl2va"),
        "node_id": new_node.node_id,
        "direct_url": new_node.direct_url,
        "token": sec["token"],
        "studio_mode": args.mode,
        "model_state": "ready",
    }

    # 4. FIRST signal old Blue migrated so its bootstrap immediately stops heartbeating AND tabs teleport!
    if old_node_alive:
        log(f"[handover] Step 3/5 Signaling migrated & auto-teleport on {old_node.node_id} -> {new_node.direct_url}...")
        http_json(
            "POST",
            f"{old_node.direct_url}/internal/migrated",
            payload={"new_url": new_node.direct_url, "portal_url": args.portal_url},
            headers=admin_hdr,
        )
        time.sleep(2)

    # 5. Atomically promote Green on permanent Aliyun portal
    log(f"[handover] Step 4/5 Promoting {new_node.node_id} on portal {args.portal_url or '(none)'}...")
    post_portal_slot(args, sec, "/internal/promote", promote_payload)

    log(f"[handover] Step 5/5 Grace period {args.grace_sec}s before releasing {old_node.session_name}...")
    time.sleep(max(5, args.grace_sec))
    stop_colab_session(old_node.session_name, old_node.proc)

    # 6. BELT & SUSPENDERS: Re-promote & strictly verify portal points to new_node AFTER old_node is dead!
    # Prevents any final in-flight heartbeat from outgoing Blue during the grace period from ever reverting the portal.
    if args.portal_url:
        slot_q = getattr(args, "slot_name", "slot-a")
        for attempt in range(1, 4):
            pr = post_portal_slot(args, sec, "/internal/promote", promote_payload)
            if pr.get("v1_guarded"):
                break
            time.sleep(2)
            pc, pst = http_json("GET", f"{args.portal_url.rstrip('/')}/api/portal/status?slot={slot_q}", timeout=15.0)
            if pc == 200 and pst.get("node_id") == new_node.node_id and pst.get("online"):
                log(
                    f"[handover] Portal verified LOCKED onto {new_node.node_id} ({slot_q}) "
                    f"({pst.get('direct_url')}, handovers={pst.get('handovers')})."
                )
                break
            log(f"[handover] Portal verification retry {attempt}/3 (got node_id={pst.get('node_id')}, online={pst.get('online')})...")
            time.sleep(3)

    log(f"[handover] COMPLETE! Active node is now {new_node.node_id} ({new_node.direct_url}).")
    return True


def _check_single_instance() -> None:
    """Prevent duplicate supervisor instances for the SAME slot from colliding on Blue-Green handovers."""
    pid_file = _pid_file_path()
    if not pid_file.exists():
        return
    try:
        old_pid = int(pid_file.read_text(encoding="utf-8").strip())
    except Exception:
        return
    if old_pid <= 0 or old_pid == os.getpid():
        return
    alive = False
    if os.name == "nt":
        try:
            r = subprocess.run(
                [
                    "powershell", "-NoProfile", "-Command",
                    f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={old_pid}' -ErrorAction SilentlyContinue; "
                    f"if ($p -and $p.CommandLine -like '*supervisor_10day.py*') {{ 'ALIVE' }}",
                ],
                capture_output=True, text=True, timeout=10, check=False,
            )
            alive = "ALIVE" in (r.stdout or "")
        except Exception:
            alive = False
    else:
        try:
            os.kill(old_pid, 0)
            alive = True
        except OSError:
            alive = False
    if alive:
        log(f"Another supervisor_10day.py instance for slot '{_ACTIVE_SLOT}' is already running (PID {old_pid}). Exiting cleanly.")
        sys.exit(0)


def main():
    global _ACTIVE_SLOT
    ap = argparse.ArgumentParser(description="10-Day Blue-Green Rolling Supervisor for MiniMax-H3 Colab G4 Studio")
    ap.add_argument("--slot-name", default="slot-a", help="Cluster GPU slot name (slot-a | slot-b)")
    ap.add_argument("--preload-family", default="", choices=["", "fl2va", "ref2va"], help="Primary model family to preload (default: fl2va for slot-a, ref2va for slot-b)")
    ap.add_argument("--auto-rebalance-from-slot", default="", help="After booting ready, automatically offload queued jobs from this sibling slot (e.g. slot-a)")
    ap.add_argument("--rebalance-family", default="ref2va", choices=["ref2va", "fl2va", "any"], help="Which queued job family to pull during auto-rebalance (default: ref2va)")
    ap.add_argument("--sibling-slot", default="", help="Sibling slot for graceful single-account offload rotation (default: slot-b for slot-a, slot-a for slot-b)")
    ap.add_argument("--days", type=float, default=10.0, help="Total continuous supervision duration in days (default: 10)")
    ap.add_argument("--rotate-hours", type=float, default=20.0, help="Pre-warm replacement G4 after N hours (default: 20)")
    ap.add_argument("--mode", choices=["full", "enhance-only"], default="full")
    ap.add_argument("--quant", choices=["bf16", "fp8"], default="fp8", help="Transformer precision: fp8 (default, OOM-proof) or bf16")
    ap.add_argument("--gpu", default="g4", choices=["auto", "g4", "h100", "a100", "l4"])
    ap.add_argument("--retry-rounds", type=int, default=30)
    ap.add_argument("--model-source", default="hf", choices=["hf", "drive", "auto"])
    ap.add_argument("--mount-drive", action="store_true", default=True, help="Auto-mount Google Drive on every G4 VM for automatic output backups (default: enabled)")
    ap.add_argument("--no-mount-drive", action="store_true", help="Disable automatic Google Drive mount")
    ap.add_argument("--no-prefetch-ref", action="store_true")
    ap.add_argument("--token", default="", help="Fixed Bearer STUDIO_TOKEN across all 10 days")
    ap.add_argument("--admin-secret", default="", help="Shared admin secret for Blue-Green migration")
    ap.add_argument("--portal-url", default="", help="Permanent portal URL, e.g. https://minimaxh3.battlesc2.top")
    ap.add_argument("--portal-secret", default="", help="X-Portal-Secret for Aliyun portal registration")
    ap.add_argument("--drain-timeout-sec", type=int, default=2400, help="Max wait for in-flight GPU job during handover (default: 2400s)")
    ap.add_argument("--grace-sec", type=int, default=60, help="Grace period after cutover before releasing old G4")
    ap.add_argument("--strict-gpu", action="store_true", help="Strictly allocate only --gpu without falling back to H100")
    ap.add_argument("--blue-session", default="")
    ap.add_argument("--green-session", default="")
    ap.add_argument("--reuse-existing", action="store_true", help="Reuse already provisioned blue session on first boot (restarts server.py)")
    ap.add_argument("--attach-existing", action="store_true", help="Zero-downtime attach to an already-live healthy node without restarting server.py")
    ap.add_argument("--initial-age-hours", type=float, default=-1.0, help="Override attached VM age in hours (-1 = auto-detect via /proc/uptime)")
    args = ap.parse_args()

    args.slot_name = (args.slot_name or "slot-a").strip().lower() or "slot-a"
    if not args.preload_family:
        args.preload_family = "ref2va" if args.slot_name == "slot-b" else "fl2va"
    if not args.sibling_slot:
        args.sibling_slot = "slot-a" if args.slot_name == "slot-b" else "slot-b"
    if not args.blue_session:
        args.blue_session = "h3-studio-blue" if args.slot_name == "slot-a" else f"h3-{args.slot_name.replace('-', '')}-blue"
    if not args.green_session:
        args.green_session = "h3-studio-green" if args.slot_name == "slot-a" else f"h3-{args.slot_name.replace('-', '')}-green"
    _ACTIVE_SLOT = args.slot_name

    def _make_node_id(color: str, gen_n: int) -> str:
        if args.slot_name == "slot-a":
            return f"g4-{color}-{gen_n:02d}"
        return f"g4-{args.slot_name.replace('-', '')}-{color}-{gen_n:02d}"

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _check_single_instance()
    _pid_file_path().write_text(str(os.getpid()), encoding="utf-8")
    reuse_first = bool(args.reuse_existing)

    sec = load_or_create_secrets(args)
    deadline = time.time() + args.days * 86400.0
    slots = [args.blue_session, args.green_session]
    slot_idx = 0
    gen = 0
    active: Optional[NodeHandle] = None
    active_lock = threading.Lock()
    stop_requested = False

    def _keepalive_thread_loop():
        """Dedicated background 8-min kernel keepalive + /proc/uptime sync thread.

        Runs independently of the main loop so active Blue is NEVER idle-reaped by Colab
        even when the main thread is blocked inside standby Green 503 retries for 30+ minutes!
        """
        last_ping = time.time()
        while not stop_requested and time.time() < deadline:
            time.sleep(10)
            if time.time() - last_ping < 480.0:
                continue
            with active_lock:
                cur = active
            if cur is None:
                continue
            last_ping = time.time()
            try:
                ping_res = subprocess.run(
                    ["colab", "exec", "-s", cur.session_name, "--timeout", "20"],
                    input="import pathlib; print('VM_UPTIME_SEC=' + pathlib.Path('/proc/uptime').read_text().split()[0])",
                    text=True,
                    capture_output=True,
                    timeout=35,
                    check=False,
                )
                m_up = re.search(
                    r"VM_UPTIME_SEC=([0-9]+(?:\.[0-9]+)?)",
                    (ping_res.stdout or "") + "\n" + (ping_res.stderr or ""),
                )
                if m_up:
                    real_up_sec = float(m_up.group(1))
                    cur.started_at = time.time() - real_up_sec
                    _save_vm_boot_ts(cur.node_id, cur.session_name, cur.started_at)
                cur_age_h = (time.time() - cur.started_at) / 3600.0
                log(
                    f"Keepalive ping -> {cur.session_name} (rc={ping_res.returncode}, "
                    f"vm_age={cur_age_h:.2f}h/{args.rotate_hours:.1f}h)"
                )
            except Exception as e:
                log(f"Keepalive ping warning for {cur.session_name}: {e}")

    threading.Thread(target=_keepalive_thread_loop, daemon=True, name="colab-keepalive").start()

    def _on_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        log("Termination signal received; exiting supervisor loop cleanly (leaving running GPU untouched unless --stop).")

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    log("============================================================")
    log(
        f"10-Day Blue-Green Supervisor Started | slot={args.slot_name} | preload={args.preload_family} | "
        f"sessions={args.blue_session}/{args.green_session} | target={args.days}d | rotate={args.rotate_hours}h"
    )
    if args.auto_rebalance_from_slot:
        log(f"Auto-Rebalance   : pull queued '{args.rebalance_family}' from '{args.auto_rebalance_from_slot}' on boot")
    log(f"Permanent Portal : {args.portal_url or '(disabled)'}")
    log(f"Fixed STUDIO_TOKEN: {sec['token']}")
    log(f"Secrets persisted : {SECRETS_FILE}")
    log("============================================================")

    if args.attach_existing:
        attached = attach_existing_node(args, sec)
        if attached is not None:
            active, slot_idx, gen = attached
            reuse_first = False

    while not stop_requested and time.time() < deadline:
        # 1. Cold boot or crash recovery
        if active is None:
            # Anti-duplicate guard: re-check portal before cold-booting so we never spawn a 2nd G4 over a live node!
            if args.portal_url:
                re_att = attach_existing_node(args, sec)
                if re_att is not None:
                    with active_lock:
                        active, slot_idx, gen = re_att
                    reuse_first = False
                    log(f"[anti-dup] Found already-healthy live node {active.node_id} ({args.slot_name}) on portal; skipping duplicate cold boot!")
                    continue
            gen += 1
            session_name = slots[slot_idx % 2]
            color = "blue" if (slot_idx % 2 == 0) else "green"
            node_id = _make_node_id(color, gen)
            post_portal_slot(
                args,
                sec,
                "/internal/status_note",
                {
                    "phase": "provisioning",
                    "status_message": f"正在拉取并预热 {args.slot_name} ({args.preload_family.upper()}) G4/H100 节点 ({node_id})，预计约 10 分钟...",
                    "clear_active": True,
                },
            )
            spawned = spawn_and_wait_ready(
                session_name=session_name,
                node_id=node_id,
                standby=False,
                args=args,
                sec=sec,
                skip_provision=reuse_first,
                strict_gpu=bool(args.strict_gpu),
            )
            reuse_first = False
            if spawned is None:
                last_rc = getattr(spawn_and_wait_ready, "last_rc", 0)
                if last_rc == 42:
                    log(f"[{args.slot_name}] Hit Colab concurrent GPU quota (TooManyAssignmentsError); sleeping 90s before retry...")
                    time.sleep(90)
                else:
                    log(f"[{args.slot_name}] Failed to provision active node; sleeping 20s before next attempt...")
                    time.sleep(20)
                continue
            with active_lock:
                active = spawned
            slot_idx += 1
            post_portal_slot(
                args,
                sec,
                "/internal/promote",
                {
                    "node_id": active.node_id,
                    "direct_url": active.direct_url,
                    "token": sec["token"],
                    "studio_mode": args.mode,
                    "model_state": "ready",
                },
            )
            # Immediate queue rebalance on fresh slot-b boot (offloads queued ref2va jobs off live slot-a!)
            if args.auto_rebalance_from_slot and args.auto_rebalance_from_slot != args.slot_name:
                trigger_auto_rebalance(active, args.auto_rebalance_from_slot, args.rebalance_family, args, sec)

        # 2. Steady-state monitoring + Hour-20 Blue-Green rolling handover
        # (8-min kernel keepalive runs continuously in dedicated background thread `_keepalive_thread_loop`)
        fail_streak = 0
        portal_drift_streak = 0
        next_rotate_retry = 0.0
        last_fallback_backup = 0.0
        while not stop_requested and time.time() < deadline:
            time.sleep(30)

            # Sync restarted tunnel URL from portal if cloudflared rotated inside the Colab VM
            pc, pst = 0, {}
            if args.portal_url:
                pc, pst = http_json(
                    "GET",
                    f"{args.portal_url.rstrip('/')}/api/portal/status?slot={args.slot_name}",
                    timeout=10.0,
                )
                portal_is_v2 = bool(pc == 200 and pst.get("cluster_v2") is True)
                if pc == 200 and (args.slot_name == "slot-a" or portal_is_v2):
                    if pst.get("node_id") == active.node_id and pst.get("direct_url"):
                        if pst["direct_url"] != active.direct_url:
                            log(f"Synced rotated tunnel URL for {active.node_id}: {pst['direct_url']}")
                            active.direct_url = pst["direct_url"]
            else:
                portal_is_v2 = False

            code, h = http_json("GET", f"{active.direct_url}/api/health", timeout=15.0)
            if code == 200 and h.get("ok"):
                fail_streak = 0
                if args.portal_url and pc == 200 and (args.slot_name == "slot-a" or portal_is_v2):
                    if pst.get("node_id") != active.node_id or not pst.get("online"):
                        portal_drift_streak += 1
                        if portal_drift_streak >= 2:
                            log(
                                f"[portal-heal] Portal drifted for {args.slot_name} (node_id={pst.get('node_id')}, online={pst.get('online')}); "
                                f"auto re-promoting live {active.node_id} ({active.direct_url})!"
                            )
                            post_portal_slot(
                                args,
                                sec,
                                "/internal/promote",
                                {
                                    "node_id": active.node_id,
                                    "direct_url": active.direct_url,
                                    "token": sec["token"],
                                    "studio_mode": h.get("studio_mode", args.mode),
                                    "model_state": h.get("model_state", "ready"),
                                },
                            )
                            portal_drift_streak = 0
                    else:
                        portal_drift_streak = 0
                if time.time() - last_fallback_backup >= 300.0:
                    last_fallback_backup = time.time()
                    mirror_unbacked_outputs_locally(active, sec)
            else:
                fail_streak += 1
                log(f"Health check failed #{fail_streak} for {active.node_id} (HTTP {code})")
                if fail_streak >= 8:
                    is_dead, q_reason = confirm_node_truly_dead(active, args.portal_url, pc, pst)
                    if not is_dead:
                        log(f"[quorum] False-alarm prevented for {active.node_id}: {q_reason}")
                        fail_streak = 0
                    else:
                        log(f"[quorum] Active node {active.node_id} truly dead ({q_reason}); recovering on fresh G4...")
                        stop_colab_session(active.session_name, active.proc)
                        with active_lock:
                            active = None
                        break

            age_hours = (time.time() - active.started_at) / 3600.0
            remaining_days = max(0.0, (deadline - time.time()) / 86400.0)
            if age_hours >= args.rotate_hours and time.time() >= next_rotate_retry:
                gen += 1
                next_session = slots[slot_idx % 2]
                next_color = "blue" if (slot_idx % 2 == 0) else "green"
                next_node_id = _make_node_id(next_color, gen)
                # Prefer strict G4 (95GB Blackwell, 12.35 CU/hr) for the first 1h (age 20h..21h),
                # then allow G4 -> H100 (80GB Hopper) fallback across the remaining 3h window (age >= 21.0h).
                strict_g4_now = bool(args.strict_gpu) or (args.gpu == "g4" and age_hours < 21.0)
                log(
                    f"[handover] {active.node_id} ({args.slot_name}) reached {age_hours:.2f}h >= {args.rotate_hours}h "
                    f"(remaining={remaining_days:.2f}d, strict_gpu={strict_g4_now}). Pre-warming {next_node_id} ({next_session})..."
                )
                post_portal_slot(
                    args,
                    sec,
                    "/internal/status_note",
                    {
                        "phase": "migrating",
                        "status_message": f"{args.slot_name} 节点已运行 {age_hours:.1f}h，后台正在预热全新 G4 ({next_node_id})，当前使用不受影响...",
                    },
                )
                standby_node = spawn_and_wait_ready(
                    session_name=next_session,
                    node_id=next_node_id,
                    standby=True,
                    args=args,
                    sec=sec,
                    strict_gpu=strict_g4_now,
                    retry_rounds_override=8,
                )
                if standby_node is None:
                    last_rc = getattr(spawn_and_wait_ready, "last_rc", 0)
                    if last_rc == 42:
                        if age_hours >= 22.8:
                            log(
                                f"[handover] Single-account concurrent limit (rc=42) at age {age_hours:.2f}h >= 22.8h! "
                                "Executing graceful sibling-offload rotation (other GPU keeps site 100% online)..."
                            )
                            perform_sibling_offload_rotation(active, args, sec)
                            with active_lock:
                                active = None
                            break
                        log(
                            f"[handover] Single-account concurrent GPU limit (rc=42) at age {age_hours:.2f}h < 22.8h; "
                            "continuing service and retrying in 10 min (will sibling-offload rotate at 22.8h)..."
                        )
                        next_rotate_retry = time.time() + 600.0
                        continue
                    log("[handover] Standby pre-warm wave hit Colab 503/unavailable; keeping active node alive and retrying in 2 min...")
                    next_rotate_retry = time.time() + 120.0
                    continue

                ok = perform_blue_green_handover(active, standby_node, args, sec)
                if not ok:
                    log("[handover] Handover safely aborted; active node remains online. Retrying standby pre-warm in 2 min...")
                    next_rotate_retry = time.time() + 120.0
                    continue
                with active_lock:
                    active = standby_node
                slot_idx += 1
                fail_streak = 0
                next_rotate_retry = 0.0

    if not stop_requested and time.time() >= deadline:
        log(f"Reached {args.days}-day schedule target for {args.slot_name}! Releasing final active G4 cleanly...")
        if active is not None:
            stop_colab_session(active.session_name, active.proc)
        post_portal_slot(
            args,
            sec,
            "/internal/status_note",
            {"phase": "waiting", "status_message": f"{args.slot_name} {args.days} 天计划运行已完成并自动释放 GPU。", "clear_active": True},
        )


if __name__ == "__main__":
    main()
