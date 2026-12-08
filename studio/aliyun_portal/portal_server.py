#!/usr/bin/env python3
"""Zero-Traffic Multi-Slot Cluster Control Plane, Static Frontend Host & 24/7 Prober for Aliyun ECS.

Designed for a lightweight 2c2g Pay-By-Traffic Aliyun ECS behind Nginx HTTPS (`minimaxh3.battlesc2.top`):
- ZERO third-party dependencies (pure Python 3 stdlib, ~18 MB RAM).
- ZERO video/upload/preview/download relay traffic through Aliyun:
  * Hosts the static Studio UI (`static/index.html`, ~18 KB gzipped, ETag cached) directly on
    `https://minimaxh3.battlesc2.top` so users stay permanently on the domain with persistent login.
  * Runs the Affinity-First + Idle-Spillover Dual-G4 routing control plane (`GET /api/cluster/status`,
    `GET /api/route/pick`, `GET /api/endpoint?mode=...`).
  * All uploads, 4s job polling, video previews, and MP4 downloads go 100% directly between the
    user's browser and the selected Colab G4 tunnel (`https://xxx.trycloudflare.com`).
- Backward-compatible with v1 single-node heartbeats (missing `slot` defaults to `slot-a`) and v1
  302 redirect behavior whenever `static/index.html` is not present.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional


STATUS_PAGE_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MiniMax-H3 双卡 G4 集群调度面板</title>
<style>
  :root { --bg:#0b0f19; --card:#131a2a; --line:#23304d; --text:#e5ecff; --muted:#93a4c8; --accent:#6366f1; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center; padding:24px;
    background:radial-gradient(circle at top, #172038, var(--bg) 60%); color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }
  .card { width:100%; max-width:680px; background:var(--card); border:1px solid var(--line); border-radius:18px;
    padding:28px; box-shadow:0 24px 60px rgba(0,0,0,.45); }
  .row { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }
  .badge { display:inline-flex; align-items:center; gap:8px; padding:6px 12px; border-radius:999px; font-size:13px; font-weight:600;
    background:rgba(99,102,241,.14); border:1px solid rgba(99,102,241,.35); }
  .dot { width:9px; height:9px; border-radius:50%; background:var(--warn); }
  .dot.ok { background:var(--ok); box-shadow:0 0 10px var(--ok); }
  .dot.err { background:var(--err); }
  h1 { margin:14px 0 6px; font-size:22px; }
  p { margin:0; color:var(--muted); font-size:14px; line-height:1.6; }
  .slots { display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:12px; margin:18px 0; }
  .slot { background:#0d1322; border:1px solid var(--line); border-radius:12px; padding:14px; }
  .slot-head { display:flex; align-items:center; justify-content:space-between; font-weight:700; font-size:14px; margin-bottom:8px; }
  .kv { font-size:12px; color:var(--muted); line-height:1.75; }
  .kv b { color:var(--text); }
  .btn { display:inline-flex; align-items:center; justify-content:center; width:100%; padding:13px 18px; border:0; border-radius:12px;
    background:linear-gradient(135deg,#6366f1,#4f46e5); color:#fff; font-size:15px; font-weight:600; cursor:pointer; text-decoration:none; }
  .btn.disabled { opacity:.45; pointer-events:none; }
  .sub { margin-top:12px; text-align:center; font-size:12px; color:var(--muted); }
</style>
</head>
<body>
<div class="card">
  <div class="row">
    <div class="badge"><span id="dot" class="dot"></span><span id="stateText">正在检查集群状态...</span></div>
    <span style="font-size:12px;color:var(--muted);">零流量控制面 · 亲和优先+空闲溢出</span>
  </div>
  <h1>MiniMax-H3 &amp; Diffusion VSR 双卡工作台</h1>
  <p>阿里云仅负责前端托管与毫秒级选卡路由；所有素材上传、视频预览与成品下载均由浏览器直连目标 Colab G4 节点，零中转流量。</p>
  <div id="slotsBox" class="slots"></div>
  <a id="enterBtn" class="btn disabled" href="/">进入双卡工作台</a>
  <div class="sub">每 5 秒自动刷新 · 蓝绿 20h 错峰热迁移期间页面永不掉线</div>
</div>
<script>
const qs = new URLSearchParams(window.location.search);
const pth = window.location.pathname || "/";
const manualStay = qs.get("portal") === "1" || qs.get("status") === "1" || pth.startsWith("/portal") || pth.startsWith("/cluster") || pth.startsWith("/status");
async function poll() {
  try {
    const r = await fetch("/api/cluster/status", { cache: "no-store" });
    const d = await r.json();
    const dot = document.getElementById("dot");
    const btn = document.getElementById("enterBtn");
    const box = document.getElementById("slotsBox");
    box.innerHTML = (d.slots || []).map(s => `
      <div class="slot">
        <div class="slot-head">
          <span>${s.slot.toUpperCase()} · ${s.node_id || "等待上线"}</span>
          <span style="color:${s.online ? '#22c55e' : '#f59e0b'}">${s.online ? (s.draining ? '迁移中' : '在线') : (s.phase || '离线')}</span>
        </div>
        <div class="kv">
          亲和分工：<b>${(s.preferred_family || 'fl2va').toUpperCase()}</b> · 已驻留：<b>${(s.loaded_family || '--').toUpperCase()}</b> (${s.model_state || '--'})<br/>
          排队/运行：<b>运行 ${s.running_jobs || 0} / 排队 ${s.queued_jobs || 0}</b>（FL2VA ${s.queued_fl2va || 0} · REF2VA ${s.queued_ref2va || 0}）<br/>
          探测延迟：<b>${s.probe_rtt_ms != null ? s.probe_rtt_ms + 'ms' : '--'}</b> · 运行 <b>${s.uptime_sec ? (s.uptime_sec/3600).toFixed(1)+'h' : '--'}</b>
        </div>
      </div>
    `).join("") || '<div class="slot"><div class="kv">暂无已注册节点，等待 Colab G4 上线...</div></div>';
    if (d.online) {
      dot.className = "dot ok";
      document.getElementById("stateText").textContent = `集群在线 (${d.online_slots}/${d.total_slots} 卡就绪 · 运行 ${d.total_running} / 排队 ${d.total_queued})`;
      btn.classList.remove("disabled");
      btn.href = "/" + (window.location.search && !manualStay ? window.location.search : "");
      if (!manualStay && d.has_hosted_ui) {
        window.location.replace(btn.href);
      } else if (!manualStay && d.primary_direct_url) {
        const fwd = new URLSearchParams();
        if (qs.get("token")) fwd.set("token", qs.get("token"));
        if (qs.get("user")) fwd.set("user", qs.get("user"));
        const s = fwd.toString();
        window.location.replace(d.primary_direct_url.replace(/\\/+$/, "") + (s ? "/?" + s : "/"));
      }
    } else {
      dot.className = "dot err";
      document.getElementById("stateText").textContent = "等待 G4 节点上线 / 抢卡中...";
      btn.classList.add("disabled");
    }
  } catch (e) {
    document.getElementById("stateText").textContent = "控制面连接重试中...";
  }
}
poll();
setInterval(poll, 5000);
</script>
</body>
</html>
"""


def _default_preferred_family(slot_name: str) -> str:
    s = (slot_name or "").strip().lower()
    if "b" in s or "ref" in s or "2" in s:
        return "ref2va"
    return "fl2va"


def _make_empty_slot(slot_name: str) -> dict[str, Any]:
    return {
        "slot": slot_name,
        "preferred_family": _default_preferred_family(slot_name),
        "active": None,
        "standby": None,
        "phase": "waiting",
        "status_message": f"等待 {slot_name} Colab G4 节点上线注册...",
        "demoted_nodes": {},
        "probe_ok": False,
        "probe_rtt_ms": None,
        "probe_last_ts": 0.0,
        "probe_fail_streak": 0,
    }


def _estimate_slot_wait_sec(act: dict[str, Any]) -> float:
    reported = act.get("est_wait_sec")
    if reported is not None:
        try:
            v = float(reported)
            if v >= 0.0:
                return v
        except (TypeError, ValueError):
            pass
    running = int(act.get("running_jobs") or 0)
    q_fl = int(act.get("queued_fl2va") or 0)
    q_ref = int(act.get("queued_ref2va") or 0)
    q_enh = int(act.get("queued_enhance") or 0)
    q_tot = int(act.get("queued_jobs") or 0)
    known_q = q_fl + q_ref + q_enh
    extra_q = max(0, q_tot - known_q)
    run_est = 2000.0 if (act.get("loaded_family") == "ref2va") else 600.0
    return running * run_est + q_fl * 720.0 + q_ref * 2700.0 + q_enh * 180.0 + extra_q * 900.0


class PortalState:
    def __init__(
        self,
        state_file: Path,
        portal_secret: str,
        stale_sec: float = 120.0,
        studio_token: str = "",
        static_dir: Optional[Path] = None,
    ):
        self.lock = threading.RLock()
        self.state_file = state_file
        self.portal_secret = portal_secret
        self.stale_sec = stale_sec
        self.studio_token = (studio_token or "").strip()
        self.static_dir = static_dir
        self.slots: dict[str, dict[str, Any]] = {
            "slot-a": _make_empty_slot("slot-a"),
            "slot-b": _make_empty_slot("slot-b"),
        }
        self.slots["slot-b"]["status_message"] = "等待拉起第二张 G4 (Ref2VA 主力，拉起后自动分流队列)..."
        self.handover_history: list[dict[str, Any]] = []
        self.metrics_history: list[dict[str, Any]] = []
        self._load()
        if "slot-b" not in self.slots:
            sb = _make_empty_slot("slot-b")
            sb["status_message"] = "等待拉起第二张 G4 (Ref2VA 主力，拉起后自动分流队列)..."
            self.slots["slot-b"] = sb
        self._record_metrics_sample_locked(force=True)

    # ---------- Backward-compatible single-slot accessors (proxy to slot-a) ----------

    def _slot(self, slot_name: str = "slot-a") -> dict[str, Any]:
        sname = (slot_name or "slot-a").strip().lower() or "slot-a"
        if sname not in self.slots:
            self.slots[sname] = _make_empty_slot(sname)
        return self.slots[sname]

    @property
    def active(self) -> Optional[dict[str, Any]]:
        return self._slot("slot-a")["active"]

    @active.setter
    def active(self, val: Optional[dict[str, Any]]):
        self._slot("slot-a")["active"] = val

    @property
    def standby(self) -> Optional[dict[str, Any]]:
        return self._slot("slot-a")["standby"]

    @standby.setter
    def standby(self, val: Optional[dict[str, Any]]):
        self._slot("slot-a")["standby"] = val

    @property
    def phase(self) -> str:
        return self._slot("slot-a")["phase"]

    @phase.setter
    def phase(self, val: str):
        self._slot("slot-a")["phase"] = val

    @property
    def status_message(self) -> str:
        return self._slot("slot-a")["status_message"]

    @status_message.setter
    def status_message(self, val: str):
        self._slot("slot-a")["status_message"] = val

    @property
    def probe_ok(self) -> bool:
        return bool(self._slot("slot-a")["probe_ok"])

    @probe_ok.setter
    def probe_ok(self, val: bool):
        self._slot("slot-a")["probe_ok"] = bool(val)

    @property
    def probe_rtt_ms(self) -> Optional[int]:
        return self._slot("slot-a")["probe_rtt_ms"]

    @probe_rtt_ms.setter
    def probe_rtt_ms(self, val: Optional[int]):
        self._slot("slot-a")["probe_rtt_ms"] = val

    @property
    def probe_last_ts(self) -> float:
        return float(self._slot("slot-a")["probe_last_ts"])

    @probe_last_ts.setter
    def probe_last_ts(self, val: float):
        self._slot("slot-a")["probe_last_ts"] = float(val)

    @property
    def probe_fail_streak(self) -> int:
        return int(self._slot("slot-a")["probe_fail_streak"])

    @probe_fail_streak.setter
    def probe_fail_streak(self, val: int):
        self._slot("slot-a")["probe_fail_streak"] = int(val)

    @property
    def demoted_nodes(self) -> dict[str, float]:
        return self._slot("slot-a")["demoted_nodes"]

    # ---------- Persistence ----------

    def _load(self):
        if not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.handover_history = data.get("handover_history", [])[-50:]
            if data.get("studio_token") and not self.studio_token:
                self.studio_token = str(data["studio_token"]).strip()
            now = time.time()
            if isinstance(data.get("slots"), dict) and data["slots"]:
                loaded: dict[str, dict[str, Any]] = {}
                for sname, sdata in data["slots"].items():
                    st = _make_empty_slot(sname)
                    st["preferred_family"] = sdata.get("preferred_family") or st["preferred_family"]
                    st["active"] = sdata.get("active")
                    st["standby"] = sdata.get("standby")
                    st["phase"] = sdata.get("phase", "waiting")
                    st["status_message"] = sdata.get("status_message", st["status_message"])
                    st["demoted_nodes"] = {
                        str(k): float(v)
                        for k, v in (sdata.get("demoted_nodes") or {}).items()
                        if now - float(v) <= 3600.0
                    }
                    loaded[sname] = st
                self.slots = loaded
            else:
                # Seamless v1 -> v2 state file upgrade
                sa = self._slot("slot-a")
                sa["active"] = data.get("active")
                sa["standby"] = data.get("standby")
                sa["phase"] = data.get("phase", "waiting")
                sa["status_message"] = data.get("status_message", sa["status_message"])
                sa["demoted_nodes"] = {
                    str(k): float(v)
                    for k, v in (data.get("demoted_nodes") or {}).items()
                    if now - float(v) <= 3600.0
                }
        except Exception as e:
            print(f"[portal] state load warning: {e}", flush=True)

    def _save(self):
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            slots_out = {}
            for sname, st in self.slots.items():
                slots_out[sname] = {
                    "slot": sname,
                    "preferred_family": st.get("preferred_family"),
                    "active": st.get("active"),
                    "standby": st.get("standby"),
                    "phase": st.get("phase"),
                    "status_message": st.get("status_message"),
                    "demoted_nodes": st.get("demoted_nodes") or {},
                }
            sa = self._slot("slot-a")
            payload = {
                "version": 2,
                "studio_token": self.studio_token,
                "slots": slots_out,
                # Legacy mirror keys for backward compatibility
                "active": sa.get("active"),
                "standby": sa.get("standby"),
                "phase": sa.get("phase"),
                "status_message": sa.get("status_message"),
                "demoted_nodes": sa.get("demoted_nodes") or {},
                "handover_history": self.handover_history[-50:],
                "saved_at": time.time(),
            }
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_file)
        except Exception as e:
            print(f"[portal] state save warning: {e}", flush=True)

    # ---------- Slot Health & Registration ----------

    def _is_slot_online_locked(self, st: dict[str, Any]) -> bool:
        act = st.get("active")
        if not act or not act.get("direct_url"):
            return False
        now = time.time()
        age = now - float(act.get("last_seen") or 0.0)
        if age <= self.stale_sec:
            return True
        if st.get("probe_ok") and (now - float(st.get("probe_last_ts") or 0.0)) <= self.stale_sec:
            return True
        return False

    def is_online(self, slot_name: Optional[str] = None) -> bool:
        with self.lock:
            if slot_name:
                return self._is_slot_online_locked(self._slot(slot_name))
            return any(self._is_slot_online_locked(st) for st in self.slots.values())

    def get_live_studio_token(self) -> str:
        with self.lock:
            if self.studio_token:
                return self.studio_token
            for st in self.slots.values():
                tok = ((st.get("active") or {}).get("token") or "").strip()
                if tok:
                    return tok
            return ""

    def handle_heartbeat(self, data: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        slot_name = str(data.get("slot") or "slot-a").strip().lower() or "slot-a"
        node_id = str(data.get("node_id") or "").strip() or "unknown"
        direct_url = str(data.get("direct_url") or "").strip().rstrip("/")
        standby_flag = bool(data.get("standby", False))
        pref_fam = str(data.get("preferred_family") or "").strip().lower()
        if pref_fam not in ("fl2va", "ref2va"):
            pref_fam = _default_preferred_family(slot_name)

        tok = str(data.get("token") or "").strip()
        record = {
            "slot": slot_name,
            "node_id": node_id,
            "direct_url": direct_url,
            "token": tok,
            "studio_mode": str(data.get("studio_mode") or "full"),
            "quant_mode": str(data.get("quant_mode") or "fp8"),
            "preferred_family": pref_fam,
            "model_state": str(data.get("model_state") or "loading"),
            "loaded_family": data.get("loaded_family"),
            "running_jobs": int(data.get("running_jobs") or 0),
            "queued_jobs": int(data.get("queued_jobs") or 0),
            "queued_fl2va": int(data.get("queued_fl2va") or 0),
            "queued_ref2va": int(data.get("queued_ref2va") or 0),
            "queued_enhance": int(data.get("queued_enhance") or 0),
            "est_wait_sec": data.get("est_wait_sec"),
            "draining": bool(data.get("draining", False)),
            "uptime_sec": float(data.get("uptime_sec") or 0.0),
            "last_seen": now,
        }
        with self.lock:
            if tok and not self.studio_token:
                self.studio_token = tok
            st = self._slot(slot_name)
            st["preferred_family"] = pref_fam
            st["demoted_nodes"] = {k: ts for k, ts in (st.get("demoted_nodes") or {}).items() if now - ts <= 3600.0}
            active_id = (st.get("active") or {}).get("node_id")
            active_online = self._is_slot_online_locked(st)

            # 1. Never let a recently demoted outgoing node steal `active` back during grace period!
            if active_id and node_id != active_id and node_id in st["demoted_nodes"] and active_online:
                return {
                    "ok": True, "cluster_v2": True, "slot": slot_name,
                    "role": "demoted", "node_id": node_id, "ignored": True, "ts": now,
                }

            # 2. Never let a draining node overwrite a healthy non-draining active node!
            if (
                active_id
                and node_id != active_id
                and record["draining"]
                and active_online
                and not (st.get("active") or {}).get("draining", False)
            ):
                return {
                    "ok": True, "cluster_v2": True, "slot": slot_name,
                    "role": "draining_ignored", "node_id": node_id, "ignored": True, "ts": now,
                }

            if standby_flag and active_id and node_id != active_id and active_online:
                st["standby"] = record
                role = "standby"
            else:
                st["active"] = record
                st["demoted_nodes"].pop(node_id, None)
                st["phase"] = "migrating" if record["draining"] else "online"
                st["status_message"] = (
                    f"{slot_name} 节点正在执行 20h 蓝绿无感热迁移..."
                    if record["draining"]
                    else f"G4 节点 {node_id} 在线直连就绪（模型状态：{record['model_state']}）"
                )
                st["probe_fail_streak"] = 0
                role = "active"
            self._record_metrics_sample_locked(force=False)
            self._save()
        return {"ok": True, "cluster_v2": True, "slot": slot_name, "role": role, "node_id": node_id, "ts": now}

    def handle_promote(self, data: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        slot_name = str(data.get("slot") or "slot-a").strip().lower() or "slot-a"
        with self.lock:
            st = self._slot(slot_name)
            target = None
            req_node = str(data.get("node_id") or "").strip()
            req_url = str(data.get("direct_url") or "").strip().rstrip("/")
            pref_fam = str(data.get("preferred_family") or st.get("preferred_family") or _default_preferred_family(slot_name)).strip().lower()
            if pref_fam not in ("fl2va", "ref2va"):
                pref_fam = _default_preferred_family(slot_name)

            if req_url:
                target = dict(st.get("standby") or {})
                target.update(
                    {
                        "slot": slot_name,
                        "node_id": req_node or target.get("node_id") or "promoted",
                        "direct_url": req_url,
                        "token": str(data.get("token") or target.get("token") or self.studio_token or "").strip(),
                        "studio_mode": str(data.get("studio_mode") or target.get("studio_mode") or "full"),
                        "preferred_family": pref_fam,
                        "model_state": str(data.get("model_state") or "ready"),
                        "draining": False,
                        "last_seen": now,
                    }
                )
            elif st.get("standby"):
                target = dict(st["standby"])
                target["slot"] = slot_name
                target["draining"] = False
                target["last_seen"] = now
            if not target or not target.get("direct_url"):
                return {"ok": False, "error": f"no standby node available to promote for {slot_name}"}

            if target.get("token") and not self.studio_token:
                self.studio_token = target["token"]

            old_id = (st.get("active") or {}).get("node_id")
            if old_id and old_id != target["node_id"]:
                st["demoted_nodes"][old_id] = now
            st["demoted_nodes"].pop(target["node_id"], None)
            st["preferred_family"] = pref_fam
            st["active"] = target
            st["standby"] = None
            st["phase"] = "online"
            st["probe_fail_streak"] = 0
            st["status_message"] = f"已完成蓝绿无感热切换：{old_id or 'none'} → {target['node_id']}"
            self.handover_history.append(
                {"ts": now, "slot": slot_name, "from": old_id, "to": target["node_id"], "direct_url": target["direct_url"]}
            )
            self._save()
            print(f"[portal] PROMOTED [{slot_name}] {old_id} -> {target['node_id']} ({target['direct_url']})", flush=True)
            return {"ok": True, "cluster_v2": True, "slot": slot_name, "active": st["active"]}

    def handle_status_note(self, data: dict[str, Any]) -> dict[str, Any]:
        slot_name = str(data.get("slot") or "slot-a").strip().lower() or "slot-a"
        with self.lock:
            st = self._slot(slot_name)
            if data.get("phase"):
                st["phase"] = str(data["phase"])
            if data.get("status_message"):
                st["status_message"] = str(data["status_message"])
            if data.get("clear_active"):
                st["active"] = None
            self._save()
            return {"ok": True, "slot": slot_name, "phase": st["phase"], "status_message": st["status_message"]}

    # ---------- Cluster Status & Affinity-First + Idle-Spillover Routing ----------

    def _slot_public_dict_locked(self, st: dict[str, Any], include_direct_url: bool = True) -> dict[str, Any]:
        online = self._is_slot_online_locked(st)
        act = st.get("active") or {}
        age = round(time.time() - float(act.get("last_seen") or 0.0), 1) if act.get("last_seen") else None
        est_wait = round(_estimate_slot_wait_sec(act), 1) if online else None
        out: dict[str, Any] = {
            "slot": st["slot"],
            "preferred_family": act.get("preferred_family") or st.get("preferred_family") or _default_preferred_family(st["slot"]),
            "online": online,
            "phase": st["phase"] if not online else ("migrating" if act.get("draining") else "online"),
            "status_message": st["status_message"] if not online else (
                "节点正在执行 20h 蓝绿无感热迁移..." if act.get("draining") else st["status_message"]
            ),
            "node_id": act.get("node_id"),
            "studio_mode": act.get("studio_mode", "full"),
            "quant_mode": act.get("quant_mode", "fp8"),
            "model_state": act.get("model_state"),
            "loaded_family": act.get("loaded_family"),
            "running_jobs": int(act.get("running_jobs") or 0),
            "queued_jobs": int(act.get("queued_jobs") or 0),
            "queued_fl2va": int(act.get("queued_fl2va") or 0),
            "queued_ref2va": int(act.get("queued_ref2va") or 0),
            "queued_enhance": int(act.get("queued_enhance") or 0),
            "est_wait_sec": est_wait,
            "draining": bool(act.get("draining", False)),
            "uptime_sec": float(act.get("uptime_sec") or 0.0),
            "heartbeat_age_sec": age,
            "probe_ok": bool(st.get("probe_ok")),
            "probe_rtt_ms": st.get("probe_rtt_ms"),
            "standby_ready": bool(st.get("standby") and st["standby"].get("model_state") == "ready"),
        }
        if include_direct_url and online and act.get("direct_url"):
            out["direct_url"] = act["direct_url"]
        return out

    def pick_route(self, mode: str = "fl2va", prefer_slot: str = "") -> dict[str, Any]:
        """Affinity-First + Idle-Spillover routing across all live GPU slots.

        Rules:
          1. `enhance`: prefer `prefer_slot` (source video locality) else shortest `est_wait_sec`.
          2. `t2va`/`fl2va`/`ref2va`:
             - Tier 1: Native-affinity slot (`loaded_family == family`, or `preferred_family == family`).
             - Tier 2 (Idle Spillover): Only spill over to an opposite-affinity slot when THAT slot is
               genuinely idle (`running==0 and queued==0`, or `est_wait<=600s`) AND the native slot has
               a >=45m (`2700s`) backlog. Never cross-pollute two busy slots!
             - Tier 3: Single-card fallback when no native-affinity slot is online.
        """
        m = (mode or "fl2va").strip().lower()
        family = "enhance" if m == "enhance" else ("ref2va" if m == "ref2va" else "fl2va")
        pref = (prefer_slot or "").strip().lower()

        with self.lock:
            all_pub = [self._slot_public_dict_locked(st, include_direct_url=True) for _, st in sorted(self.slots.items())]
            live = [s for s in all_pub if s["online"] and s.get("direct_url")]
            if not live:
                return {"ok": False, "error": "当前暂无在线 Colab G4 节点，请稍候自动拉起"}

            # Prefer non-draining + ready nodes when available
            ready_non_drain = [s for s in live if not s["draining"] and s.get("model_state") == "ready"]
            non_drain = [s for s in live if not s["draining"]]
            pool = ready_non_drain or non_drain or live

            def wait_key(s: dict[str, Any]) -> tuple[float, int, str]:
                return (float(s.get("est_wait_sec") or 0.0), int(s.get("queued_jobs") or 0), s["slot"])

            chosen: Optional[dict[str, Any]] = None
            reason = ""

            if family == "enhance":
                if pref:
                    chosen = next((s for s in pool if s["slot"] == pref), None)
                    if chosen:
                        reason = f"源视频所在槽位 {chosen['slot']} 直出增强（免跨机传片）"
                if not chosen:
                    chosen = min(pool, key=wait_key)
                    reason = f"空闲优先路由至 {chosen['slot']}（独立超分插帧免切 H3 内存）"
            else:
                # Tier 1: Dedicated role affinity (`preferred_family == family`, e.g. slot-a=FL2VA, slot-b=Ref2VA).
                # Prevents a busy card that temporarily still holds the opposite weights (during transition or
                # right after an idle spillover) from stealing the sibling card's native traffic.
                native = [s for s in pool if s.get("preferred_family") == family]
                if not native:
                    native = [s for s in pool if s.get("loaded_family") == family]
                others = [s for s in pool if s not in native]

                if native:
                    best_native = min(native, key=wait_key)
                    native_wait = float(best_native.get("est_wait_sec") or 0.0)
                    idle_others = [
                        s for s in others
                        if (s["running_jobs"] == 0 and s["queued_jobs"] == 0)
                        or float(s.get("est_wait_sec") or 0.0) <= 600.0
                    ]
                    if idle_others and native_wait >= 2700.0:
                        best_idle = min(idle_others, key=wait_key)
                        if float(best_idle.get("est_wait_sec") or 0.0) + 600.0 < native_wait:
                            chosen = best_idle
                            reason = f"空闲溢出分流至 {chosen['slot']}（亲和节点 {best_native['slot']} 预计排队 {int(native_wait//60)} 分钟）"
                    if not chosen:
                        chosen = best_native
                        reason = f"{family.upper()} 亲和常驻命中 {chosen['slot']}（零模型热切换）"
                else:
                    chosen = min(pool, key=wait_key)
                    reason = f"单卡/过渡模式自动路由至 {chosen['slot']}（{chosen.get('node_id')}）"

            return {
                "ok": True,
                "mode": m,
                "family": family,
                "slot": chosen["slot"],
                "node_id": chosen.get("node_id"),
                "direct_url": chosen["direct_url"],
                "loaded_family": chosen.get("loaded_family"),
                "preferred_family": chosen.get("preferred_family"),
                "est_wait_sec": chosen.get("est_wait_sec"),
                "running_jobs": chosen.get("running_jobs"),
                "queued_jobs": chosen.get("queued_jobs"),
                "reason": reason,
            }

    def has_hosted_ui(self) -> bool:
        return bool(self.static_dir and (self.static_dir / "index.html").is_file())

    def has_cluster_ui(self) -> bool:
        return bool(self.static_dir and (self.static_dir / "cluster.html").is_file())

    def _record_metrics_sample_locked(self, force: bool = False):
        now = time.time()
        if not force and self.metrics_history and (now - float(self.metrics_history[-1].get("ts") or 0.0)) < 20.0:
            return
        snap_slots: dict[str, dict[str, Any]] = {}
        for sname, st in sorted(self.slots.items()):
            online = self._is_slot_online_locked(st)
            act = st.get("active") or {}
            snap_slots[sname] = {
                "online": online,
                "running": int(act.get("running_jobs") or 0) if online else 0,
                "queued": int(act.get("queued_jobs") or 0) if online else 0,
                "rtt_ms": st.get("probe_rtt_ms") if online else None,
            }
        self.metrics_history.append({"ts": round(now, 1), "slots": snap_slots})
        if len(self.metrics_history) > 120:
            self.metrics_history = self.metrics_history[-120:]

    def cluster_status(self, include_direct_url: bool = True) -> dict[str, Any]:
        with self.lock:
            slot_list = [
                self._slot_public_dict_locked(st, include_direct_url=include_direct_url)
                for _, st in sorted(self.slots.items())
            ]
            online_slots = [s for s in slot_list if s["online"]]
            primary = next((s for s in online_slots if s["slot"] == "slot-a"), None) or (online_slots[0] if online_slots else None)
            routing_preview = {}
            for m in ("fl2va", "ref2va", "enhance"):
                rt = self.pick_route(mode=m)
                routing_preview[m] = {
                    "ok": bool(rt.get("ok")),
                    "slot": rt.get("slot"),
                    "node_id": rt.get("node_id"),
                    "est_wait_sec": rt.get("est_wait_sec"),
                    "reason": rt.get("reason") or rt.get("error") or "",
                }
            return {
                "ok": True,
                "cluster_v2": True,
                "server_time": round(time.time(), 1),
                "routing_policy": "affinity_spillover",
                "has_hosted_ui": self.has_hosted_ui(),
                "has_cluster_ui": self.has_cluster_ui(),
                "online": len(online_slots) > 0,
                "total_slots": len(slot_list),
                "online_slots": len(online_slots),
                "total_running": sum(s["running_jobs"] for s in online_slots),
                "total_queued": sum(s["queued_jobs"] for s in online_slots),
                "handovers": len(self.handover_history),
                "primary_slot": primary["slot"] if primary else None,
                "primary_direct_url": primary.get("direct_url") if primary else None,
                "slots": slot_list,
                "routing_preview": routing_preview,
                "recent_handovers": list(reversed(self.handover_history[-15:])),
                "metrics_history": self.metrics_history[-60:],
            }

    def public_status(self, include_direct_url: bool = True, slot_name: Optional[str] = None, mode: str = "") -> dict[str, Any]:
        with self.lock:
            cl = self.cluster_status(include_direct_url=include_direct_url)
            if slot_name:
                target_st = self._slot(slot_name)
                sp = self._slot_public_dict_locked(target_st, include_direct_url=include_direct_url)
            elif mode:
                rt = self.pick_route(mode=mode)
                if rt.get("ok"):
                    sp = self._slot_public_dict_locked(self._slot(rt["slot"]), include_direct_url=include_direct_url)
                else:
                    sp = self._slot_public_dict_locked(self._slot("slot-a"), include_direct_url=include_direct_url)
            else:
                # Prefer slot-a if online, else any online slot, else slot-a offline summary
                sa = self._slot_public_dict_locked(self._slot("slot-a"), include_direct_url=include_direct_url)
                if sa["online"]:
                    sp = sa
                else:
                    alt = next((s for s in cl["slots"] if s["online"]), None)
                    sp = alt or sa

            res: dict[str, Any] = {
                "ok": True,
                "cluster_v2": True,
                "online": sp["online"],
                "phase": sp["phase"],
                "status_message": sp["status_message"],
                "slot": sp["slot"],
                "node_id": sp.get("node_id"),
                "studio_mode": sp.get("studio_mode", "full"),
                "model_state": sp.get("model_state"),
                "loaded_family": sp.get("loaded_family"),
                "running_jobs": sp.get("running_jobs", 0),
                "queued_jobs": sp.get("queued_jobs", 0),
                "draining": sp.get("draining", False),
                "uptime_sec": sp.get("uptime_sec", 0.0),
                "heartbeat_age_sec": sp.get("heartbeat_age_sec"),
                "probe_ok": sp.get("probe_ok", False),
                "probe_rtt_ms": sp.get("probe_rtt_ms"),
                "standby_ready": sp.get("standby_ready", False),
                "handovers": len(self.handover_history),
                "online_slots": cl["online_slots"],
                "total_slots": cl["total_slots"],
                "slots": cl["slots"],
            }
            if include_direct_url and sp["online"] and sp.get("direct_url"):
                durl = sp["direct_url"]
                res["direct_url"] = durl
                res["docs_url"] = durl + "/docs"
                res["h3_native_api"] = durl + "/v1/video_generation"
                res["enhance_api"] = durl + "/v1/enhance/tasks"
            return res

    # ---------- 24/7 Parallel Multi-Slot Prober ----------

    def _probe_single_slot(self, sname: str, direct_url: str):
        health_url = direct_url.rstrip("/") + "/api/health"
        t0 = time.time()
        try:
            req = urllib.request.Request(health_url, headers={"User-Agent": "Aliyun-MiniMaxH3-Prober/2.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                if r.status == 200:
                    body = json.loads(r.read().decode("utf-8"))
                    rtt = int((time.time() - t0) * 1000)
                    with self.lock:
                        st = self._slot(sname)
                        st["probe_ok"] = True
                        st["probe_rtt_ms"] = rtt
                        st["probe_last_ts"] = time.time()
                        st["probe_fail_streak"] = 0
                        act = st.get("active")
                        if act and act.get("direct_url") == direct_url:
                            for k in (
                                "model_state", "loaded_family", "running_jobs", "queued_jobs",
                                "queued_fl2va", "queued_ref2va", "queued_enhance", "est_wait_sec",
                                "draining", "uptime_sec", "preferred_family", "quant_mode",
                            ):
                                if k in body and body[k] is not None:
                                    act[k] = body[k]
                    return
        except Exception as e:
            with self.lock:
                st = self._slot(sname)
                st["probe_fail_streak"] = int(st.get("probe_fail_streak") or 0) + 1
                streak = st["probe_fail_streak"]
                if streak >= 3:
                    st["probe_ok"] = False
            if streak in (1, 3, 10):
                print(f"[prober] [{sname}] probe fail #{streak} ({health_url}): {e}", flush=True)

    def probe_loop(self, interval_sec: float = 30.0):
        """Background active health prober running 24/7 on Aliyun ECS across all slots."""
        while True:
            time.sleep(interval_sec)
            targets: list[tuple[str, str]] = []
            with self.lock:
                for sname, st in self.slots.items():
                    act = st.get("active")
                    if act and act.get("direct_url"):
                        targets.append((sname, act["direct_url"]))
            threads = []
            for sname, durl in targets:
                t = threading.Thread(target=self._probe_single_slot, args=(sname, durl), daemon=True)
                t.start()
                threads.append(t)
            for t in threads:
                t.join(timeout=12.0)
            with self.lock:
                self._record_metrics_sample_locked(force=True)


def _sanitize_user(raw: Optional[str]) -> str:
    s = urllib.parse.unquote((raw or "").strip())
    return re.sub(r"[^\w.\-\u4e00-\u9fff]", "", s).strip()[:32]


def make_handler(portal: PortalState):
    class PortalHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args):
            print(f"[portal] {self.client_address[0]} - {fmt % args}", flush=True)

        def _parse_cookies(self) -> dict[str, str]:
            out: dict[str, str] = {}
            raw = self.headers.get("Cookie") or ""
            if not raw:
                return out
            try:
                c = SimpleCookie()
                c.load(raw)
                for k, v in c.items():
                    out[k] = v.value
            except Exception:
                pass
            return out

        def _send_json(self, code: int, obj: dict[str, Any], extra_headers: Optional[list[tuple[str, str]]] = None):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or []):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, code: int, html_bytes: bytes, *, cacheable: bool = False):
            etag = '"' + hashlib.sha256(html_bytes).hexdigest()[:16] + '"'
            if cacheable and self.headers.get("If-None-Match") == etag:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            accept_enc = (self.headers.get("Accept-Encoding") or "").lower()
            use_gzip = "gzip" in accept_enc and len(html_bytes) > 1024
            payload = gzip.compress(html_bytes, compresslevel=6) if use_gzip else html_bytes
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(payload)))
            if cacheable:
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache")
            else:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _read_json_body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or "0")
            if n <= 0 or n > 1024 * 1024:
                return {}
            raw = self.rfile.read(n)
            return json.loads(raw.decode("utf-8"))

        def _check_portal_secret(self) -> bool:
            sec = (self.headers.get("X-Portal-Secret") or "").strip()
            return bool(sec) and hmac.compare_digest(sec, portal.portal_secret)

        def _extract_studio_token(self, qs: dict[str, list[str]]) -> str:
            auth = (self.headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                return auth[7:].strip()
            if qs.get("token"):
                return qs["token"][0].strip()
            cookies = self._parse_cookies()
            return (cookies.get("h3_studio_token") or "").strip()

        def _extract_user(self, qs: dict[str, list[str]]) -> str:
            cookies = self._parse_cookies()
            for cand in (
                self.headers.get("X-Studio-User"),
                qs["user"][0] if qs.get("user") else None,
                cookies.get("h3_studio_user"),
            ):
                u = _sanitize_user(cand)
                if u:
                    return u
            return ""

        def _check_studio_token(self, qs: dict[str, list[str]], tok_override: Optional[str] = None) -> bool:
            live_tok = portal.get_live_studio_token()
            if not live_tok:
                return True
            tok = (tok_override if tok_override is not None else self._extract_studio_token(qs)).strip()
            return bool(tok) and hmac.compare_digest(tok, live_tok)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {
                    "ok": True,
                    "service": "minimaxh3-portal",
                    "cluster_v2": True,
                    "online": portal.is_online(),
                })
                return

            if path == "/api/cluster/status":
                cl = portal.cluster_status(include_direct_url=True)
                self._send_json(HTTPStatus.OK, cl)
                return

            if path == "/api/auth/status":
                tok_ok = self._check_studio_token(qs)
                uname = self._extract_user(qs)
                is_auth = bool(tok_ok and (uname or (self.headers.get("Authorization") or "").lower().startswith("bearer ")))
                tok_val = self._extract_studio_token(qs) if is_auth else ""
                self._send_json(HTTPStatus.OK, {
                    "authenticated": is_auth,
                    "username": uname or None,
                    "token": tok_val if is_auth else None,
                    "cluster_v2": True,
                })
                return

            if path == "/api/route/pick":
                if not self._check_studio_token(qs):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "detail": "Invalid Bearer token"})
                    return
                mode = (qs.get("mode", ["fl2va"])[0] or "fl2va").strip()
                prefer_slot = (qs.get("prefer_slot", [""])[0] or "").strip()
                rt = portal.pick_route(mode=mode, prefer_slot=prefer_slot)
                self._send_json(HTTPStatus.OK if rt.get("ok") else HTTPStatus.SERVICE_UNAVAILABLE, rt)
                return

            if path == "/api/portal/status":
                slot_q = (qs.get("slot", [""])[0] or "").strip() or None
                self._send_json(HTTPStatus.OK, portal.public_status(include_direct_url=True, slot_name=slot_q))
                return

            if path == "/api/endpoint":
                if not self._check_studio_token(qs):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "detail": "Invalid Bearer token"})
                    return
                mode = (qs.get("mode", [""])[0] or "").strip()
                slot_q = (qs.get("slot", [""])[0] or "").strip() or None
                self._send_json(HTTPStatus.OK, portal.public_status(include_direct_url=True, slot_name=slot_q, mode=mode))
                return

            if path in ("/cluster", "/cluster/", "/status", "/status/", "/portal", "/portal/"):
                if portal.has_cluster_ui():
                    cl_bytes = (portal.static_dir / "cluster.html").read_bytes()  # type: ignore[operator]
                    self._send_html(HTTPStatus.OK, cl_bytes, cacheable=True)
                    return
                self._send_html(HTTPStatus.OK, STATUS_PAGE_HTML.encode("utf-8"))
                return

            force_portal = qs.get("portal", [""])[0] == "1" or qs.get("status", [""])[0] == "1"
            force_redirect = qs.get("redirect", [""])[0] == "1"

            # Hosted Unified Frontend on https://minimaxh3.battlesc2.top/ (when static/index.html is deployed!)
            if path in ("/", "/index.html") and not force_portal and not force_redirect and portal.has_hosted_ui():
                idx_bytes = (portal.static_dir / "index.html").read_bytes()  # type: ignore[operator]
                self._send_html(HTTPStatus.OK, idx_bytes, cacheable=True)
                return

            # Legacy / redirect fallback for direct API paths or when static/index.html is not present
            st = portal.public_status(include_direct_url=True)
            if st["online"] and st.get("direct_url") and not force_portal:
                target = st["direct_url"].rstrip("/") + (path if path != "/" else "/")
                if parsed.query:
                    target += "?" + parsed.query
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", target)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            self._send_html(HTTPStatus.OK, STATUS_PAGE_HTML.encode("utf-8"))

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            # Public auth endpoints for the hosted frontend (uses STUDIO_TOKEN, NOT X-Portal-Secret!)
            if path == "/api/auth/login":
                try:
                    body = self._read_json_body()
                except Exception as e:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "detail": f"Invalid JSON: {e}"})
                    return
                tok = str(body.get("token") or "").strip()
                uname = _sanitize_user(body.get("username"))
                if not uname:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "detail": "请输入有效用户名（支持中英文/数字/下划线）"})
                    return
                if not self._check_studio_token(qs, tok_override=tok):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "detail": "访问 TOKEN 不正确"})
                    return
                is_https = (self.headers.get("X-Forwarded-Proto") or "").lower() == "https"
                sec_flag = "; Secure" if is_https else ""
                enc_u = urllib.parse.quote(uname, safe="")
                hdrs = [
                    ("Set-Cookie", f"h3_studio_token={tok}; Path=/; Max-Age=2592000; HttpOnly; SameSite=Lax{sec_flag}"),
                    ("Set-Cookie", f"h3_studio_user={enc_u}; Path=/; Max-Age=2592000; HttpOnly; SameSite=Lax{sec_flag}"),
                ]
                self._send_json(HTTPStatus.OK, {"authenticated": True, "username": uname, "token": tok}, extra_headers=hdrs)
                return

            if path == "/api/auth/logout":
                hdrs = [
                    ("Set-Cookie", "h3_studio_token=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax"),
                    ("Set-Cookie", "h3_studio_user=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax"),
                ]
                self._send_json(HTTPStatus.OK, {"authenticated": False, "username": None}, extra_headers=hdrs)
                return

            # Internal control endpoints (protected by X-Portal-Secret)
            if not self._check_portal_secret():
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "detail": "Invalid X-Portal-Secret"})
                return
            try:
                body = self._read_json_body()
            except Exception as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "detail": f"Invalid JSON: {e}"})
                return

            if path == "/internal/heartbeat":
                self._send_json(HTTPStatus.OK, portal.handle_heartbeat(body))
                return
            if path == "/internal/promote":
                res = portal.handle_promote(body)
                self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.CONFLICT, res)
                return
            if path == "/internal/status_note":
                self._send_json(HTTPStatus.OK, portal.handle_status_note(body))
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "detail": "Unknown endpoint"})

    return PortalHandler


def main():
    ap = argparse.ArgumentParser(description="Aliyun Zero-Traffic Multi-Slot Portal & Control Plane for MiniMax-H3 Studio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--secret", default=os.environ.get("PORTAL_SECRET", ""))
    ap.add_argument("--studio-token", default=os.environ.get("STUDIO_TOKEN", ""))
    ap.add_argument("--state-file", default="/root/minimaxh3_portal/portal_state.json")
    ap.add_argument("--static-dir", default="/root/minimaxh3_portal/static")
    ap.add_argument("--stale-sec", type=float, default=120.0)
    ap.add_argument("--probe-interval", type=float, default=30.0)
    args = ap.parse_args()

    state_path = Path(args.state_file)
    secret = args.secret.strip()
    if not secret:
        secret_file = state_path.parent / ".portal_secret"
        if secret_file.exists():
            secret = secret_file.read_text(encoding="utf-8").strip()
        else:
            secret = secrets.token_urlsafe(24)
            secret_file.parent.mkdir(parents=True, exist_ok=True)
            secret_file.write_text(secret, encoding="utf-8")
            os.chmod(secret_file, 0o600)

    studio_token = args.studio_token.strip()
    if not studio_token:
        tok_file = state_path.parent / ".studio_token"
        if tok_file.exists():
            studio_token = tok_file.read_text(encoding="utf-8").strip()

    static_dir = Path(args.static_dir) if args.static_dir else None
    portal = PortalState(
        state_path,
        secret,
        stale_sec=args.stale_sec,
        studio_token=studio_token,
        static_dir=static_dir,
    )
    threading.Thread(target=portal.probe_loop, args=(args.probe_interval,), daemon=True).start()

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(portal))
    print(
        f"[portal] Listening on http://{args.host}:{args.port} "
        f"(v2 multi-slot control plane + hosted_ui={portal.has_hosted_ui()} + 24/7 prober)",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
