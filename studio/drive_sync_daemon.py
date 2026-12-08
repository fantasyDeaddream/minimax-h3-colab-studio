"""Zero-restart lightweight Google Drive auto-backup sidecar for a live MiniMax-H3 Studio VM.

Watches `/content/h3_studio_work/studio_state.json` and `/content/h3_studio_work/outputs/` every 15s
and atomically mirrors every completed MP4 + sidecar metadata JSON to
`/content/drive/MyDrive/MiniMax-H3-outputs/<owner>/` as soon as Google Drive is mounted.

Uses <15 MB RAM, 0 GPU VRAM, and requires ZERO restart of `server.py`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

WORK_DIR = Path("/content/h3_studio_work")
STATE_FILE = WORK_DIR / "studio_state.json"
OUTPUTS_DIR = WORK_DIR / "outputs"
DRIVE_ROOT = Path("/content/drive")
MY_DRIVE = DRIVE_ROOT / "MyDrive"
DRIVE_OUT = MY_DRIVE / "MiniMax-H3-outputs"


def is_drive_mounted() -> bool:
    return MY_DRIVE.is_dir() and (os.path.ismount(str(DRIVE_ROOT)) or os.path.ismount(str(MY_DRIVE)))


def safe_owner(owner: str) -> str:
    clean = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", (owner or "default").strip()).strip("_")
    return clean or "default"


def sync_once() -> int:
    if not is_drive_mounted():
        return 0
    backed = 0
    jobs: dict = {}
    if STATE_FILE.is_file():
        try:
            jobs = json.loads(STATE_FILE.read_text(encoding="utf-8")).get("jobs", {})
        except Exception:
            jobs = {}

    # 1. Back up every completed job referenced in studio_state.json
    seen_files: set[str] = set()
    for jid, job in jobs.items():
        if job.get("status") != "completed":
            continue
        out_p_str = job.get("output_path") or ""
        src = Path(out_p_str) if out_p_str else None
        if not src or not src.is_file():
            continue
        seen_files.add(src.name)
        owner_dir = DRIVE_OUT / safe_owner(job.get("owner") or "default")
        try:
            owner_dir.mkdir(parents=True, exist_ok=True)
            dst = owner_dir / src.name
            sz = src.stat().st_size
            if not (dst.is_file() and dst.stat().st_size == sz):
                tmp = dst.with_name(src.name + ".tmp")
                shutil.copyfile(src, tmp)
                os.replace(tmp, dst)
                meta_p = dst.with_suffix(dst.suffix + ".json")
                meta_tmp = meta_p.with_suffix(".tmp")
                meta_tmp.write_text(
                    json.dumps(
                        {
                            "job_id": jid,
                            "owner": job.get("owner"),
                            "mode": job.get("mode"),
                            "prompt": job.get("prompt"),
                            "resolution": job.get("resolution"),
                            "duration": job.get("duration"),
                            "width": job.get("width"),
                            "height": job.get("height"),
                            "fps": job.get("fps"),
                            "output_filename": src.name,
                            "output_size_mb": job.get("output_size_mb"),
                            "created_at": job.get("created_at"),
                            "finished_at": job.get("finished_at"),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                os.replace(meta_tmp, meta_p)
                print(f"[drive-sidecar] Backed up {jid} ({sz/(1024**2):.2f} MB) -> {dst}", flush=True)
                backed += 1
        except Exception as e:
            print(f"[drive-sidecar] warning on {jid}: {e}", flush=True)

    # 2. Also back up any completed .mp4 in outputs/ not matched in state
    if OUTPUTS_DIR.is_dir():
        for mp4 in sorted(OUTPUTS_DIR.glob("*.mp4")):
            if mp4.name in seen_files:
                continue
            try:
                # Skip files modified in last 3s (still being muxed)
                if time.time() - mp4.stat().st_mtime < 3.0:
                    continue
                fallback_dir = DRIVE_OUT / "_unmapped"
                fallback_dir.mkdir(parents=True, exist_ok=True)
                dst = fallback_dir / mp4.name
                sz = mp4.stat().st_size
                if sz > 0 and not (dst.is_file() and dst.stat().st_size == sz):
                    tmp = dst.with_name(mp4.name + ".tmp")
                    shutil.copyfile(mp4, tmp)
                    os.replace(tmp, dst)
                    print(f"[drive-sidecar] Backed up {mp4.name} ({sz/(1024**2):.2f} MB) -> {dst}", flush=True)
                    backed += 1
            except Exception as e:
                print(f"[drive-sidecar] warning on {mp4.name}: {e}", flush=True)

    # 3. Mirror latest state snapshot when new backups landed
    if backed > 0 and STATE_FILE.is_file():
        try:
            st_dir = DRIVE_OUT / "_state"
            st_dir.mkdir(parents=True, exist_ok=True)
            st_dst = st_dir / "studio_state_latest.json"
            st_tmp = st_dst.with_suffix(".tmp")
            shutil.copyfile(STATE_FILE, st_tmp)
            os.replace(st_tmp, st_dst)
        except Exception:
            pass
    return backed


def main():
    print("[drive-sidecar] Started zero-restart Google Drive auto-backup watcher (15s interval).", flush=True)
    announced_mount = False
    while True:
        mounted = is_drive_mounted()
        if mounted and not announced_mount:
            announced_mount = True
            print(f"[drive-sidecar] Google Drive mount detected at {MY_DRIVE}; syncing to {DRIVE_OUT}...", flush=True)
        elif not mounted and announced_mount:
            announced_mount = False
            print("[drive-sidecar] Google Drive unmounted; waiting for mount...", flush=True)
        if mounted:
            sync_once()
        time.sleep(15)


if __name__ == "__main__":
    main()
