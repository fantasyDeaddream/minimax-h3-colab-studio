"""Download both native MiniMax-H3 BF16 workflows (FL2VA + Ref2VA, diffusers layout, ~196 GB)
directly from Hugging Face to Google Drive via Colab CPU (0 local traffic).

Features:
- Downloads only the non-duplicated native BF16 diffusers layout containing BOTH
  FL2VA/T2VA (`transformer/`) and Ref2VA (`transformer_ref/`) sharing `text_encoder/`,
  `vae/`, and `audio_vae/` (~195.9 GB total, 73 files).
- Shard-by-shard staging + immediate cleanup so local staging stays < 6 GB.
- Automatic disk-space backpressure guard so DriveFS upload cache never fills `/`.
- Full resumability: skips files already present in Drive with exact expected byte size.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
try:
    import hf_transfer  # noqa: F401
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
except ImportError:
    pass

from huggingface_hub import hf_hub_download

REPO_ID = "MiniMaxAI/MiniMax-H3"
DRIVE_DEST = Path("/content/drive/MyDrive/MiniMax-H3")
STAGE_DIR = Path("/tmp/minimax_h3_stage")
LOG_FILE = Path("/content/download.log")


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass

# Keep only the unified diffusers native BF16 layout (both FL2VA + Ref2VA)
INCLUDE_PREFIXES = (
    "text_encoder/",
    "transformer/",
    "transformer_ref/",
    "vae/",
    "audio_vae/",
    "processor/",
    "tokenizer/",
    "scheduler/",
    "audio_scheduler/",
)
INCLUDE_EXACT = {
    "model_index.json",
    "modular_model_index.json",
    "README.md",
    "LICENSE",
}

MIN_FREE_GB = 60.0        # Pause and let DriveFS drain cache if free space < 60 GB
RESUME_FREE_GB = 120.0    # Resume once DriveFS drains back above 120 GB


def get_free_gb(path="/") -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def fetch_repo_manifest() -> list[tuple[str, int]]:
    url = f"https://huggingface.co/api/models/{REPO_ID}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    files: list[tuple[str, int]] = []
    for item in data.get("siblings", []):
        rfilename = item["rfilename"]
        size = int(item.get("size", 0))
        if rfilename in INCLUDE_EXACT or rfilename.startswith(INCLUDE_PREFIXES):
            files.append((rfilename, size))

    # Download tiny config/json files first, then shards in deterministic order
    files.sort(key=lambda x: (x[1] > 50 * 1024 * 1024, x[0]))
    return files


def wait_for_drivefs_drain():
    free_gb = get_free_gb("/")
    if free_gb >= MIN_FREE_GB:
        return
    log(
        f"[backpressure] Free disk {free_gb:.1f} GB < {MIN_FREE_GB:.0f} GB; "
        f"waiting for DriveFS upload queue to drain..."
    )
    os.sync()
    waited = 0
    while True:
        time.sleep(15)
        waited += 15
        free_gb = get_free_gb("/")
        log(f"  [backpressure] {waited}s elapsed, free disk: {free_gb:.1f} GB")
        if free_gb >= RESUME_FREE_GB:
            log("[backpressure] Disk space recovered, resuming.")
            break
        if waited >= 1800 and free_gb >= 25.0:
            log("[backpressure] Max wait reached with safe headroom, resuming cautiously.")
            break


def main():
    if not Path("/content/drive/MyDrive").exists():
        log("ERROR: /content/drive/MyDrive is not mounted!")
        sys.exit(1)

    DRIVE_DEST.mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    manifest = fetch_repo_manifest()
    total_bytes = sum(sz for _, sz in manifest)
    log(
        f"[init] Repo {REPO_ID}: {len(manifest)} files, "
        f"total {total_bytes / (1024 ** 3):.2f} GB -> {DRIVE_DEST} "
        f"(HF_TRANSFER={os.environ.get('HF_HUB_ENABLE_HF_TRANSFER', '0')}, "
        f"HF_XET_HP={os.environ.get('HF_XET_HIGH_PERFORMANCE', '0')})"
    )

    done_bytes = 0
    skipped = 0
    downloaded = 0
    t_start = time.time()

    for idx, (rel_path, expected_size) in enumerate(manifest, 1):
        dst = DRIVE_DEST / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)

        if dst.exists() and dst.stat().st_size == expected_size:
            skipped += 1
            done_bytes += expected_size
            if expected_size > 100 * 1024 * 1024 or idx == len(manifest):
                log(
                    f"[{idx}/{len(manifest)}] SKIP (exists, {expected_size/1024**3:.2f} GB): {rel_path}"
                )
            continue

        wait_for_drivefs_drain()

        # Clean staging directory before downloading the next file
        shutil.rmtree(STAGE_DIR, ignore_errors=True)
        STAGE_DIR.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=rel_path,
            local_dir=str(STAGE_DIR),
            cache_dir=str(STAGE_DIR / ".cache"),
        )
        dl_sec = max(time.time() - t0, 0.01)

        src = Path(local_path)
        actual_size = src.stat().st_size
        if expected_size > 0 and actual_size != expected_size:
            raise RuntimeError(
                f"Size mismatch for {rel_path}: got {actual_size}, expected {expected_size}"
            )

        # Write atomically via temp file in destination directory
        tmp_dst = dst.with_name(dst.name + ".downloading")
        t1 = time.time()
        shutil.copyfile(src, tmp_dst)
        os.replace(tmp_dst, dst)
        cp_sec = max(time.time() - t1, 0.01)

        # Immediately purge local staged copy & HF cache
        shutil.rmtree(STAGE_DIR, ignore_errors=True)
        STAGE_DIR.mkdir(parents=True, exist_ok=True)

        downloaded += 1
        done_bytes += actual_size
        mb = actual_size / (1024 ** 2)
        pct = (done_bytes / total_bytes * 100.0) if total_bytes else 100.0
        elapsed_min = (time.time() - t_start) / 60.0
        free_gb = get_free_gb("/")
        log(
            f"[{idx}/{len(manifest)}] OK {rel_path} "
            f"({mb:.1f} MB | HF {mb/dl_sec:.1f} MB/s | Drive {mb/cp_sec:.1f} MB/s | "
            f"Total {done_bytes/1024**3:.2f}/{total_bytes/1024**3:.2f} GB [{pct:.1f}%] | "
            f"Free {free_gb:.1f} GB | {elapsed_min:.1f}m)"
        )

    os.sync()
    log(
        f"[copy-done] All {len(manifest)} files copied into {DRIVE_DEST} "
        f"(downloaded={downloaded}, skipped={skipped}, total={done_bytes/1024**3:.2f} GB). "
        f"Flushing DriveFS to Google Drive cloud..."
    )
    try:
        from google.colab import drive
        drive.flush_and_unmount()
        log("[DONE] DriveFS flush_and_unmount() completed cleanly!")
    except Exception as e:
        log(f"[warn] drive.flush_and_unmount() raised: {e}; waiting 30s after os.sync()")
        os.sync()
        time.sleep(30)
        log("[DONE] Finished after sync.")


if __name__ == "__main__":
    main()
