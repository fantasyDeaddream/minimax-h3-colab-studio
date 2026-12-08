"""Zero-dependency Local Python Client SDK & CLI for MiniMax-H3 + Diffusion VSR Studio APIs.

Supports:
  1. MiniMax-H3 Native-Compatible API:
     - POST /v1/video_generation
     - GET  /v1/query/video_generation?task_id=...
     - GET  /v1/files/retrieve?file_id=...
     - POST /v1/files/upload
  2. Unified Diffusion Super-Resolution (SeedVR2-7B/3B, FlashVSR+, Real-ESRGAN) + RIFE v4.25 API:
     - GET  /v1/enhance/models
     - POST /v1/enhance/upload
     - POST /v1/enhance/tasks
     - GET  /v1/enhance/tasks/{task_id}
     - GET  /v1/enhance/tasks/{task_id}/download

Quick CLI Examples:
  # List available SR/VFI models on the running Colab node
  python studio/client_example.py --base-url https://xxx.trycloudflare.com --token <TOKEN> models

  # Call MiniMax-H3 Native API (Text/Image -> 2K/60FPS with SeedVR2-7B + RIFE!)
  python studio/client_example.py --base-url https://xxx.trycloudflare.com --token <TOKEN> generate \
    --prompt "Cinematic rain-soaked cyberpunk street..." --first-frame keyframe.jpg \
    --resolution 1440P --fps 60 --sr-model seedvr2_7b --out output_h3.mp4

  # Call Standalone Diffusion Super-Resolution + RIFE 60FPS API on any local MP4
  python studio/client_example.py --base-url https://xxx.trycloudflare.com --token <TOKEN> enhance \
    --input raw_clip.mp4 --sr-model seedvr2_7b --target-res 1440p --target-fps 60 \
    --sharpness 1.2 --out enhanced_2k60.mp4
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional


class StudioClient:
    """Lightweight client for MiniMax-H3 Native API + Diffusion VSR/VFI REST API.

    When pointed at a permanent zero-traffic portal (e.g. `https://minimaxh3.battlesc2.top`),
    it automatically resolves `/api/endpoint` and routes all heavy uploads/downloads directly
    to the live Colab tunnel with zero relay traffic through the portal server.
    """

    def __init__(
        self,
        base_url: str,
        token: str,
        username: str = "default",
        timeout: int = 300,
        auto_resolve: bool = True,
    ):
        self.portal_url = base_url.rstrip("/")
        self.base_url = self.portal_url
        self.token = token.strip()
        self.username = (username or "default").strip()
        self.timeout = timeout
        if auto_resolve:
            self.resolve_direct_endpoint()

    def resolve_direct_endpoint(self) -> str:
        """If `base_url` is the permanent portal, resolve live direct Colab tunnel URL."""
        url = f"{self.portal_url}/api/endpoint"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    direct = (data.get("direct_url") or "").strip().rstrip("/")
                    if data.get("online") and direct:
                        self.base_url = direct
                        print(f"[StudioClient] Resolved {self.portal_url} -> direct Colab {direct}", flush=True)
                    elif "online" in data and not data.get("online"):
                        raise RuntimeError(
                            f"Permanent portal {self.portal_url} reports Colab node offline/rebuilding: "
                            f"{data.get('status_message', 'please retry shortly')}"
                        )
        except urllib.error.HTTPError as e:
            if e.code in (404, 405):
                # Already talking directly to Colab Studio FastAPI server
                return self.base_url
            raise
        except RuntimeError:
            raise
        except Exception:
            pass
        return self.base_url

    def _headers(self, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.token}",
            "X-Studio-User": urllib.parse.quote(self.username, safe=""),
        }
        if extra:
            h.update(extra)
        return h

    def _json_request(self, method: str, path: str, payload: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = self._headers({"Content-Type": "application/json"} if data is not None else None)
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _multipart_upload(self, path: str, file_path: Path, extra_fields: Optional[dict[str, str]] = None) -> dict[str, Any]:
        boundary = f"----StudioBoundary{uuid.uuid4().hex}"
        chunks: list[bytes] = []
        if extra_fields:
            for k, v in extra_fields.items():
                chunks.append(
                    f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
                )
        ctype = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        chunks.append(
            (
                f"--{boundary}\r\n"
                f"Content-Disposition: form-data; name=\"file\"; filename=\"{file_path.name}\"\r\n"
                f"Content-Type: {ctype}\r\n\r\n"
            ).encode("utf-8")
        )
        chunks.append(file_path.read_bytes())
        chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(chunks)

        url = f"{self.base_url}{path}"
        headers = self._headers({"Content-Type": f"multipart/form-data; boundary={boundary}"})
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=max(self.timeout, 600)) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def download_url(self, url_or_path: str, dest: Path) -> Path:
        url = url_or_path if url_or_path.startswith("http") else f"{self.base_url}{url_or_path}"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(req, timeout=max(self.timeout, 600)) as resp, open(dest, "wb") as out:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
        return dest

    # ---- MiniMax-H3 Native-Compatible API ----

    def h3_upload_file(self, file_path: Path, kind: Optional[str] = None) -> str:
        fields = {"kind": kind} if kind else None
        res = self._multipart_upload("/v1/files/upload", file_path, extra_fields=fields)
        return res["file"]["file_id"]

    def h3_generate_video(
        self,
        prompt: str,
        *,
        first_frame: Optional[str] = None,
        last_frame: Optional[str] = None,
        duration: int = 5,
        resolution: str = "768P",
        aspect_ratio: str = "16:9",
        fps: int = 24,
        sr_model: str = "seedvr2_7b",
        vfi_model: str = "rife",
        sharpness: float = 1.0,
        steps: Optional[int] = None,
        seed: int = -1,
        save_to_drive: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": "MiniMax-H3",
            "prompt": prompt,
            "duration": duration,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "fps": fps,
            "seed": seed,
            "save_to_drive": save_to_drive,
        }
        if steps:
            payload["steps"] = steps
        if first_frame:
            p = Path(first_frame)
            payload["first_frame_image"] = self._encode_or_pass_media(p) if p.is_file() else first_frame
        if last_frame:
            p = Path(last_frame)
            payload["last_frame_image"] = self._encode_or_pass_media(p) if p.is_file() else last_frame
        want_sr = sr_model != "none" and resolution.upper() not in ("480P", "768P")
        want_vfi = vfi_model != "none" and fps > 24
        if want_sr or want_vfi:
            payload["postprocess"] = {
                "target_resolution": resolution.lower() if want_sr else "native",
                "target_fps": fps if want_vfi else 24,
                "sr_model": sr_model if want_sr else "none",
                "vfi_model": vfi_model if want_vfi else "none",
                "sharpness": sharpness,
            }
        return self._json_request("POST", "/v1/video_generation", payload)

    def h3_wait_and_download(self, task_id: str, out_path: Path, poll_sec: float = 3.0) -> Path:
        q = urllib.parse.urlencode({"task_id": task_id})
        while True:
            st = self._json_request("GET", f"/v1/query/video_generation?{q}")
            status = st["status"]
            print(
                f"[H3 {task_id}] status={status} progress={st.get('progress', 0)}% | {st.get('stage_message', '')}",
                flush=True,
            )
            if status == "Success":
                file_id = st["file_id"]
                fq = urllib.parse.urlencode({"file_id": file_id})
                meta = self._json_request("GET", f"/v1/files/retrieve?{fq}")
                dl_url = meta["file"]["download_url"]
                return self.download_url(dl_url, out_path)
            if status == "Fail":
                raise RuntimeError(f"H3 task failed: {st.get('error') or st.get('stage_message')}")
            time.sleep(poll_sec)

    # ---- Unified Diffusion VSR + RIFE Enhance API ----

    def enhance_models(self) -> dict[str, Any]:
        return self._json_request("GET", "/v1/enhance/models")

    def enhance_upload(self, video_path: Path) -> dict[str, Any]:
        return self._multipart_upload("/v1/enhance/upload", video_path)

    def enhance_create_task(
        self,
        *,
        input_file_id: Optional[str] = None,
        input_url: Optional[str] = None,
        sr_model: str = "seedvr2_7b",
        target_resolution: str = "1440p",
        vfi_model: str = "rife",
        target_fps: int = 60,
        sharpness: float = 1.0,
        color_correction: str = "lab",
        batch_size: int = 0,
        seed: int = 42,
        save_to_drive: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "input_file_id": input_file_id,
            "input_url": input_url,
            "sr_model": sr_model,
            "target_resolution": target_resolution,
            "vfi_model": vfi_model,
            "target_fps": target_fps,
            "sharpness": sharpness,
            "color_correction": color_correction,
            "batch_size": batch_size,
            "seed": seed,
            "save_to_drive": save_to_drive,
        }
        return self._json_request("POST", "/v1/enhance/tasks", payload)

    def enhance_wait_and_download(self, task_id: str, out_path: Path, poll_sec: float = 2.5) -> Path:
        while True:
            st = self._json_request("GET", f"/v1/enhance/tasks/{task_id}")
            status = st["status"]
            print(
                f"[Enhance {task_id}] status={status} progress={st.get('progress', 0)}% | {st.get('stage_message', '')}",
                flush=True,
            )
            if status == "completed":
                dl_url = st["output"]["download_url"]
                return self.download_url(dl_url, out_path)
            if status in ("failed", "cancelled"):
                raise RuntimeError(f"Enhance task {status}: {st.get('error') or st.get('stage_message')}")
            time.sleep(poll_sec)

    @staticmethod
    def _encode_or_pass_media(path: Path) -> str:
        mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"


def main():
    ap = argparse.ArgumentParser(description="Local CLI Client for MiniMax-H3 + Diffusion VSR Studio")
    ap.add_argument("--base-url", required=True, help="Studio URL, e.g. https://xxx.trycloudflare.com or http://127.0.0.1:7860")
    ap.add_argument("--token", required=True, help="Session Bearer TOKEN")
    ap.add_argument("--user", default="default", help="Username for isolated workspace/gallery (X-Studio-User)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="List available SR/VFI models and GPU status")

    g = sub.add_parser("generate", help="Call MiniMax-H3 Native API (/v1/video_generation)")
    g.add_argument("--prompt", required=True)
    g.add_argument("--first-frame", default=None)
    g.add_argument("--last-frame", default=None)
    g.add_argument("--duration", type=int, default=5)
    g.add_argument("--resolution", default="768P")
    g.add_argument("--aspect-ratio", default="16:9")
    g.add_argument("--fps", type=int, default=24)
    g.add_argument("--sr-model", default="seedvr2_7b")
    g.add_argument("--vfi-model", default="rife")
    g.add_argument("--sharpness", type=float, default=1.0)
    g.add_argument("--steps", type=int, default=None)
    g.add_argument("--seed", type=int, default=-1)
    g.add_argument("--out", default="h3_output.mp4")

    e = sub.add_parser("enhance", help="Call Unified Diffusion VSR + RIFE API (/v1/enhance/tasks)")
    e.add_argument("--input", required=True, help="Local MP4 path or http(s) URL")
    e.add_argument("--sr-model", default="seedvr2_7b")
    e.add_argument("--target-res", default="1440p")
    e.add_argument("--vfi-model", default="rife")
    e.add_argument("--target-fps", type=int, default=60)
    e.add_argument("--sharpness", type=float, default=1.0)
    e.add_argument("--color-correction", default="lab")
    e.add_argument("--out", default="enhanced_output.mp4")

    args = ap.parse_args()
    client = StudioClient(args.base_url, args.token, username=args.user)

    if args.cmd == "models":
        print(json.dumps(client.enhance_models(), ensure_ascii=False, indent=2))
    elif args.cmd == "generate":
        res = client.h3_generate_video(
            args.prompt,
            first_frame=args.first_frame,
            last_frame=args.last_frame,
            duration=args.duration,
            resolution=args.resolution,
            aspect_ratio=args.aspect_ratio,
            fps=args.fps,
            sr_model=args.sr_model,
            vfi_model=args.vfi_model,
            sharpness=args.sharpness,
            steps=args.steps,
            seed=args.seed,
        )
        print(f"Submitted H3 task: {res['task_id']}", flush=True)
        saved = client.h3_wait_and_download(res["task_id"], Path(args.out))
        print(f"Saved H3 video -> {saved}", flush=True)
    elif args.cmd == "enhance":
        if args.input.startswith("http://") or args.input.startswith("https://"):
            task = client.enhance_create_task(
                input_url=args.input,
                sr_model=args.sr_model,
                target_resolution=args.target_res,
                vfi_model=args.vfi_model,
                target_fps=args.target_fps,
                sharpness=args.sharpness,
                color_correction=args.color_correction,
            )
        else:
            up = client.enhance_upload(Path(args.input))
            print(f"Uploaded {up['filename']} -> file_id={up['file_id']}", flush=True)
            task = client.enhance_create_task(
                input_file_id=up["file_id"],
                sr_model=args.sr_model,
                target_resolution=args.target_res,
                vfi_model=args.vfi_model,
                target_fps=args.target_fps,
                sharpness=args.sharpness,
                color_correction=args.color_correction,
            )
        print(f"Submitted Enhance task: {task['task_id']}", flush=True)
        saved = client.enhance_wait_and_download(task["task_id"], Path(args.out))
        print(f"Saved Enhanced video -> {saved}", flush=True)


if __name__ == "__main__":
    main()
