from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

import httpx

from .base import VisualProvider, VisualRequest, VisualResult
from .comfyui_workflows import (
    DEFAULT_ANIME_UPSCALE_MODEL,
    DEFAULT_MINIMAX_H3_AUDIO_VAE,
    DEFAULT_MINIMAX_H3_CLIP,
    DEFAULT_MINIMAX_H3_LORA_4STEP,
    DEFAULT_MINIMAX_H3_LORA_8STEP,
    DEFAULT_MINIMAX_H3_UNET,
    DEFAULT_MINIMAX_H3_VIDEO_VAE,
    DEFAULT_SDXL_NEGATIVE,
    align_minimax_h3_frames,
    build_minimax_h3_i2v_workflow,
    build_sdxl_i2i_workflow,
    build_sdxl_t2i_workflow,
)

__all__ = [
    "ComfyUIError",
    "ComfyUIVisualProvider",
    "DEFAULT_ANIME_UPSCALE_MODEL",
    "DEFAULT_MINIMAX_H3_AUDIO_VAE",
    "DEFAULT_MINIMAX_H3_CLIP",
    "DEFAULT_MINIMAX_H3_LORA_4STEP",
    "DEFAULT_MINIMAX_H3_LORA_8STEP",
    "DEFAULT_MINIMAX_H3_UNET",
    "DEFAULT_MINIMAX_H3_VIDEO_VAE",
    "DEFAULT_SDXL_NEGATIVE",
    "align_minimax_h3_frames",
    "build_i2v_workflow_payload",
    "build_minimax_h3_i2v_workflow",
    "build_sdxl_i2i_workflow",
    "build_sdxl_t2i_workflow",
    "build_visual_cache_key",
    "find_output_media",
    "plan_highlight_jobs",
]


class ComfyUIError(RuntimeError):
    """Structured error raised when communicating with local ComfyUI HTTP API."""

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        hint: str = "",
        code: str = "comfyui_error",
    ) -> None:
        super().__init__(message)
        self.reason = reason or message
        self.hint = hint
        self.code = code


def _hash_file_head_tail(path_str: str | None) -> str:
    if not path_str:
        return "none"
    p = Path(path_str)
    if not p.exists():
        return f"missing:{path_str}"
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def build_visual_cache_key(req: VisualRequest, workflow_id: str = "minimax_h3_i2v") -> str:
    """计算独立视觉缓存键：仅修改台词停顿或 BGM 时不重跑 ComfyUI 渲染。"""
    payload = {
        "workflow_id": workflow_id,
        "visual_mode": req.visual_mode,
        "image_hash": _hash_file_head_tail(req.image_path),
        "last_image_hash": _hash_file_head_tail(req.last_image_path),
        "motion_prompt": req.motion_prompt or "",
        "duration_sec": round(req.duration_sec, 2),
        "seed": req.seed,
        "use_upscale": req.use_upscale,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def build_i2v_workflow_payload(
    req: VisualRequest,
    workflow_id: str = "minimax_h3_i2v",
) -> dict[str, Any]:
    """生成标准化 ComfyUI I2V 高潮短镜头混剪任务载荷。"""
    cache_key = build_visual_cache_key(req, workflow_id=workflow_id)
    return {
        "workflow_id": workflow_id,
        "cache_key": cache_key,
        "inputs": {
            "shot_id": req.shot_id,
            "visual_mode": req.visual_mode,
            "first_frame": req.image_path,
            "last_frame": req.last_image_path,
            "motion_prompt": req.motion_prompt or "",
            "duration_sec": round(float(req.duration_sec), 2),
            "seed": req.seed,
            "enable_2x_upscale": bool(req.use_upscale),
        },
    }


def plan_highlight_jobs(
    manifest: dict[str, Any] | str | Path,
    workflow_id: str = "minimax_h3_i2v",
) -> list[dict[str, Any]]:
    """从 manifest.json 提取全部 comfy_i2v 高潮短镜头，输出带时间轴位置的混剪任务队列。"""
    if isinstance(manifest, (str, Path)):
        data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    else:
        data = manifest

    jobs: list[dict[str, Any]] = []
    for shot in data.get("shots") or []:
        if shot.get("visual_mode") != "comfy_i2v":
            continue
        req = VisualRequest(
            shot_id=str(shot["shot_id"]),
            visual_mode="comfy_i2v",
            image_path=shot.get("image_path"),
            motion_prompt=shot.get("motion_prompt"),
            duration_sec=float(shot.get("duration_sec", 3.0)) + float(shot.get("pause_after", 0.0)),
            use_upscale=bool(shot.get("use_upscale", False)),
        )
        jobs.append(
            {
                "shot_id": req.shot_id,
                "timeline_start_sec": float(shot.get("timeline_start_sec", 0.0)),
                "timeline_end_sec": float(shot.get("timeline_end_sec", 0.0)),
                "workflow_payload": build_i2v_workflow_payload(req, workflow_id=workflow_id),
            }
        )
    return jobs


def find_output_media(history_entry: dict[str, Any]) -> list[dict[str, str]]:
    """Extract downloadable image/video entries from a ComfyUI ``/history/{id}`` record."""
    outputs = history_entry.get("outputs") or {}
    if not isinstance(outputs, dict):
        return []
    found: list[dict[str, str]] = []
    for node_id, node_out in outputs.items():
        if not isinstance(node_out, dict):
            continue
        for key in ("videos", "images", "gifs", "audio"):
            items = node_out.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or not item.get("filename"):
                    continue
                found.append(
                    {
                        "node_id": str(node_id),
                        "media_key": key,
                        "filename": str(item["filename"]),
                        "subfolder": str(item.get("subfolder") or ""),
                        "type": str(item.get("type") or "output"),
                    }
                )
    return found


def _summarize_gpu_info(stats: dict[str, Any]) -> dict[str, Any] | None:
    devices = stats.get("devices")
    if not isinstance(devices, list) or not devices:
        return None
    dev = devices[0] if isinstance(devices[0], dict) else None
    if not dev:
        return None
    vram_total = int(dev.get("vram_total") or 0)
    vram_free = int(dev.get("vram_free") or 0)
    return {
        "name": str(dev.get("name") or "unknown"),
        "type": str(dev.get("type") or ""),
        "vram_total_mb": round(vram_total / (1024 * 1024)),
        "vram_free_mb": round(vram_free / (1024 * 1024)),
    }


class ComfyUIVisualProvider(VisualProvider):
    """本机 ComfyUI HTTP API 视觉渲染适配器（支持健康探测、底模查询、上传、提交与拉取产物）。"""

    name = "comfyui"

    def __init__(self, base_url: str | None = None, workflows: dict[str, str] | None = None) -> None:
        env_url = os.environ.get("COMFYUI_BASE_URL")
        self.base_url = (base_url or env_url or "http://127.0.0.1:8188").rstrip("/")
        self.workflows = workflows or {}

    def _client(self, timeout_sec: float) -> httpx.Client:
        return httpx.Client(timeout=timeout_sec, trust_env=False)

    def check_health(self, timeout_sec: float = 1.0) -> bool:
        try:
            with self._client(timeout_sec) as client:
                resp = client.get(f"{self.base_url}/system_stats")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def get_system_stats(self, timeout_sec: float = 2.0) -> dict[str, Any]:
        """Probe ``GET /system_stats`` and return normalized online status, GPU and VRAM info."""
        try:
            with self._client(timeout_sec) as client:
                resp = client.get(f"{self.base_url}/system_stats")
                resp.raise_for_status()
                raw = resp.json()
        except (httpx.HTTPError, ValueError):
            return {
                "online": False,
                "base_url": self.base_url,
                "gpu": None,
                "system": None,
            }
        if not isinstance(raw, dict):
            return {
                "online": False,
                "base_url": self.base_url,
                "gpu": None,
                "system": None,
            }
        return {
            "online": True,
            "base_url": self.base_url,
            "gpu": _summarize_gpu_info(raw),
            "system": raw.get("system") if isinstance(raw.get("system"), dict) else None,
        }

    def list_checkpoints(self, timeout_sec: float = 3.0) -> list[str]:
        """Fetch installed checkpoint filenames from ``CheckpointLoaderSimple``; returns [] when offline."""
        try:
            with self._client(timeout_sec) as client:
                resp = client.get(f"{self.base_url}/object_info/CheckpointLoaderSimple")
                resp.raise_for_status()
                raw = resp.json()
        except (httpx.HTTPError, ValueError):
            return []
        try:
            opts = raw["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
        except (KeyError, IndexError, TypeError):
            return []
        if not isinstance(opts, list):
            return []
        return [str(x) for x in opts if x]

    def upload_image(
        self,
        local_path: str | Path,
        *,
        overwrite: bool = True,
        timeout_sec: float = 30.0,
    ) -> str:
        """Upload a local image to ComfyUI ``input/`` via ``POST /upload/image``."""
        p = Path(local_path)
        if not p.is_file():
            raise ComfyUIError(
                f"参考图不存在：{p.name}",
                reason=f"找不到待上传的参考图文件：{p.name}",
                hint="请先在「舞台素材」页确认参考图已就绪。",
                code="image_missing",
            )
        ext = p.suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }
        mime = mime_map.get(ext, "application/octet-stream")
        try:
            with self._client(timeout_sec) as client:
                with p.open("rb") as fh:
                    resp = client.post(
                        f"{self.base_url}/upload/image",
                        files={"image": (p.name, fh, mime)},
                        data={"overwrite": "true" if overwrite else "false", "type": "input"},
                    )
                resp.raise_for_status()
                data = resp.json()
        except httpx.ConnectError as exc:
            raise ComfyUIError(
                "无法连接本地 ComfyUI 服务",
                reason=f"连接 {self.base_url}/upload/image 失败。",
                hint="请先启动本机 ComfyUI 服务（默认端口 8188）后重试。",
                code="comfyui_offline",
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ComfyUIError(
                f"上传参考图到 ComfyUI 失败：{exc}",
                reason=f"POST /upload/image 返回异常：{exc}",
                hint="请检查 ComfyUI 服务日志与参考图格式后重试。",
                code="upload_failed",
            ) from exc
        name = str(data.get("name") or "") if isinstance(data, dict) else ""
        if not name:
            raise ComfyUIError(
                "ComfyUI 未返回上传后的文件名",
                reason="/upload/image 响应缺少 name 字段。",
                hint="请检查 ComfyUI 版本或服务日志。",
                code="upload_invalid_response",
            )
        subfolder = str(data.get("subfolder") or "").strip("/")
        return f"{subfolder}/{name}" if subfolder else name

    def queue_prompt(
        self,
        prompt_dict: dict[str, Any],
        *,
        client_id: str | None = None,
        timeout_sec: float = 15.0,
    ) -> str:
        """Submit an API-format workflow dict via ``POST /prompt`` and return ``prompt_id``."""
        cid = client_id or uuid.uuid4().hex
        try:
            with self._client(timeout_sec) as client:
                resp = client.post(
                    f"{self.base_url}/prompt",
                    json={"prompt": prompt_dict, "client_id": cid},
                )
                if resp.status_code >= 400:
                    detail = resp.text[:400]
                    raise ComfyUIError(
                        f"ComfyUI 拒绝工作流 (HTTP {resp.status_code})",
                        reason=f"POST /prompt 返回 {resp.status_code}：{detail}",
                        hint="请确认所选底模/LoRA 已安装且 ComfyUI 节点版本匹配。",
                        code="prompt_rejected",
                    )
                data = resp.json()
        except ComfyUIError:
            raise
        except httpx.ConnectError as exc:
            raise ComfyUIError(
                "无法连接本地 ComfyUI 服务",
                reason=f"连接 {self.base_url}/prompt 失败。",
                hint="请先启动本机 ComfyUI 服务（默认端口 8188）后重试。",
                code="comfyui_offline",
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ComfyUIError(
                f"提交 ComfyUI 任务失败：{exc}",
                reason=f"POST /prompt 请求异常：{exc}",
                hint="请检查 ComfyUI 服务状态与网络配置后重试。",
                code="prompt_failed",
            ) from exc
        prompt_id = str(data.get("prompt_id") or "") if isinstance(data, dict) else ""
        if not prompt_id:
            raise ComfyUIError(
                "ComfyUI 未返回 prompt_id",
                reason="/prompt 响应中缺少 prompt_id 字段。",
                hint="请检查 ComfyUI 服务日志。",
                code="prompt_invalid_response",
            )
        return prompt_id

    def get_queue(self, timeout_sec: float = 5.0) -> dict[str, Any]:
        """Fetch running/pending queues from ``GET /queue``."""
        try:
            with self._client(timeout_sec) as client:
                resp = client.get(f"{self.base_url}/queue")
                resp.raise_for_status()
                raw = resp.json()
        except (httpx.HTTPError, ValueError):
            return {"queue_running": [], "queue_pending": []}
        if not isinstance(raw, dict):
            return {"queue_running": [], "queue_pending": []}
        return {
            "queue_running": list(raw.get("queue_running") or []),
            "queue_pending": list(raw.get("queue_pending") or []),
        }

    def poll_history(self, prompt_id: str, timeout_sec: float = 10.0) -> dict[str, Any] | None:
        """Query ``GET /history/{prompt_id}``; returns the job entry dict when available else None."""
        try:
            with self._client(timeout_sec) as client:
                resp = client.get(f"{self.base_url}/history/{prompt_id}")
                resp.raise_for_status()
                raw = resp.json()
        except (httpx.HTTPError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        entry = raw.get(prompt_id)
        return entry if isinstance(entry, dict) else None

    def download_output(
        self,
        filename: str,
        *,
        subfolder: str = "",
        output_type: str = "output",
        dest_path: str | Path,
        timeout_sec: float = 60.0,
    ) -> Path:
        """Download a generated output file from ``GET /view`` and write it atomically to ``dest_path``."""
        params = {
            "filename": filename,
            "subfolder": subfolder,
            "type": output_type,
        }
        try:
            with self._client(timeout_sec) as client:
                resp = client.get(f"{self.base_url}/view", params=params)
                resp.raise_for_status()
                data = resp.content
        except (httpx.HTTPError,) as exc:
            raise ComfyUIError(
                f"从 ComfyUI 下载产物失败：{exc}",
                reason=f"GET /view?filename={filename} 失败：{exc}",
                hint="请确认 ComfyUI 输出文件仍存在且服务未中断。",
                code="download_failed",
            ) from exc
        if not data:
            raise ComfyUIError(
                "ComfyUI 返回了空产物文件",
                reason=f"GET /view?filename={filename} 返回 0 字节。",
                hint="请检查 ComfyUI 日志确认生成是否完整。",
                code="empty_output",
            )
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        return dest

    async def render(self, req: VisualRequest) -> VisualResult:
        payload = build_i2v_workflow_payload(req)
        raise NotImplementedError(
            f"ComfyUI live /prompt execution requires a running server ({self.base_url}); "
            f"prepared payload cache_key={payload['cache_key']}"
        )
