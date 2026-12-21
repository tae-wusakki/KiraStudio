from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import httpx

from .base import VisualProvider, VisualRequest, VisualResult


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


class ComfyUIVisualProvider(VisualProvider):
    """本机 ComfyUI HTTP API 视觉渲染适配器（支持健康探测与 I2V 高潮短镜头任务规划）。"""

    name = "comfyui"

    def __init__(self, base_url: str | None = None, workflows: dict[str, str] | None = None) -> None:
        env_url = os.environ.get("COMFYUI_BASE_URL")
        self.base_url = (base_url or env_url or "http://127.0.0.1:8188").rstrip("/")
        self.workflows = workflows or {}

    def check_health(self, timeout_sec: float = 1.0) -> bool:
        try:
            with httpx.Client(timeout=timeout_sec) as client:
                resp = client.get(f"{self.base_url}/system_stats")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def render(self, req: VisualRequest) -> VisualResult:
        payload = build_i2v_workflow_payload(req)
        raise NotImplementedError(
            f"ComfyUI live /prompt execution requires a running server ({self.base_url}); "
            f"prepared payload cache_key={payload['cache_key']}"
        )
