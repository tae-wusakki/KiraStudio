from __future__ import annotations

import hashlib
import json
from pathlib import Path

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


class ComfyUIVisualProvider(VisualProvider):
    """本机 ComfyUI HTTP/WebSocket 视觉渲染器（第 3 周正式接入）。

    接入方式：
    1. 在 ComfyUI Dev Mode 下将 `video_minimax_h3_i2v.json` 导出为 API Format，
       存入 `configs/workflows/minimax_h3_i2v_api.json`。
    2. render() 读取对应模板，动态替换首帧、prompt、duration(audio_duration_sec)、
       noise_seed 与 enable_2x_upscale 后提交至 `{base_url}/prompt`，并轮询 `/history`。
    """

    name = "comfyui"

    def __init__(self, base_url: str = "http://127.0.0.1:8000", workflows: dict[str, str] | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.workflows = workflows or {}

    async def render(self, req: VisualRequest) -> VisualResult:
        raise NotImplementedError("ComfyUI API execution scheduled for Week 3")
