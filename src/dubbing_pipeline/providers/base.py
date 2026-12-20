from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    shot_id: str
    character: str
    voice_id: str
    text: str
    emotion: str = "neutral"
    lang: str | None = None
    speed: float = 1.0
    audio_format: str = "wav"
    extra_params: dict[str, Any] = Field(default_factory=dict)


class TTSResult(BaseModel):
    audio_bytes: bytes
    audio_format: str = "wav"
    duration_sec: float = 0.0
    sample_rate: int = 24000


class TTSProvider(ABC):
    """统一 TTS 配音服务接口。"""

    name: str = "base"

    @abstractmethod
    async def synthesize(self, req: TTSRequest) -> TTSResult:
        raise NotImplementedError


class VisualRequest(BaseModel):
    """预留给第 3 周 ComfyUI 视觉渲染的标准化请求。"""

    shot_id: str
    visual_mode: str
    image_path: str | None = None
    last_image_path: str | None = None
    motion_prompt: str | None = None
    duration_sec: float = 3.0
    seed: int | None = None
    use_upscale: bool = False


class VisualResult(BaseModel):
    media_path: Path
    duration_sec: float
    cached: bool = False


class VisualProvider(ABC):
    """统一视觉渲染接口（第 3 周对接 ComfyUI API）。"""

    name: str = "base_visual"

    @abstractmethod
    async def render(self, req: VisualRequest) -> VisualResult:
        raise NotImplementedError
