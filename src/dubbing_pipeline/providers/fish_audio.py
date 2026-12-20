from __future__ import annotations

import asyncio
import io
import os
import wave
from typing import Any

import httpx

from .base import TTSProvider, TTSRequest, TTSResult


class FishAudioError(RuntimeError):
    """Fish Audio API 调用异常。"""


def _probe_wav_duration(audio_bytes: bytes) -> tuple[float, int]:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            rate = wf.getframerate() or 24000
            frames = wf.getnframes()
            return round(frames / float(rate), 3), rate
    except Exception:
        return 0.0, 24000


class FishAudioProvider(TTSProvider):
    """Fish Audio v1 TTS 异步实现，带并发信号量与指数退避重试。"""

    name = "fish_audio"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        max_concurrency: int = 3,
        max_retries: int = 3,
        timeout_sec: float = 45.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = (api_key or os.environ.get("FISH_AUDIO_API_KEY") or "").strip()
        if not self.api_key or self.api_key == "your_fish_audio_api_key_here":
            raise FishAudioError(
                "缺少 FISH_AUDIO_API_KEY。请在 .env 或环境变量中配置后重试，或先使用 --provider mock 试跑。"
            )
        self.base_url = (base_url or os.environ.get("FISH_AUDIO_BASE_URL") or "https://api.fish.audio").rstrip("/")
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self.max_retries = max_retries
        self.timeout_sec = timeout_sec
        self._transport = transport

    async def synthesize(self, req: TTSRequest) -> TTSResult:
        payload: dict[str, Any] = {
            "text": req.text,
            "reference_id": req.voice_id,
            "format": req.audio_format,
            "prosody": {"speed": req.speed},
        }
        if req.extra_params:
            payload.update(req.extra_params)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/v1/tts"

        async with self._sem:
            async with httpx.AsyncClient(timeout=self.timeout_sec, transport=self._transport) as client:
                last_exc: Exception | None = None
                for attempt in range(self.max_retries + 1):
                    try:
                        resp = await client.post(url, json=payload, headers=headers)
                        if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                            await asyncio.sleep(0.5 * (2**attempt))
                            continue
                        if resp.status_code >= 400:
                            raise FishAudioError(
                                f"Fish Audio HTTP {resp.status_code} (shot={req.shot_id}): {resp.text[:300]}"
                            )
                        audio_bytes = resp.content
                        dur, sr = _probe_wav_duration(audio_bytes) if req.audio_format == "wav" else (0.0, 24000)
                        return TTSResult(
                            audio_bytes=audio_bytes,
                            audio_format=req.audio_format,
                            duration_sec=dur,
                            sample_rate=sr,
                        )
                    except httpx.HTTPError as exc:
                        last_exc = exc
                        if attempt < self.max_retries:
                            await asyncio.sleep(0.5 * (2**attempt))
                            continue
                        raise FishAudioError(f"Fish Audio 网络请求失败 (shot={req.shot_id}): {exc}") from exc

                raise FishAudioError(f"Fish Audio 重试耗尽 (shot={req.shot_id}): {last_exc}")
