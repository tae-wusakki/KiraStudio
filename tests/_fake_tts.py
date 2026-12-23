from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path
from typing import Any

from dubbing_pipeline.providers import TTSProvider, TTSRequest, TTSResult


class FakeTestTTSProvider(TTSProvider):
    """Test-only deterministic WAV generator (lives strictly in tests/, never in src/)."""

    name = "fake_test"

    def __init__(self, provider_name: str = "edge_tts", sample_rate: int = 24000) -> None:
        self.name = provider_name
        self.sample_rate = sample_rate

    async def synthesize(self, req: TTSRequest) -> TTSResult:
        dur = round(min(max(0.4, len(req.text) * 0.08) / max(0.25, req.speed), 3.0), 3)
        n = int(self.sample_rate * dur)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            frames = bytearray()
            for i in range(n):
                val = int(1800 * math.sin(2.0 * math.pi * 440.0 * i / self.sample_rate))
                frames.extend(struct.pack("<h", val))
            wf.writeframes(bytes(frames))
        return TTSResult(
            audio_bytes=buf.getvalue(),
            audio_format="wav",
            duration_sec=dur,
            sample_rate=self.sample_rate,
        )


def make_fake_tts_factory(provider_name: str, settings: Any, voice_refs_path: Path) -> FakeTestTTSProvider:
    return FakeTestTTSProvider(provider_name=provider_name)
