from __future__ import annotations

import io
import math
import struct
import wave

from .base import TTSProvider, TTSRequest, TTSResult


class MockTTSProvider(TTSProvider):
    """本地免 Key 测试用配音 Provider：输出标准 16-bit 24kHz PCM WAV。"""

    name = "mock"

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate

    async def synthesize(self, req: TTSRequest) -> TTSResult:
        base_dur = max(0.8, len(req.text) * 0.12) / max(0.25, req.speed)
        duration_sec = round(min(base_dur, 12.0), 3)
        n_frames = int(self.sample_rate * duration_sec)

        # 生成极轻柔的正弦提示音（便于在播放器确认生成有效且不刺耳）
        freq = 330.0 + (hash(req.character) % 5) * 45.0
        amp = 2200
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            frames = bytearray()
            for i in range(n_frames):
                # 前后做 30ms 淡入淡出避免爆音
                env = min(1.0, i / 720.0, (n_frames - i) / 720.0)
                val = int(amp * env * math.sin(2.0 * math.pi * freq * i / self.sample_rate))
                frames.extend(struct.pack("<h", val))
            wf.writeframes(bytes(frames))

        return TTSResult(
            audio_bytes=buf.getvalue(),
            audio_format="wav",
            duration_sec=duration_sec,
            sample_rate=self.sample_rate,
        )
