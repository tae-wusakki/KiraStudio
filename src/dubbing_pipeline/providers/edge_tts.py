from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .base import TTSProvider, TTSRequest, TTSResult

DEFAULT_EDGE_VOICES: list[dict[str, str]] = [
    {"id": "zh-CN-XiaoxiaoNeural", "label": "晓晓（中文女声 · 通用）", "lang": "zh"},
    {"id": "zh-CN-YunxiNeural", "label": "云希（中文男声 · 通用）", "lang": "zh"},
    {"id": "zh-CN-XiaoyiNeural", "label": "晓伊（中文女声 · 活泼）", "lang": "zh"},
    {"id": "ja-JP-NanamiNeural", "label": "Nanami（日文女声 · 通用）", "lang": "ja"},
    {"id": "ja-JP-KeitaNeural", "label": "Keita（日文男声 · 通用）", "lang": "ja"},
    {"id": "en-US-AriaNeural", "label": "Aria（英文女声 · 通用）", "lang": "en"},
]

_VALID_VOICE_IDS = {v["id"] for v in DEFAULT_EDGE_VOICES}


class EdgeTTSError(RuntimeError):
    """Edge TTS 调用异常，附带可读原因与下一步修复建议。"""

    def __init__(self, message: str, *, reason: str = "", hint: str = "", code: str = "edge_tts_error") -> None:
        super().__init__(message)
        self.reason = reason or message
        self.hint = hint
        self.code = code


def _rate_from_speed(speed: float) -> str:
    pct = int(round((max(0.5, min(2.0, float(speed))) - 1.0) * 100))
    return f"+{pct}%" if pct >= 0 else f"{pct}%"


def _pick_voice(req: TTSRequest, default_voice: str) -> str:
    extra: dict[str, Any] = req.extra_params or {}
    explicit = str(extra.get("edge_voice") or "").strip()
    if explicit:
        return explicit
    if req.lang and req.lang.lower().startswith("ja"):
        return "ja-JP-NanamiNeural"
    if req.lang and req.lang.lower().startswith("en"):
        return "en-US-AriaNeural"
    # Fallback: detect Japanese kana quickly without importing GPT-SoVITS
    has_kana = any("\u3040" <= ch <= "\u30ff" for ch in req.text)
    if has_kana:
        return "ja-JP-NanamiNeural"
    return default_voice if default_voice in _VALID_VOICE_IDS or default_voice else "zh-CN-XiaoxiaoNeural"


class EdgeTTSProvider(TTSProvider):
    """免费在线通用语音入门引擎（需联网，非本地角色克隆 AI）。"""

    name = "edge_tts"

    def __init__(self, default_voice: str = "zh-CN-XiaoxiaoNeural", sample_rate: int = 24000) -> None:
        self.default_voice = default_voice
        self.sample_rate = sample_rate

    async def synthesize(self, req: TTSRequest) -> TTSResult:
        try:
            import edge_tts  # type: ignore[import-not-found]
        except ImportError as exc:
            raise EdgeTTSError(
                "未安装 edge-tts，无法使用 Edge TTS 在线语音",
                reason="当前 Python 环境缺少可选依赖包 edge-tts。",
                hint="请执行 `pip install edge-tts`（或 `pip install -e \".[edge]\"`）后重试；或切换到本地 GPT-SoVITS。",
                code="edge_tts_missing",
            ) from exc

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise EdgeTTSError(
                "未检测到 FFmpeg，无法将 Edge TTS 音频转为管线所需的 .wav",
                reason="系统 PATH 中找不到 ffmpeg 可执行文件。",
                hint="请先安装 FFmpeg 并加入系统 PATH（Windows 可用 `winget install Gyan.FFmpeg`），或切换到本地 GPT-SoVITS。",
                code="ffmpeg_missing",
            )

        voice = _pick_voice(req, self.default_voice)
        rate = _rate_from_speed(req.speed)
        tmp_mp3 = ""
        tmp_wav = ""
        try:
            fd_mp3, tmp_mp3 = tempfile.mkstemp(prefix="kira_edge_", suffix=".mp3")
            os.close(fd_mp3)
            fd_wav, tmp_wav = tempfile.mkstemp(prefix="kira_edge_", suffix=".wav")
            os.close(fd_wav)

            try:
                communicate = edge_tts.Communicate(req.text, voice=voice, rate=rate)
                await communicate.save(tmp_mp3)
            except Exception as exc:
                raise EdgeTTSError(
                    f"Edge TTS 在线合成失败：{exc}",
                    reason=f"调用微软 Edge TTS 服务失败（音色 {voice}）：{exc}",
                    hint="请检查网络连接或代理设置后重试；若离线环境请启动本地 GPT-SoVITS。",
                    code="edge_tts_network_error",
                ) from exc

            mp3_path = Path(tmp_mp3)
            if not mp3_path.is_file() or mp3_path.stat().st_size == 0:
                raise EdgeTTSError(
                    "Edge TTS 未返回有效音频数据",
                    reason="远端返回的音频文件为空。",
                    hint="请稍后重试或更换音色；若持续失败请检查网络/代理。",
                    code="edge_tts_empty_audio",
                )

            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    tmp_mp3,
                    "-ar",
                    str(self.sample_rate),
                    "-ac",
                    "1",
                    "-sample_fmt",
                    "s16",
                    tmp_wav,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if proc.returncode != 0:
                stderr_tail = (proc.stderr or "").strip()[-240:]
                raise EdgeTTSError(
                    f"FFmpeg 转码失败 (exit={proc.returncode})",
                    reason=f"将 Edge TTS 输出转为 .wav 时失败：{stderr_tail or '未知转码错误'}",
                    hint="请检查 FFmpeg 安装完整性及磁盘可用空间后重试。",
                    code="ffmpeg_convert_failed",
                )

            wav_bytes = Path(tmp_wav).read_bytes()
            if not wav_bytes.startswith(b"RIFF") or len(wav_bytes) <= 44:
                raise EdgeTTSError(
                    "转码后的 WAV 文件无效",
                    reason="FFmpeg 输出的 WAV 头或数据异常。",
                    hint="请检查 FFmpeg 版本或重新试听生成。",
                    code="invalid_wav_output",
                )

            import wave
            import io

            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr = wf.getframerate() or self.sample_rate
                dur = round(wf.getnframes() / float(sr), 3)

            return TTSResult(
                audio_bytes=wav_bytes,
                audio_format="wav",
                duration_sec=dur,
                sample_rate=sr,
            )
        finally:
            for p in (tmp_mp3, tmp_wav):
                if p:
                    try:
                        Path(p).unlink(missing_ok=True)
                    except OSError:
                        pass
