from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np


def _read_wav_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Only 16-bit PCM WAV supported for envelope ducking: {path} (sampwidth={sw})")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


def _write_wav_mono_i16(path: Path, samples: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _apply_envelope_ducking(
    voice_wav: Path,
    bgm_wav: Path,
    out_wav: Path,
    duck_db: float = -12.0,
    threshold: float = 0.02,
    attack_ms: float = 40.0,
    release_ms: float = 250.0,
) -> dict[str, float | str]:
    voice, sr = _read_wav_mono_f32(voice_wav)
    bgm, bgm_sr = _read_wav_mono_f32(bgm_wav)
    if bgm_sr != sr and len(bgm) > 0:
        # Linear resample BGM to match voice sample rate
        target_len = max(1, int(round(len(bgm) * sr / bgm_sr)))
        bgm = np.interp(np.linspace(0, len(bgm) - 1, target_len), np.arange(len(bgm)), bgm).astype(np.float32)

    n = len(voice)
    if len(bgm) == 0:
        bgm_aligned = np.zeros(n, dtype=np.float32)
    elif len(bgm) < n:
        reps = int(np.ceil(n / len(bgm)))
        bgm_aligned = np.tile(bgm, reps)[:n]
    else:
        bgm_aligned = bgm[:n]

    duck_gain = float(10.0 ** (duck_db / 20.0))
    win = max(1, int(sr * 0.02))  # 20ms frame energy
    attack_coef = float(np.exp(-1.0 / max(1.0, sr * (attack_ms / 1000.0))))
    release_coef = float(np.exp(-1.0 / max(1.0, sr * (release_ms / 1000.0))))

    gain = np.ones(n, dtype=np.float32)
    cur = 1.0
    for start in range(0, n, win):
        end = min(n, start + win)
        rms = float(np.sqrt(np.mean(voice[start:end] ** 2)))
        target = duck_gain if rms >= threshold else 1.0
        coef = attack_coef if target < cur else release_coef
        block_coef = coef ** (end - start)
        next_cur = target + (cur - target) * block_coef
        gain[start:end] = np.linspace(cur, next_cur, end - start, dtype=np.float32)
        cur = next_cur

    ducked_bgm = bgm_aligned * gain
    mixed = voice + ducked_bgm
    _write_wav_mono_i16(out_wav, mixed, sr)
    return {
        "backend": "envelope",
        "out_wav": str(out_wav),
        "sample_rate": float(sr),
        "duration_sec": round(n / float(sr), 3),
        "min_bgm_gain": round(float(np.min(gain)) if n > 0 else 1.0, 4),
        "max_bgm_gain": round(float(np.max(gain)) if n > 0 else 1.0, 4),
    }


def apply_bgm_ducking(
    voice_wav: str | Path,
    bgm_wav: str | Path,
    out_wav: str | Path,
    duck_db: float = -12.0,
    threshold: float = 0.02,
    attack_ms: float = 40.0,
    release_ms: float = 250.0,
    backend: str = "auto",
) -> dict[str, float | str]:
    """混合人声与 BGM 并在人声开口区间自动压低 BGM 音量。

    backend:
      - "envelope": 纯 NumPy 包络增益衰减（确定性、无外部依赖）
      - "ffmpeg": FFmpeg sidechaincompress 滤镜
      - "auto": 默认使用确定性 envelope 后端
    """
    v_path = Path(voice_wav)
    b_path = Path(bgm_wav)
    o_path = Path(out_wav)
    if not v_path.is_file():
        raise FileNotFoundError(f"Voice WAV not found: {v_path}")
    if not b_path.is_file():
        raise FileNotFoundError(f"BGM WAV not found: {b_path}")

    mode = backend.strip().lower()
    if mode in ("auto", "envelope"):
        return _apply_envelope_ducking(
            v_path, b_path, o_path, duck_db=duck_db, threshold=threshold, attack_ms=attack_ms, release_ms=release_ms
        )

    if mode == "ffmpeg":
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("FFmpeg not found in PATH for backend='ffmpeg'")
        o_path.parent.mkdir(parents=True, exist_ok=True)
        ratio = max(2.0, min(20.0, abs(duck_db) / 1.5))
        filt = (
            f"[1:a]sidechaincompress=threshold={threshold}:ratio={ratio:.2f}"
            f":attack={attack_ms:.1f}:release={release_ms:.1f}[bgm_d];"
            f"[0:a][bgm_d]amix=inputs=2:duration=first:normalize=0[out]"
        )
        proc = subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", str(v_path), "-stream_loop", "-1", "-i", str(b_path),
                "-filter_complex", filt, "-map", "[out]", "-c:a", "pcm_s16le", str(o_path),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg ducking failed: {proc.stderr[-300:]}")
        return {"backend": "ffmpeg", "out_wav": str(o_path)}

    raise ValueError(f"Unsupported ducking backend: '{backend}' (allowed: auto, envelope, ffmpeg)")
