from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from dubbing_pipeline.audio import apply_bgm_ducking


def _write_tone(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def test_bgm_ducking_attenuates_during_voice_and_recovers(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr  # 2.0s
    # Voice active during [0.0, 1.0), silent during [1.0, 2.0)
    voice = np.zeros_like(t)
    voice[:sr] = 0.25 * np.sin(2 * np.pi * 440.0 * t[:sr])
    # Constant BGM tone
    bgm = 0.20 * np.sin(2 * np.pi * 220.0 * t)

    v_wav = tmp_path / "voice.wav"
    b_wav = tmp_path / "bgm.wav"
    o_wav = tmp_path / "mixed.wav"
    _write_tone(v_wav, voice, sr)
    _write_tone(b_wav, bgm, sr)

    res = apply_bgm_ducking(v_wav, b_wav, o_wav, duck_db=-14.0, threshold=0.02, backend="envelope")
    assert res["backend"] == "envelope"
    assert o_wav.is_file()
    assert float(res["min_bgm_gain"]) < 0.30
    assert float(res["max_bgm_gain"]) >= 0.95

    mixed = _read_wav(o_wav)
    # Tail silent region should recover near original BGM RMS
    tail_rms = float(np.sqrt(np.mean(mixed[int(sr * 1.6) :] ** 2)))
    orig_bgm_rms = float(np.sqrt(np.mean(bgm[int(sr * 1.6) :] ** 2)))
    assert tail_rms > orig_bgm_rms * 0.80
