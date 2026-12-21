from __future__ import annotations

import asyncio
import math
import wave
from pathlib import Path

import numpy as np

from dubbing_pipeline.parser import CharactersRegistry, ScriptDocument, SettingsBundle
from dubbing_pipeline.pipeline.runner import PipelineRunner
from dubbing_pipeline.providers import MockTTSProvider


def _write_tone_wav(path: Path, duration_sec: float = 0.5, sr: int = 22050, freq: float = 440.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    samples = (0.4 * np.sin(2.0 * math.pi * freq * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_audio_override_and_prefix_audio_splice(tmp_path: Path) -> None:
    clip_override = tmp_path / "assets" / "voice_clips" / "override_clip.wav"
    clip_prefix = tmp_path / "assets" / "voice_clips" / "prefix_clip.wav"
    _write_tone_wav(clip_override, duration_sec=0.6, sr=24000, freq=520.0)
    _write_tone_wav(clip_prefix, duration_sec=0.4, sr=22050, freq=660.0)

    characters = CharactersRegistry.model_validate(
        {
            "characters": {
                "kanon": {
                    "display_name": "Kanon",
                    "provider": "mock",
                    "voice_id": "mock_kanon",
                }
            }
        }
    )
    script = ScriptDocument.model_validate(
        {
            "title": "Voice Clip Test",
            "project_id": "voice_clip_test",
            "shots": [
                {
                    "shot_id": "S01",
                    "character": "kanon",
                    "text": "呼诶诶……",
                    "audio_override": "assets/voice_clips/override_clip.wav",
                },
                {
                    "shot_id": "S02",
                    "character": "kanon",
                    "text": "呼诶诶…… / 明明刚才还在商业街",
                    "tts_text": "明明刚才还在商业街",
                    "prefix_audio": "assets/voice_clips/prefix_clip.wav",
                    "prefix_gap_sec": 0.1,
                },
            ],
        }
    )
    settings = SettingsBundle.model_validate(
        {
            "pipeline": {
                "output_dir": str(tmp_path / "output"),
                "audio_cache_dir": str(tmp_path / "output" / "audio_cache"),
            }
        }
    )

    runner = PipelineRunner(
        settings=settings,
        characters=characters,
        provider=MockTTSProvider(),
        base_dir=tmp_path,
    )
    summary = asyncio.run(runner.run_document(script))
    assert len(summary.shots) == 2

    s1, s2 = summary.shots
    assert abs(s1.duration_sec - 0.6) < 0.05
    assert Path(s1.audio_path).resolve() == clip_override.resolve()
    assert len(s1.mouth_envelope) > 0

    # Prefix (0.4s) + gap (0.1s) + mock TTS (>0.2s)
    assert s2.duration_sec > 0.65
    assert Path(s2.audio_path).is_file()
    assert "spliced_" in Path(s2.audio_path).name
    assert len(s2.mouth_envelope) >= int(s2.duration_sec * 30) - 2
