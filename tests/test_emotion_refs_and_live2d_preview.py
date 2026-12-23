from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from dubbing_pipeline.pipeline.cache import AudioCacheManager
from dubbing_pipeline.providers.base import TTSRequest
from dubbing_pipeline.providers.gpt_sovits import GPTSoVITSError, GPTSoVITSProvider
from dubbing_pipeline.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = REPO_ROOT / "packs" / "demo_sample"


def _make_dummy_wav() -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def test_emotion_refs_resolution_and_profile_switching(tmp_path: Path) -> None:
    def_wav = tmp_path / "default.wav"
    exc_wav = tmp_path / "excited.wav"
    missing_wav = tmp_path / "missing.wav"
    def_wav.write_bytes(_make_dummy_wav())
    exc_wav.write_bytes(_make_dummy_wav())

    refs_json = tmp_path / "voice_refs.json"
    refs_json.write_text(
        json.dumps(
            {
                "default_api_url": "http://127.0.0.1:9880",
                "default_text_lang": "zh",
                "model_profiles": {
                    "v2": {"gpt_weights_path": "g_v2.ckpt", "sovits_weights_path": "s_v2.pth"},
                    "v2Pro": {"gpt_weights_path": "g_pro.ckpt", "sovits_weights_path": "s_pro.pth"},
                },
                "characters": {
                    "sora": {
                        "model_profile": "v2",
                        "ref_audio_path": str(def_wav),
                        "prompt_text": "こんにちは",
                        "prompt_lang": "ja",
                        "text_lang": "zh",
                        "emotion_refs": {
                            "excited": {
                                "ref_audio_path": str(exc_wav),
                                "prompt_text": "やった！",
                                "model_profile": "v2Pro",
                            },
                            "sad": {
                                "ref_audio_path": str(missing_wav),
                                "prompt_text": "かなしい…",
                            },
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, str(request.url.params)))
        if request.url.path in ("/set_gpt_weights", "/set_sovits_weights"):
            return httpx.Response(200, text="ok")
        if request.url.path == "/tts":
            return httpx.Response(200, content=_make_dummy_wav())
        return httpx.Response(404)

    prov = GPTSoVITSProvider(voice_refs_path=refs_json, transport=httpx.MockTransport(handler))

    # Case-insensitive match -> excited (v2Pro)
    resolved, key = prov.resolve_character_ref("sora", " EXCITED ")
    assert key == "excited"
    assert resolved["model_profile"] == "v2Pro"
    assert resolved["ref_audio_path"] == str(exc_wav)

    # Unmatched emotion -> fallback default (v2)
    resolved_def, key_def = prov.resolve_character_ref("sora", "calm")
    assert key_def == "default"
    assert resolved_def["model_profile"] == "v2"
    assert resolved_def["ref_audio_path"] == str(def_wav)

    # Missing emotion wav raises GPTSoVITSError
    with pytest.raises(GPTSoVITSError):
        prov.resolve_character_ref("sora", "sad")

    # End-to-end synthesize switches weights dynamically by emotion
    asyncio.run(prov.synthesize(TTSRequest(shot_id="S1", character="sora", voice_id="sora", text="你好", emotion="neutral")))
    asyncio.run(prov.synthesize(TTSRequest(shot_id="S2", character="sora", voice_id="sora", text="太好了", emotion="excited")))
    gpt_switches = [p for p in calls if p[0] == "/set_gpt_weights"]
    assert len(gpt_switches) == 2
    assert "g_v2.ckpt" in gpt_switches[0][1]
    assert "g_pro.ckpt" in gpt_switches[1][1]

    # Cache key unchanged
    req = TTSRequest(shot_id="S1", character="sora", voice_id="sora", text="你好", emotion="excited", speed=1.0, audio_format="wav")
    expected_raw = json.dumps(
        {
            "provider": "gpt_sovits",
            "voice_id": "sora",
            "text": "你好",
            "emotion": "excited",
            "speed": 1.0,
            "audio_format": "wav",
            "extra_params": {},
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    assert AudioCacheManager.compute_key("gpt_sovits", req) == hashlib.sha256(expected_raw).hexdigest()[:24]


def test_web_emotion_refs_and_live2d_catalog_degraded_and_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Degraded png mode (demo_sample)
    pack = tmp_path / "demo_pack"
    shutil.copytree(DEMO_PACK, pack)
    (pack / "voice_refs.example.json").write_text(
        json.dumps(
            {
                "default_text_lang": "zh",
                "characters": {
                    "sora": {
                        "model_profile": "v2Pro",
                        "emotion_refs": {"happy": {"model_profile": "v2", "prompt_text": "hi"}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    from _fake_tts import make_fake_tts_factory

    app = create_app(
        pack_dir=pack,
        script_path=pack / "scripts" / "demo_manzai.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
        tts_provider_factory=make_fake_tts_factory,
    )
    client = TestClient(app)

    state = client.get("/api/state").json()
    sora = next(c for c in state["characters"] if c["key"] == "sora")
    assert sora["emotion_refs"] == ["happy"]

    r_synth = client.post(
        "/api/shots/S01/synth",
        json={"provider": "gpt_sovits", "text": "测试", "character": "sora", "emotion": "happy", "project_id": "demo_manzai"},
    )
    assert r_synth.status_code == 200
    assert r_synth.json()["matched_emotion_ref"] == "happy"

    r_cat_png = client.get("/api/live2d/catalog")
    assert r_cat_png.status_code == 200
    assert r_cat_png.json()["available"] is False
    assert "png" in r_cat_png.json()["hint"]

    # 2. Live2D mode with mocked catalog + traversal & extension guards
    l2d_pack = tmp_path / "l2d_pack"
    shutil.copytree(DEMO_PACK, l2d_pack)
    pack_yaml = (l2d_pack / "pack.yaml").read_text(encoding="utf-8").replace('character_mode: "png"', 'character_mode: "live2d"')
    (l2d_pack / "pack.yaml").write_text(pack_yaml, encoding="utf-8")

    l2d_root = tmp_path / "live2d_models"
    char_dir = l2d_root / "sora"
    char_dir.mkdir(parents=True)
    (char_dir / "model.json").write_text(
        json.dumps({"expressions": [{"name": "smile01"}], "motions": {"idle01": []}}),
        encoding="utf-8",
    )
    (char_dir / "secret.txt").write_text("nope", encoding="utf-8")
    monkeypatch.setenv("KIRA_LIVE2D_DIR", str(l2d_root))

    app2 = create_app(
        pack_dir=l2d_pack,
        script_path=l2d_pack / "scripts" / "demo_manzai.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
    )
    c2 = TestClient(app2)

    cat = c2.get("/api/live2d/catalog").json()
    assert cat["available"] is True
    assert "sora" in cat["characters"]
    assert cat["characters"]["sora"]["expressions"] == ["smile01"]
    assert cat["characters"]["sora"]["motions"] == ["idle01"]

    assert c2.get("/api/live2d/assets/sora/model.json").status_code == 200
    assert c2.get("/api/live2d/assets/sora/secret.txt").status_code == 403
    assert c2.get("/api/live2d/assets/sora/../secret.txt").status_code in (400, 403, 404)
    assert c2.get("/api/live2d/assets/../model.json").status_code in (400, 403, 404)
