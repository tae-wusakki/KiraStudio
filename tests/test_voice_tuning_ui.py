from __future__ import annotations

import asyncio
import io
import json
import shutil
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from dubbing_pipeline.pipeline.cache import AudioCacheManager
from dubbing_pipeline.providers import TTSRequest
from dubbing_pipeline.providers.gpt_sovits import GPTSoVITSProvider, detect_text_lang
from dubbing_pipeline.web.app import create_app


def _make_wav_bytes(sample_rate: int = 32000, duration_sec: float = 0.25) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(sample_rate * duration_sec))
    return buf.getvalue()


def test_detect_text_lang_auto_passthrough() -> None:
    # 旧契约兼容：默认 passthrough_auto=False 时 auto 仍走假名判定
    assert detect_text_lang("ちょっと休憩して、お茶でも飲まない？", explicit_lang="auto") == "ja"
    assert detect_text_lang("你好世界", explicit_lang="auto") == "zh"
    # 新模式：显式 passthrough_auto=True 时透传 auto 供中英混读
    assert detect_text_lang("你好 CiRCLE", explicit_lang="auto", passthrough_auto=True) == "auto"
    assert detect_text_lang("hello world", explicit_lang="en") == "en"
    assert detect_text_lang("你好", explicit_lang="all_zh") == "all_zh"
    assert detect_text_lang("こんにちは", explicit_lang="all_ja") == "all_ja"
    assert detect_text_lang("你好世界", explicit_lang=None) == "zh"
    assert detect_text_lang("こんにちは、元気ですか", explicit_lang=None) == "ja"


def test_gpt_sovits_extra_params_profile_override_and_sampling(tmp_path: Path) -> None:
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(_make_wav_bytes())
    refs_json = tmp_path / "voice_refs.json"
    refs_json.write_text(
        json.dumps(
            {
                "default_api_url": "http://127.0.0.1:9880",
                "default_text_lang": "zh",
                "model_profiles": {
                    "v2": {
                        "gpt_weights_path": "w/v2.ckpt",
                        "sovits_weights_path": "w/v2.pth",
                    },
                    "v2Pro": {
                        "gpt_weights_path": "w/v2pro.ckpt",
                        "sovits_weights_path": "w/v2pro.pth",
                    },
                },
                "characters": {
                    "hero": {
                        "ref_audio_path": str(ref_wav),
                        "prompt_text": "テストです",
                        "prompt_lang": "ja",
                        "text_lang": "zh",
                        "model_profile": "v2Pro",
                    }
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    calls: list[tuple[str, str, dict[str, Any] | None]] = []
    wav_bytes = _make_wav_bytes()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path in ("/set_gpt_weights", "/set_sovits_weights"):
            calls.append((request.method, request.url.path, dict(request.url.params)))
            return httpx.Response(200, json={"message": "ok"})
        if request.url.path == "/tts":
            body = json.loads(request.content.decode("utf-8"))
            calls.append((request.method, request.url.path, body))
            return httpx.Response(200, content=wav_bytes)
        return httpx.Response(404)

    provider = GPTSoVITSProvider(
        voice_refs_path=refs_json,
        transport=httpx.MockTransport(handler),
    )
    req = TTSRequest(
        shot_id="S01",
        character="hero",
        voice_id="hero",
        text="你好 CiRCLE",
        emotion="neutral",
        lang="auto",
        speed=0.95,
        audio_format="wav",
        extra_params={
            "model_profile": "v2",
            "passthrough_auto": True,
            "temperature": 0.65,
            "top_k": 10,
            "top_p": 0.85,
        },
    )
    res = asyncio.run(provider.synthesize(req))
    assert res.audio_bytes == wav_bytes

    gpt_calls = [c for c in calls if c[1] == "/set_gpt_weights"]
    assert gpt_calls and gpt_calls[0][2]["weights_path"] == "w/v2.ckpt"
    sovits_calls = [c for c in calls if c[1] == "/set_sovits_weights"]
    assert sovits_calls and sovits_calls[0][2]["weights_path"] == "w/v2.pth"

    tts_calls = [c for c in calls if c[1] == "/tts"]
    assert len(tts_calls) == 1
    payload = tts_calls[0][2]
    assert payload is not None
    assert "model_profile" not in payload
    assert "passthrough_auto" not in payload
    assert payload["text_lang"] == "auto"
    assert payload["temperature"] == 0.65
    assert payload["top_k"] == 10
    assert payload["top_p"] == 0.85


def _prepare_temp_pack(tmp_path: Path) -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    src_pack = repo_root / "packs" / "demo_sample"
    dst_pack = tmp_path / "demo_pack"
    shutil.copytree(src_pack, dst_pack)
    return dst_pack


def test_web_synth_prefers_tts_text_and_voice_profile_update(tmp_path: Path) -> None:
    from _fake_tts import make_fake_tts_factory

    pack_dir = _prepare_temp_pack(tmp_path)
    app = create_app(pack_dir=pack_dir, base_dir=tmp_path, tts_provider_factory=make_fake_tts_factory)
    client = TestClient(app)

    state_resp = client.get("/api/state")
    assert state_resp.status_code == 200
    state_data = state_resp.json()
    assert "v2" in state_data["model_profiles"]
    assert "v2Pro" in state_data["model_profiles"]
    first_char = state_data["characters"][0]["key"]

    synth_resp = client.post(
        "/api/shots/S01/synth",
        json={
            "provider": "edge_tts",
            "text": "字幕正文 / CiRCLE",
            "tts_text": "谐音 / 瑟口",
            "character": first_char,
            "emotion": "neutral",
            "lang": "auto",
            "speed": 0.95,
            "model_profile": "v2",
            "temperature": 0.65,
            "top_k": 10,
            "top_p": 0.85,
            "project_id": state_data["script"]["project_id"],
        },
    )
    assert synth_resp.status_code == 200
    synth_data = synth_resp.json()
    assert synth_data["used_text"] == "谐音  瑟口"
    assert synth_data["resolved_lang"] == "auto"

    bad_char = client.post("/api/characters/../voice_profile", json={"model_profile": "v2"})
    assert bad_char.status_code in (400, 404)
    missing_char = client.post("/api/characters/nonexistent_char/voice_profile", json={"model_profile": "v2"})
    assert missing_char.status_code == 404
    bad_profile = client.post(f"/api/characters/{first_char}/voice_profile", json={"model_profile": "no_such_model"})
    assert bad_profile.status_code == 400

    refs_path = pack_dir / "voice_refs.example.json"
    refs_data = json.loads(refs_path.read_text(encoding="utf-8"))
    target_char = next(iter(refs_data["characters"].keys()))
    ok_resp = client.post(f"/api/characters/{target_char}/voice_profile", json={"model_profile": "v2"})
    assert ok_resp.status_code == 200
    assert ok_resp.json()["model_profile"] == "v2"
    updated = json.loads(refs_path.read_text(encoding="utf-8"))
    assert updated["characters"][target_char]["model_profile"] == "v2"


def test_audio_cache_key_unchanged() -> None:
    req = TTSRequest(
        shot_id="S01",
        character="hero",
        voice_id="hero",
        text="hello",
        emotion="neutral",
        lang="zh",
        speed=1.0,
        audio_format="wav",
    )
    k1 = AudioCacheManager.compute_key("mock", req)
    k2 = AudioCacheManager.compute_key("mock", req)
    assert k1 == k2
    assert len(k1) == 24


def test_audio_manager_list_delete_clear(tmp_path: Path) -> None:
    from _fake_tts import make_fake_tts_factory

    pack_dir = _prepare_temp_pack(tmp_path)
    app = create_app(pack_dir=pack_dir, base_dir=tmp_path, tts_provider_factory=make_fake_tts_factory)
    client = TestClient(app)

    state_data = client.get("/api/state").json()
    project_id = state_data["script"]["project_id"]
    first_char = state_data["characters"][0]["key"]

    empty_resp = client.get(f"/api/audio/{project_id}")
    assert empty_resp.status_code == 200
    assert empty_resp.json()["total_files"] == 0

    for sid in ("S01", "S02"):
        r = client.post(
            f"/api/shots/{sid}/synth",
            json={
                "provider": "edge_tts",
                "text": "测试音频管理",
                "character": first_char,
                "project_id": project_id,
            },
        )
        assert r.status_code == 200
        assert r.json()["take_filename"].startswith(f"{sid}__")

    # 对 S01 再抽一版，验证保留多版本历史 take 且支持 adopt / 单条删除
    r_s01_v2 = client.post(
        "/api/shots/S01/synth",
        json={
            "provider": "edge_tts",
            "text": "测试第二版",
            "character": first_char,
            "project_id": project_id,
        },
    )
    assert r_s01_v2.status_code == 200
    s01_take_v2 = r_s01_v2.json()["take_filename"]

    list_resp = client.get(f"/api/audio/{project_id}")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["total_files"] == 2
    assert [f["filename"] for f in list_data["files"]] == ["S01.wav", "S02.wav"]
    assert list_data["total_bytes"] > 0
    s01_item = list_data["files"][0]
    assert s01_item["takes_count"] == 2
    first_take_fn = s01_item["takes"][-1]["filename"]
    assert client.get(f"/api/audio/{project_id}/takes/{first_take_fn}").status_code == 200

    # 采用旧版 take
    adopt_resp = client.post(
        f"/api/audio/{project_id}/S01/adopt",
        json={"take_filename": first_take_fn},
    )
    assert adopt_resp.status_code == 200
    adopt_data = adopt_resp.json()
    assert adopt_data["adopted"] is True
    assert adopt_data["take_filename"] == first_take_fn

    # 安全校验 & 删除单条历史 take
    assert client.delete(f"/api/audio/{project_id}/not_wav.txt").status_code == 400
    assert client.delete("/api/audio/../S01.wav").status_code in (400, 404)
    assert client.delete(f"/api/audio/{project_id}/takes/{s01_take_v2}").status_code == 200
    assert client.get(f"/api/audio/{project_id}").json()["files"][0]["takes_count"] == 1

    del_resp = client.delete(f"/api/audio/{project_id}/S01.wav")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    after_del = client.get(f"/api/audio/{project_id}").json()
    assert [f["filename"] for f in after_del["files"]] == ["S02.wav"]

    clear_resp = client.post(f"/api/audio/{project_id}/clear")
    assert clear_resp.status_code == 200
    assert clear_resp.json()["deleted_count"] >= 1
    final_list = client.get(f"/api/audio/{project_id}").json()
    assert final_list["total_files"] == 0
    assert final_list["total_takes_count"] == 0


def test_gpt_sovits_lang_profiles_switching_and_precedence(tmp_path: Path) -> None:
    ref_wav = tmp_path / "ref.wav"
    ja_ref_wav = tmp_path / "ja_ref.wav"
    ref_wav.write_bytes(_make_wav_bytes())
    ja_ref_wav.write_bytes(_make_wav_bytes())

    refs_json = tmp_path / "voice_refs.json"
    refs_json.write_text(
        json.dumps(
            {
                "default_api_url": "http://127.0.0.1:9880",
                "default_text_lang": "zh",
                "model_profiles": {
                    "v2": {
                        "gpt_weights_path": "w/v2.ckpt",
                        "sovits_weights_path": "w/v2.pth",
                    },
                    "v2Pro": {
                        "gpt_weights_path": "w/v2pro.ckpt",
                        "sovits_weights_path": "w/v2pro.pth",
                    },
                    "hero_zh_s1": {
                        "gpt_weights_path": "w/hero_gpt.ckpt",
                        "sovits_weights_path": "w/base_s2.pth",
                    },
                    "hero_ja_full": {
                        "gpt_weights_path": "w/hero_gpt.ckpt",
                        "sovits_weights_path": "w/hero_s2.pth",
                    },
                },
                "characters": {
                    "hero": {
                        "ref_audio_path": str(ref_wav),
                        "prompt_text": "こんにちは",
                        "prompt_lang": "ja",
                        "text_lang": "zh",
                        "model_profile": "v2Pro",
                        "lang_profiles": {
                            "zh": "hero_zh_s1",
                            "ja": "hero_ja_full",
                        },
                    },
                    "hero_dict": {
                        "ref_audio_path": str(ref_wav),
                        "prompt_text": "テストです",
                        "prompt_lang": "ja",
                        "text_lang": "zh",
                        "model_profile": "v2",
                        "lang_profiles": {
                            "ja": {
                                "model_profile": "hero_ja_full",
                                "ref_audio_path": str(ja_ref_wav),
                                "prompt_text": "日本語リファレンス",
                            }
                        },
                    },
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    events: list[tuple[str, dict[str, Any]]] = []
    wav_bytes = _make_wav_bytes()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path in ("/set_gpt_weights", "/set_sovits_weights"):
            events.append((request.url.path, dict(request.url.params)))
            return httpx.Response(200, json={"message": "ok"})
        if request.url.path == "/tts":
            events.append((request.url.path, json.loads(request.content.decode("utf-8"))))
            return httpx.Response(200, content=wav_bytes)
        return httpx.Response(404)

    provider = GPTSoVITSProvider(voice_refs_path=refs_json, transport=httpx.MockTransport(handler))

    # 1. Chinese auto-detect -> hero_zh_s1
    events.clear()
    asyncio.run(provider.synthesize(TTSRequest(shot_id="S1", character="hero", voice_id="hero", text="你好世界", lang="auto")))
    assert [e for e in events if e[0] == "/set_gpt_weights"][0][1]["weights_path"] == "w/hero_gpt.ckpt"
    assert [e for e in events if e[0] == "/set_sovits_weights"][0][1]["weights_path"] == "w/base_s2.pth"

    # 2. Japanese auto-detect -> switches SoVITS to hero_ja_full
    events.clear()
    asyncio.run(provider.synthesize(TTSRequest(shot_id="S2", character="hero", voice_id="hero", text="みんなこんにちは！", lang=None)))
    assert not [e for e in events if e[0] == "/set_gpt_weights"]
    assert [e for e in events if e[0] == "/set_sovits_weights"][0][1]["weights_path"] == "w/hero_s2.pth"

    # 3. all_ja normalizes to ja -> stays on hero_ja_full
    events.clear()
    asyncio.run(provider.synthesize(TTSRequest(shot_id="S3", character="hero", voice_id="hero", text="おはよう", lang="all_ja")))
    assert not [e for e in events if e[0] == "/set_sovits_weights"]
    assert [e for e in events if e[0] == "/tts"][0][1]["text_lang"] == "all_ja"

    # 4. passthrough_auto keeps payload text_lang="auto" while resolving zh weights via kana fallback
    events.clear()
    asyncio.run(
        provider.synthesize(
            TTSRequest(
                shot_id="S4",
                character="hero",
                voice_id="hero",
                text="你好 Studio",
                lang="auto",
                extra_params={"passthrough_auto": True},
            )
        )
    )
    assert [e for e in events if e[0] == "/set_sovits_weights"][0][1]["weights_path"] == "w/base_s2.pth"
    assert [e for e in events if e[0] == "/tts"][0][1]["text_lang"] == "auto"

    # 5. explicit extra_params.model_profile wins over lang_profiles["ja"]
    events.clear()
    asyncio.run(
        provider.synthesize(
            TTSRequest(
                shot_id="S5",
                character="hero",
                voice_id="hero",
                text="みんなこんにちは！",
                lang="ja",
                extra_params={"model_profile": "v2"},
            )
        )
    )
    assert [e for e in events if e[0] == "/set_gpt_weights"][0][1]["weights_path"] == "w/v2.ckpt"
    assert [e for e in events if e[0] == "/set_sovits_weights"][0][1]["weights_path"] == "w/v2.pth"

    # 6. dict entry in lang_profiles overrides ref_audio_path + prompt_text
    events.clear()
    asyncio.run(provider.synthesize(TTSRequest(shot_id="S6", character="hero_dict", voice_id="hero_dict", text="よろしくね", lang="ja")))
    tts_body = [e for e in events if e[0] == "/tts"][0][1]
    assert tts_body["ref_audio_path"] == str(ja_ref_wav)
    assert tts_body["prompt_text"] == "日本語リファレンス"
    assert [e for e in events if e[0] == "/set_sovits_weights"][0][1]["weights_path"] == "w/hero_s2.pth"

    # 7. AudioCacheManager.compute_key unchanged
    req = TTSRequest(shot_id="S1", character="hero", voice_id="hero", text="你好", emotion="neutral", speed=1.0, audio_format="wav")
    expected_key = AudioCacheManager.compute_key("gpt_sovits", req)
    import hashlib
    canonical = json.dumps(
        {
            "audio_format": "wav",
            "emotion": "neutral",
            "extra_params": {},
            "provider": "gpt_sovits",
            "speed": 1.0,
            "text": "你好",
            "voice_id": "hero",
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    assert expected_key == hashlib.sha256(canonical).hexdigest()[:24]
