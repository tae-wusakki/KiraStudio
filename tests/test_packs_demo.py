from __future__ import annotations

import asyncio
import io
import json
import wave
from pathlib import Path

import httpx
import pytest

from dubbing_pipeline.packs import load_pack
from dubbing_pipeline.parser import load_characters, load_script, load_settings
from dubbing_pipeline.pipeline.runner import PipelineRunner, run_pipeline_sync
from dubbing_pipeline.providers import (
    GPTSoVITSError,
    GPTSoVITSProvider,
    TTSRequest,
)
from dubbing_pipeline.providers.gpt_sovits import detect_text_lang


REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = REPO_ROOT / "packs" / "demo_sample"


def _make_wav_bytes(duration_sec: float = 0.4, sample_rate: int = 32000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x02\x00" * int(duration_sec * sample_rate))
    return buf.getvalue()


def test_demo_pack_loads_and_assets_exist() -> None:
    pack_root, cfg = load_pack(DEMO_PACK)
    assert cfg.name == "demo_sample"
    assert cfg.character_mode == "png"
    chars = load_characters(cfg.resolve_characters_path(pack_root))
    assert set(chars.characters.keys()) == {"sora", "hana"}
    assets = cfg.resolve_assets_dir(pack_root)
    assert (assets / "chars" / "sora_closed.png").is_file()
    assert (assets / "chars" / "sora_mid.png").is_file()
    assert (assets / "chars" / "sora_open.png").is_file()
    assert (assets / "chars" / "hana_closed.png").is_file()
    assert (assets / "chars" / "hana_mid.png").is_file()
    assert (assets / "chars" / "hana_open.png").is_file()
    assert (assets / "bg" / "bg_studio.png").is_file()
    assert (assets / "props" / "prop_coffee.png").is_file()


def test_demo_pack_script_parses_multilingual_shots() -> None:
    doc = load_script(DEMO_PACK / "scripts" / "demo_manzai.yaml")
    assert doc.project_id == "demo_sample"
    assert len(doc.shots) == 3
    assert [s.lang for s in doc.shots] == ["zh", "ja", "auto"]


def test_demo_pack_runs_end_to_end_with_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from _fake_tts import FakeTestTTSProvider

    monkeypatch.setattr(
        "dubbing_pipeline.pipeline.runner.create_tts_provider",
        lambda name, settings, voice_refs_path=None: FakeTestTTSProvider(provider_name=name),
    )
    pack_root, cfg = load_pack(DEMO_PACK)
    summary = run_pipeline_sync(
        script_path=pack_root / "scripts" / "demo_manzai.yaml",
        characters_path=cfg.resolve_characters_path(pack_root),
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        provider_override="edge_tts",
        base_dir=tmp_path,
        output_dir_override=tmp_path / "out",
    )
    assert summary.total_shots == 3
    assert summary.generated == 3
    assert summary.cached == 0
    manifest_file = Path(summary.manifest_path)
    assert manifest_file.is_file()
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert data["project_id"] == "demo_sample"
    assert len(data["shots"]) == 3
    for shot in data["shots"]:
        assert len(shot["mouth_envelope"]) > 0
        assert Path(shot["audio_path"]).is_file()


def test_detect_text_lang_zh_ja_auto() -> None:
    assert detect_text_lang("こんにちは、元気ですか", explicit_lang="zh") == "zh"
    assert detect_text_lang("你好世界", explicit_lang="ja") == "ja"
    assert detect_text_lang("ちょっと休憩して、お茶でも飲まない？", explicit_lang="auto") == "ja"
    assert detect_text_lang("今天排练辛苦了，先喝杯咖啡吧。", explicit_lang="auto") == "zh"
    assert detect_text_lang("頂点を目指しましょう", explicit_lang=None) == "ja"
    assert detect_text_lang("一起以顶点为目标", explicit_lang=None) == "zh"


def test_gpt_sovits_dynamic_profile_switching_and_no_redundant_switch(tmp_path: Path) -> None:
    ref_sora = tmp_path / "sora_ref.wav"
    ref_hana = tmp_path / "hana_ref.wav"
    ref_sora.write_bytes(_make_wav_bytes(0.2))
    ref_hana.write_bytes(_make_wav_bytes(0.2))
    cfg = {
        "default_api_url": "http://127.0.0.1:9880",
        "default_text_lang": "zh",
        "characters": {
            "sora": {
                "model_profile": "v2",
                "ref_audio_path": str(ref_sora),
                "prompt_text": "こんにちは",
                "prompt_lang": "ja",
                "text_lang": "zh",
            },
            "hana": {
                "model_profile": "v2Pro",
                "ref_audio_path": str(ref_hana),
                "prompt_text": "ちょっと待って",
                "prompt_lang": "ja",
                "text_lang": "zh",
            },
        },
    }
    cfg_path = tmp_path / "voice_refs.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")

    switch_calls: list[tuple[str, str]] = []
    sent_langs: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path in ("/set_gpt_weights", "/set_sovits_weights"):
            switch_calls.append((request.url.path, request.url.params.get("weights_path", "")))
            return httpx.Response(200, json={"message": "success"})
        if request.url.path == "/tts":
            sent_langs.append(json.loads(request.content.decode("utf-8"))["text_lang"])
            return httpx.Response(200, content=_make_wav_bytes(0.5))
        return httpx.Response(404)

    provider = GPTSoVITSProvider(voice_refs_path=cfg_path, transport=httpx.MockTransport(handler))

    async def run() -> None:
        await provider.synthesize(TTSRequest(shot_id="S01", character="sora", voice_id="x", text="排练开始"))
        await provider.synthesize(TTSRequest(shot_id="S02", character="sora", voice_id="x", text="頑張りましょう", lang="auto"))
        await provider.synthesize(TTSRequest(shot_id="S03", character="hana", voice_id="x", text="ちょっと休憩", lang="ja"))
        await provider.synthesize(TTSRequest(shot_id="S04", character="hana", voice_id="x", text="一起喝咖啡吧"))

    asyncio.run(run())

    gpt_calls = [c for c in switch_calls if c[0] == "/set_gpt_weights"]
    sovits_calls = [c for c in switch_calls if c[0] == "/set_sovits_weights"]
    assert len(gpt_calls) == 2
    assert len(sovits_calls) == 2
    assert sent_langs == ["zh", "ja", "ja", "zh"]


def test_gpt_sovits_missing_char_and_connect_error(tmp_path: Path) -> None:
    ref_sora = tmp_path / "sora_ref.wav"
    ref_sora.write_bytes(_make_wav_bytes(0.2))
    cfg_path = tmp_path / "voice_refs.json"
    cfg_path.write_text(
        json.dumps(
            {
                "default_api_url": "http://127.0.0.1:9880",
                "characters": {
                    "sora": {
                        "ref_audio_path": str(ref_sora),
                        "prompt_text": "こんにちは",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    provider = GPTSoVITSProvider(voice_refs_path=cfg_path, transport=httpx.MockTransport(fail_handler))
    with pytest.raises(GPTSoVITSError, match="未在 voice_refs.json 中注册"):
        asyncio.run(provider.synthesize(TTSRequest(shot_id="S01", character="missing", voice_id="x", text="hi")))
    with pytest.raises(GPTSoVITSError, match="api_v2.py"):
        asyncio.run(provider.synthesize(TTSRequest(shot_id="S02", character="sora", voice_id="x", text="hi")))
