from __future__ import annotations

import asyncio
import shutil
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dubbing_pipeline.parser import load_settings
from dubbing_pipeline.pipeline.runner import create_tts_provider
from dubbing_pipeline.providers import EdgeTTSError, EdgeTTSProvider, TTSRequest
from dubbing_pipeline.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = REPO_ROOT / "packs" / "demo_sample"


def _copy_demo_pack(tmp_path: Path) -> Path:
    dst = tmp_path / "demo_sample"
    shutil.copytree(DEMO_PACK, dst)
    return dst


def test_mock_tts_removed_from_src_and_rejected_by_factory_and_api(tmp_path: Path) -> None:
    assert not (REPO_ROOT / "src" / "dubbing_pipeline" / "providers" / "mock_tts.py").exists()

    settings = load_settings(REPO_ROOT / "configs" / "settings.yaml")
    with pytest.raises(ValueError, match="mock"):
        create_tts_provider("mock", settings)

    pack = _copy_demo_pack(tmp_path)
    app = create_app(pack_dir=pack, base_dir=tmp_path)
    client = TestClient(app)

    r_synth = client.post(
        "/api/shots/S01/synth",
        json={"provider": "mock", "text": "测试拒绝假模型", "character": "sora", "project_id": "demo_sample"},
    )
    assert r_synth.status_code == 400
    body = r_synth.json()
    assert "reason" in body and "hint" in body and "mock" in body["detail"]
    # Strictly no fake .wav file created
    assert list((tmp_path / "output" / "web_preview").rglob("*.wav")) == []

    r_run = client.post("/api/run", json={"script_name": "demo_manzai.yaml", "provider": "mock"})
    assert r_run.status_code == 400


def test_edge_tts_missing_dependency_returns_actionable_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Force ImportError when importing edge_tts regardless of host env
    monkeypatch.setitem(sys.modules, "edge_tts", None)  # type: ignore[arg-type]

    prov = EdgeTTSProvider()
    req = TTSRequest(shot_id="S01", character="sora", voice_id="sora", text="你好", lang="zh")
    with pytest.raises(EdgeTTSError) as exc_info:
        asyncio.run(prov.synthesize(req))
    assert "pip install edge-tts" in exc_info.value.hint
    assert "`" not in exc_info.value.hint

    pack = _copy_demo_pack(tmp_path)
    app = create_app(pack_dir=pack, base_dir=tmp_path)
    client = TestClient(app)
    resp = client.post(
        "/api/shots/S01/synth",
        json={"provider": "edge_tts", "text": "你好", "character": "sora", "project_id": "demo_sample"},
    )
    assert resp.status_code in (502, 503)
    body = resp.json()
    assert "pip install edge-tts" in body["hint"]
    assert "`" not in body["hint"]
    assert list((tmp_path / "output" / "web_preview").rglob("*.wav")) == []


def test_edge_tts_network_failure_returns_structured_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mod = types.ModuleType("edge_tts")

    class _BoomComm:
        def __init__(self, text: str, voice: str, rate: str) -> None:
            pass

        async def save(self, out_path: str) -> None:
            raise ConnectionError("network unreachable")

    fake_mod.Communicate = _BoomComm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edge_tts", fake_mod)
    monkeypatch.setattr(shutil, "which", lambda cmd: "ffmpeg" if cmd == "ffmpeg" else None)

    prov = EdgeTTSProvider()
    req = TTSRequest(shot_id="S01", character="sora", voice_id="sora", text="你好", lang="zh")
    with pytest.raises(EdgeTTSError) as exc_info:
        asyncio.run(prov.synthesize(req))
    assert exc_info.value.code == "edge_tts_network_error"
    assert "网络" in exc_info.value.hint


def test_api_doctor_structure_and_onboarding_ui_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KIRA_LIVE2D_DIR", raising=False)
    pack = _copy_demo_pack(tmp_path)
    app = create_app(pack_dir=pack, base_dir=tmp_path)
    client = TestClient(app)

    r_doc = client.get("/api/doctor")
    assert r_doc.status_code == 200
    data = r_doc.json()
    assert data["status"] in {"ok", "warn", "error"}
    checks = data["checks"]
    assert [c["key"] for c in checks] == ["tts_engine", "live2d_assets", "ffmpeg", "remotion", "comfyui"]
    for item in checks:
        assert item["status"] in {"ok", "warn", "error"}
        assert isinstance(item["summary"], str) and item["summary"]
        assert isinstance(item["reason"], str) and item["reason"]
        assert "hint" in item

    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    assert r_state.json()["providers"] == ["gpt_sovits", "edge_tts"]
    assert len(r_state.json()["edge_voices"]) >= 4

    r_html = client.get("/")
    assert r_html.status_code == 200
    html = r_html.text
    assert 'option value="mock"' not in html
    assert "doctorLights" in html
    assert "dot_comfyui" in html
    assert "pageComfy" in html
    assert "doctorPanel" in html
    assert "edgeTtsBanner" in html
    assert "onboardingStrip" not in html
    assert "onboarding-strip" not in html
    assert 'id="onboardingModal"' in html
    assert "onboardingHelpBtn" in html
    assert "onboardingDismissBtn" in html
    assert "onboardingStartBtn" in html
    assert "kirastudio_hide_onboarding_v1" in html
    assert "min-width: 96px" in html
    assert 'renderStageLayoutEditor();\n        setDirty(true);' in html
