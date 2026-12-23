from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from dubbing_pipeline.audio.envelope import compute_mouth_envelope
from dubbing_pipeline.parser import load_characters, load_settings
from dubbing_pipeline.pipeline.cache import AudioCacheManager
from dubbing_pipeline.pipeline.runner import PipelineRunner, create_tts_provider
from _fake_tts import FakeTestTTSProvider, make_fake_tts_factory
from dubbing_pipeline.providers import TTSRequest
from dubbing_pipeline.web.app import create_app


REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = REPO_ROOT / "packs" / "demo_sample"


def _write_test_wav(path: Path, sampwidth: int, sr: int = 16000) -> None:
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False)
    sig = 0.6 * np.sin(2.0 * np.pi * 440.0 * t)
    if sampwidth == 1:
        raw = np.clip(np.round(sig * 127.0 + 128.0), 0, 255).astype(np.uint8).tobytes()
    elif sampwidth == 2:
        raw = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16).tobytes()
    elif sampwidth == 4:
        raw = np.clip(np.round(sig * 2147483647.0), -2147483648, 2147483647).astype(np.int32).tobytes()
    else:
        raise ValueError(sampwidth)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        wf.writeframes(raw)


def _copy_demo_pack(tmp_path: Path) -> Path:
    import shutil

    dst = tmp_path / "pack"
    shutil.copytree(DEMO_PACK, dst)
    return dst


def _wait_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        data = r.json()
        if data["status"] in {"succeeded", "failed"}:
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_render_preview_passes_manifest_and_out_flags(tmp_path: Path) -> None:
    pack = _copy_demo_pack(tmp_path)
    captured: list[list[str]] = []

    async def fake_runner(cmd: list[str], cwd: Path, on_line: Callable[[str], None]) -> int:
        captured.append(list(cmd))
        on_line("Rendered 10/10")
        return 0

    app = create_app(
        pack_dir=pack,
        script_path=pack / "scripts" / "demo_manzai.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
        command_runner=fake_runner,
        tts_provider_factory=make_fake_tts_factory,
    )
    client = TestClient(app)
    r_run = client.post("/api/run", json={"script_name": "demo_manzai.yaml", "provider": "edge_tts"})
    assert r_run.status_code == 200

    r_ren = client.post("/api/render/preview", json={"script_name": "demo_manzai.yaml"})
    assert r_ren.status_code == 200
    job = _wait_job(client, r_ren.json()["job_id"])
    assert job["status"] == "succeeded"
    assert len(captured) == 1
    cmd = captured[0]
    assert "--manifest" in cmd
    assert "--out" in cmd


def test_script_save_preserves_extra_fields_and_rejects_duplicate_shot_id(tmp_path: Path) -> None:
    pack = _copy_demo_pack(tmp_path)
    app = create_app(
        pack_dir=pack,
        script_path=pack / "scripts" / "demo_manzai.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
    )
    client = TestClient(app)
    state = client.get("/api/state").json()
    shots = state["script"]["shots"]
    shots[0]["tts_text"] = "测试合成文本"
    shots[0]["prefix_audio"] = "assets/voice/intro.wav"
    shots[0]["prefix_gap_sec"] = 0.08
    shots[0]["audio_override"] = "assets/voice/override.wav"
    shots[0]["director"] = [{"type": "close_up", "sec": 0.0}]
    shots[0]["motion_prompt"] = "subtle smile"

    r_save = client.post("/api/script/save", json={"script_name": "demo_manzai.yaml", "shots": shots})
    assert r_save.status_code == 200
    saved = yaml.safe_load((pack / "scripts" / "demo_manzai.yaml").read_text(encoding="utf-8"))
    s0 = saved["shots"][0]
    assert s0["tts_text"] == "测试合成文本"
    assert s0["prefix_audio"] == "assets/voice/intro.wav"
    assert s0["prefix_gap_sec"] == 0.08
    assert s0["audio_override"] == "assets/voice/override.wav"
    assert s0["director"] == [{"type": "close_up", "sec": 0.0}]
    assert s0["motion_prompt"] == "subtle smile"

    # Duplicate shot_id -> HTTP 422 (not 500)
    dup_shots = [shots[0], {**shots[0]}]
    r_dup = client.post("/api/script/save", json={"script_name": "demo_manzai.yaml", "shots": dup_shots})
    assert r_dup.status_code == 422


def test_export_resolve_handles_real_blocked_unavailable_output(tmp_path: Path) -> None:
    pack = _copy_demo_pack(tmp_path)

    async def fake_runner(cmd: list[str], cwd: Path, on_line: Callable[[str], None]) -> int:
        if any("import_to_resolve.py" in part for part in cmd):
            on_line("BLOCKED: DaVinci Resolve Studio 19.0.3 API unavailable.")
            return 1
        on_line("export ok")
        return 0

    app = create_app(
        pack_dir=pack,
        script_path=pack / "scripts" / "demo_manzai.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
        command_runner=fake_runner,
        tts_provider_factory=make_fake_tts_factory,
    )
    client = TestClient(app)
    assert client.post("/api/run", json={"script_name": "demo_manzai.yaml", "provider": "edge_tts"}).status_code == 200

    r_exp = client.post("/api/export/resolve", json={"script_name": "demo_manzai.yaml", "auto_import": True})
    assert r_exp.status_code == 200
    job = _wait_job(client, r_exp.json()["job_id"])
    assert job["status"] == "succeeded"
    assert job["result"]["resolve_imported"] is False
    assert "DaVinci Resolve" in job["detail"]


def test_synth_shot_rejects_dotdot_project_id_and_writes_nothing_outside(tmp_path: Path) -> None:
    pack = _copy_demo_pack(tmp_path)
    app = create_app(
        pack_dir=pack,
        script_path=pack / "scripts" / "demo_manzai.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
    )
    client = TestClient(app)
    r = client.post(
        "/api/shots/S01/synth",
        json={
            "provider": "edge_tts",
            "text": "hello",
            "character": "sora",
            "project_id": "..",
        },
    )
    assert r.status_code == 400
    assert not (tmp_path / "output" / "S01.wav").exists()


def test_resolve_clip_path_rejects_traversal(tmp_path: Path) -> None:
    settings = load_settings(REPO_ROOT / "configs" / "settings.yaml")
    chars = load_characters(DEMO_PACK / "characters.yaml")
    runner = PipelineRunner(
        settings=settings,
        characters=chars,
        provider=FakeTestTTSProvider(),
        base_dir=tmp_path,
        pack_dir=DEMO_PACK,
    )
    with pytest.raises(ValueError):
        runner._resolve_clip_path("../../secret.wav")


def test_provider_cross_pack_isolation_and_app_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "dubbing_pipeline.web.app.create_tts_provider",
        lambda name, settings, voice_refs_path=None: FakeTestTTSProvider(provider_name=name),
    )
    settings = load_settings(REPO_ROOT / "configs" / "settings.yaml")
    refs_a = tmp_path / "a_refs.json"
    refs_b = tmp_path / "b_refs.json"
    refs_a.write_text('{"characters": {}}', encoding="utf-8")
    refs_b.write_text('{"characters": {}}', encoding="utf-8")

    p_a = create_tts_provider("gpt_sovits", settings, voice_refs_path=refs_a)
    p_b = create_tts_provider("gpt_sovits", settings, voice_refs_path=refs_b)
    assert Path(p_a.voice_refs_path) == refs_a
    assert Path(p_b.voice_refs_path) == refs_b
    assert p_a is not p_b

    pack = _copy_demo_pack(tmp_path)
    app = create_app(
        pack_dir=pack,
        script_path=pack / "scripts" / "demo_manzai.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
    )
    client = TestClient(app)
    r1 = client.post(
        "/api/shots/S01/synth",
        json={"provider": "edge_tts", "text": "one", "character": "sora", "project_id": "demo_manzai"},
    )
    r2 = client.post(
        "/api/shots/S02/synth",
        json={"provider": "edge_tts", "text": "two", "character": "sora", "project_id": "demo_manzai"},
    )
    assert r1.status_code == 200 and r2.status_code == 200
    assert len(app.state.provider_cache) == 1


@pytest.mark.parametrize("sampwidth", [1, 2, 4])
def test_compute_mouth_envelope_supports_8_16_32_bit_pcm(tmp_path: Path, sampwidth: int) -> None:
    wav_p = tmp_path / f"tone_{sampwidth}b.wav"
    _write_test_wav(wav_p, sampwidth=sampwidth)
    env = compute_mouth_envelope(wav_p, fps=30)
    assert len(env) >= 7
    assert max(env) == 1.0


def test_mcp_server_malformed_json_returns_32700() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "dubbing_pipeline.mcp_server"],
        input="{not-valid-json\n" + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
        env={**dict(__import__("os").environ), "PYTHONPATH": str(REPO_ROOT / "src")},
        timeout=10,
    )
    assert proc.returncode == 0
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["error"]["code"] == -32700
    assert lines[1]["id"] == 1
    assert "tools" in lines[1]["result"]


def test_audio_cache_compute_key_stability() -> None:
    req = TTSRequest(
        shot_id="S01",
        character="sora",
        voice_id="sora_v1",
        text="你好世界",
        emotion="neutral",
        speed=1.0,
        audio_format="wav",
    )
    import hashlib

    canonical = {
        "provider": "mock",
        "voice_id": "sora_v1",
        "text": "你好世界",
        "emotion": "neutral",
        "speed": 1.0,
        "audio_format": "wav",
        "extra_params": {},
    }
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
    expected = hashlib.sha256(raw).hexdigest()[:24]
    assert AudioCacheManager.compute_key("mock", req) == expected
