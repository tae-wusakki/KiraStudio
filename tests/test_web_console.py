from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from dubbing_pipeline.web import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = REPO_ROOT / "packs" / "demo_sample"


def _copy_demo_pack(tmp_path: Path) -> Path:
    dst = tmp_path / "demo_sample"
    shutil.copytree(DEMO_PACK, dst)
    return dst


def test_web_console_full_api_flow(tmp_path: Path) -> None:
    pack_dir = _copy_demo_pack(tmp_path)
    app = create_app(
        pack_dir=pack_dir,
        script_path=pack_dir / "scripts" / "demo_manzai.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
    )
    client = TestClient(app)

    # 1. Index HTML
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "KiraStudio Web Console" in r_idx.text

    # 2. Load state
    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    state = r_state.json()
    assert state["pack"]["name"] == "demo_sample"
    assert len(state["script"]["shots"]) == 3
    assert {c["key"] for c in state["characters"]} == {"sora", "hana"}

    # 3. Edit and save YAML script
    shots = state["script"]["shots"]
    shots[0]["text"] = "控制台保存测试台词。"
    shots[0]["pause_after"] = 0.5
    r_save = client.post(
        "/api/script/save",
        json={"script_name": state["script_name"], "title": state["script"]["title"], "shots": shots},
    )
    assert r_save.status_code == 200
    assert r_save.json()["shot_count"] == 3

    # Verify read-back
    r_state2 = client.get("/api/state")
    assert r_state2.json()["script"]["shots"][0]["text"] == "控制台保存测试台词。"

    # 4. Synthesize single shot with mock and read back audio stream
    r_synth = client.post(
        "/api/shots/S01/synth",
        json={
            "provider": "mock",
            "text": "控制台保存测试台词。",
            "character": "sora",
            "emotion": "neutral",
            "lang": "zh",
            "speed": 1.0,
            "project_id": "demo_sample",
        },
    )
    assert r_synth.status_code == 200
    synth = r_synth.json()
    assert synth["duration_sec"] > 0
    assert synth["resolved_lang"] == "zh"

    r_audio = client.get(synth["audio_url"])
    assert r_audio.status_code == 200
    assert r_audio.content[:4] == b"RIFF"

    # 5. Run full episode
    r_run = client.post("/api/run", json={"script_name": state["script_name"], "provider": "mock"})
    assert r_run.status_code == 200
    summary = r_run.json()
    assert summary["total_shots"] == 3
    assert summary["generated"] == 3
    assert (tmp_path / "output" / "demo_sample" / "manifest.json").is_file()
