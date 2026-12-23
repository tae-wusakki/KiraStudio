from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from dubbing_pipeline.director_agent import enrich_dialogue_to_script, script_to_yaml
from dubbing_pipeline.mcp_server import call_tool
from dubbing_pipeline.parser import Shot, load_script
from dubbing_pipeline.pipeline import run_pipeline_sync
from dubbing_pipeline.providers.base import VisualRequest
from dubbing_pipeline.providers.comfyui_client import (
    ComfyUIVisualProvider,
    build_i2v_workflow_payload,
    plan_highlight_jobs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = REPO_ROOT / "packs" / "demo_sample"


def test_director_dsl_shorthand_and_structured_parse() -> None:
    s = Shot(
        shot_id="S01",
        character="sora",
        text="测试简写",
        director=["close_up", "overlap", "dead_air"],  # type: ignore[list-item]
    )
    assert [c.type for c in s.director] == ["close_up", "overlap", "dead_air"]
    assert s.director[0].zoom == 1.22
    assert s.director[1].sec == 0.25
    assert s.director[2].sec == 0.8


def test_galgame_demo_runs_with_overlap_dead_air_and_i2v_queue(tmp_path: Path, monkeypatch) -> None:
    from _fake_tts import FakeTestTTSProvider

    monkeypatch.setattr(
        "dubbing_pipeline.pipeline.runner.create_tts_provider",
        lambda name, settings, voice_refs_path=None: FakeTestTTSProvider(provider_name=name),
    )
    script_path = DEMO_PACK / "scripts" / "demo_galgame_16x9.yaml"
    doc = load_script(script_path)
    assert doc.template == "galgame_16x9"
    assert doc.aspect_ratio == "16:9"

    summary = run_pipeline_sync(
        script_path=script_path,
        characters_path=DEMO_PACK / "characters.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        provider_override="edge_tts",
        base_dir=tmp_path,
        output_dir_override=tmp_path / "out",
    )
    assert summary.template == "galgame_16x9"
    assert summary.aspect_ratio == "16:9"
    assert summary.total_shots == 4
    assert summary.pending_visual_count == 1

    s1, s2, s3, s4 = summary.shots
    # S02 has overlap=0.25 -> starts before S01.end + pause_after
    assert s2.overlap_sec > 0
    assert s2.timeline_start_sec < s1.timeline_end_sec + s1.pause_after
    # S03 has dead_air=0.8 -> pushes S04 start after S03.end + pause_after + dead_air
    assert s3.dead_air_sec == 0.8
    assert s4.timeline_start_sec >= round(s3.timeline_end_sec + s3.pause_after + 0.8 - 0.01, 3)

    manifest_data = json.loads(Path(summary.manifest_path).read_text(encoding="utf-8"))
    jobs = plan_highlight_jobs(manifest_data)
    assert len(jobs) == 1
    assert jobs[0]["shot_id"] == "S04"
    assert jobs[0]["workflow_payload"]["inputs"]["visual_mode"] == "comfy_i2v"
    assert "sunset" in jobs[0]["workflow_payload"]["inputs"]["motion_prompt"]


def test_director_agent_enriches_plain_dialogue_and_cli(tmp_path: Path) -> None:
    raw = (
        "sora: 今天的排练先从开场白开始。\n"
        "hana: 等等！先喝杯咖啡再说嘛！\n"
        "sora: ……你每次都是这样。\n"
        "hana: じゃあ、夕陽のステージに行こう！ [I2V: golden hour stage lights sweeping slowly]\n"
    )
    doc = enrich_dialogue_to_script(raw, template="galgame_16x9", project_id="auto_dir")
    assert doc.template == "galgame_16x9"
    assert doc.aspect_ratio == "16:9"
    assert len(doc.shots) == 4
    # S02 should detect overlap + close_up + coffee prop
    s2_types = {c.type for c in doc.shots[1].director}
    assert "overlap" in s2_types and "close_up" in s2_types
    assert len(doc.shots[1].props) == 1
    # S03 should detect dead_air
    assert any(c.type == "dead_air" for c in doc.shots[2].director)
    # S04 should detect ja + comfy_i2v
    assert doc.shots[3].lang == "ja"
    assert doc.shots[3].visual_mode.value == "comfy_i2v"
    assert "golden hour" in (doc.shots[3].motion_prompt or "")

    yaml_text = script_to_yaml(doc)
    assert "galgame_16x9" in yaml_text

    # CLI direct test
    in_txt = tmp_path / "raw.txt"
    out_yaml = tmp_path / "out.yaml"
    in_txt.write_text(raw, encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable, "-m", "dubbing_pipeline.cli", "direct",
            str(in_txt), "--out", str(out_yaml), "--template", "galgame_16x9", "--project-id", "cli_dir",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**dict(os.environ), "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert proc.returncode == 0, proc.stderr
    loaded = load_script(out_yaml)
    assert loaded.project_id == "cli_dir"
    assert len(loaded.shots) == 4

    # MCP direct_script tool
    mcp_res = call_tool("direct_script", {"raw_dialogue": raw, "template": "split_stage_9x16", "project_id": "mcp_dir"})
    assert mcp_res["shot_count"] == 4
    assert mcp_res["template"] == "split_stage_9x16"


def test_comfyui_payload_and_offline_health() -> None:
    req = VisualRequest(shot_id="S09", visual_mode="comfy_i2v", motion_prompt="slow zoom", duration_sec=3.5)
    payload = build_i2v_workflow_payload(req)
    assert payload["workflow_id"] == "minimax_h3_i2v"
    assert len(payload["cache_key"]) == 24
    assert payload["inputs"]["duration_sec"] == 3.5

    # Unreachable local port should cleanly return False
    client = ComfyUIVisualProvider(base_url="http://127.0.0.1:59999")
    assert client.check_health(timeout_sec=0.3) is False
