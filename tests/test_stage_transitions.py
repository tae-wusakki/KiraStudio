from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_SCRIPT = REPO_ROOT / "stage-renderer" / "scripts" / "export_edit_bundle.py"
BAKE_SCRIPT = REPO_ROOT / "stage-renderer" / "scripts" / "bake_live2d_30fps_alpha.mjs"


def _load_merge_fn():
    spec = importlib.util.spec_from_file_location("export_edit_bundle", EXPORT_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.merge_consecutive_backgrounds


def test_merge_consecutive_backgrounds_zero_gaps() -> None:
    merge_fn = _load_merge_fn()
    shot_timings = [
        {"shot_id": "S01", "start_frame": 0, "duration_frames": 90, "start_sec": 0.0, "duration_sec": 3.0, "theater_bg": "notebook"},
        {"shot_id": "S02", "start_frame": 90, "duration_frames": 120, "start_sec": 3.0, "duration_sec": 4.0, "theater_bg": "notebook"},
        {"shot_id": "S03", "start_frame": 210, "duration_frames": 60, "start_sec": 7.0, "duration_sec": 2.0, "theater_bg": "chuni_purple"},
        {"shot_id": "S04", "start_frame": 270, "duration_frames": 100, "start_sec": 9.0, "duration_sec": 3.3333, "theater_bg": "notebook"},
        {"shot_id": "S05", "start_frame": 370, "duration_frames": 80, "start_sec": 12.3333, "duration_sec": 2.6667, "theater_bg": "notebook"},
    ]
    merged = merge_fn(shot_timings, fps=30)
    assert len(merged) == 3
    assert merged[0]["shot_ids"] == ["S01", "S02"]
    assert merged[0]["duration_frames"] == 210
    assert merged[1]["theater_bg"] == "chuni_purple"
    assert merged[2]["shot_ids"] == ["S04", "S05"]
    assert merged[2]["duration_frames"] == 180

    # Strict zero-gap continuity & total frame conservation
    assert sum(item["duration_frames"] for item in merged) == sum(s["duration_frames"] for s in shot_timings)
    for prev, curr in zip(merged, merged[1:]):
        assert prev["start_frame"] + prev["duration_frames"] == curr["start_frame"]


def test_bake_live2d_script_syntax_and_no_empty_slot_skip() -> None:
    src = BAKE_SCRIPT.read_text(encoding="utf-8")
    assert "if (!slot) continue;" not in src
    assert "__makeTransparentFrame" in src
    assert "transitionCfg" in src

    node_bin = shutil.which("node")
    if node_bin:
        proc = subprocess.run([node_bin, "--check", str(BAKE_SCRIPT)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
