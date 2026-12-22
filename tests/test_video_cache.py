from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BAKE_SCRIPT = REPO_ROOT / "stage-renderer" / "scripts" / "bake_live2d_30fps_alpha.mjs"


def test_compute_shot_cache_key_determinism_and_sensitivity() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")

    probe = f"""
import {{ pathToFileURL }} from "node:url";
const {{ computeShotCacheKey }} = await import(pathToFileURL({json.dumps(str(BAKE_SCRIPT))}).href);

const base = {{
  side: "left",
  character: "sora",
  nFrames: 60,
  expName: "smile01",
  emotion: "happy",
  motionGroup: "idle01",
  allowClosedEyes: false,
  speaking: true,
  enter: true,
  exit: false,
  prevSpeaking: false,
  mouthSamples: [0, 0.25, 0.75, 0.1],
  midCuesByFrame: {{ 15: {{ expName: "surprised", motionGroup: "happy01", emotion: "surprised" }} }},
  camera: {{ framing: "wide", move: "none", target: "auto", intensity: 1.0, transition_frames: 8, activeSpeakerSide: "left" }},
  assetFingerprint: {{ model_json: {{ size: 123, mtimeMs: 1000 }}, meta_json: {{ size: 45, mtimeMs: 2000 }} }},
}};

const k0 = computeShotCacheKey(base);
const k0_again = computeShotCacheKey({{ ...base, mouthSamples: [0, 0.2504, 0.7496, 0.1] }});
const k_emo = computeShotCacheKey({{ ...base, emotion: "surprised" }});
const k_cam = computeShotCacheKey({{ ...base, camera: {{ ...base.camera, framing: "hard_cut_closeup" }} }});
const k_mouth = computeShotCacheKey({{ ...base, mouthSamples: [0, 0.25, 0.9, 0.1] }});
const k_enter = computeShotCacheKey({{ ...base, enter: false }});
const k_exit = computeShotCacheKey({{ ...base, exit: true }});
const k_prevSpk = computeShotCacheKey({{ ...base, prevSpeaking: true }});
const k_frames = computeShotCacheKey({{ ...base, nFrames: 61 }});
const k_asset = computeShotCacheKey({{ ...base, assetFingerprint: {{ model_json: {{ size: 124, mtimeMs: 1000 }}, meta_json: {{ size: 45, mtimeMs: 2000 }} }} }});
const k_unrelated = computeShotCacheKey({{ ...base, shotId: "S99", text: "ignored metadata" }});

process.stdout.write(JSON.stringify({{
  k0, k0_again, k_emo, k_cam, k_mouth, k_enter, k_exit, k_prevSpk, k_frames, k_asset, k_unrelated
}}));
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", probe],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    out = json.loads(proc.stdout)
    k0 = out["k0"]
    assert len(k0) == 20
    assert out["k0_again"] == k0
    assert out["k_unrelated"] == k0
    for field in ("k_emo", "k_cam", "k_mouth", "k_enter", "k_exit", "k_prevSpk", "k_frames", "k_asset"):
        assert out[field] != k0, f"Expected hash change for {field}, got same {k0}"


def test_prores_concat_stream_copy_preserves_exact_frame_count(tmp_path: Path) -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe not installed")

    clip1 = tmp_path / "c1.mov"
    clip2 = tmp_path / "c2.mov"
    out_mov = tmp_path / "joined.mov"

    for clip, color, frames in ((clip1, "0x336699", 15), (clip2, "0x996633", 20)):
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", f"color=c={color}@0.5:s=160x120:r=30",
                "-frames:v", str(frames),
                "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-alpha_bits", "16",
                "-an", str(clip),
            ],
            check=True,
        )

    concat_list = tmp_path / "list.txt"
    c1_posix = clip1.resolve().as_posix()
    c2_posix = clip2.resolve().as_posix()
    concat_list.write_text(f"file '{c1_posix}'\nfile '{c2_posix}'\n", encoding="utf-8")

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(out_mov)],
        check=True,
    )
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries", "stream=nb_read_frames",
            "-of", "csv=p=0", str(out_mov),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(probe.stdout.strip()) == 35


def test_bake_script_has_cache_atomic_write_and_browser_skip_guards() -> None:
    src = BAKE_SCRIPT.read_text(encoding="utf-8")
    assert "KIRA_VIDEO_CACHE_DIR" in src
    assert "--no-cache" in src
    assert "window.__breathClockSec = 0;" in src
    assert "fs.renameSync(tmpMov, proresCache)" in src
    assert "fs.renameSync(tmpWebm, webmCache)" in src
    assert "skipping Chromium launch" in src
    assert "concatClips(" in src
    assert "probeReadFrames(" in src
    # Must lazy-load playwright-core so CI without node_modules can import pure helpers
    assert 'from "playwright-core"' not in src
    assert 'await import("playwright-core")' in src


def test_compute_shot_cache_key_runs_without_node_modules(tmp_path: Path) -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")

    isolated_dir = tmp_path / "isolated_scripts"
    isolated_dir.mkdir()
    shutil.copy2(BAKE_SCRIPT, isolated_dir / "bake_live2d_30fps_alpha.mjs")
    shutil.copy2(BAKE_SCRIPT.parent / "camera_math.mjs", isolated_dir / "camera_math.mjs")

    probe = f"""
import {{ pathToFileURL }} from "node:url";
const {{ computeShotCacheKey }} = await import(
  pathToFileURL({json.dumps(str(isolated_dir / "bake_live2d_30fps_alpha.mjs"))}).href
);
const key = computeShotCacheKey({{
  side: "left",
  character: "sora",
  nFrames: 30,
  expName: "default",
  emotion: "neutral",
  motionGroup: "idle01",
  allowClosedEyes: false,
  speaking: true,
  enter: true,
  exit: true,
  prevSpeaking: false,
  mouthSamples: [0, 0.5, 0.1],
  midCuesByFrame: {{}},
  camera: null,
  assetFingerprint: null,
}});
process.stdout.write(key);
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", probe],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert len(proc.stdout.strip()) == 20
