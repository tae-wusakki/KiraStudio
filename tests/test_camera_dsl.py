from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from dubbing_pipeline.director_agent import enrich_dialogue_to_script
from dubbing_pipeline.parser import CameraSpec, Shot, load_script
from dubbing_pipeline.pipeline import run_pipeline_sync
from dubbing_pipeline.video import (
    CAMERA_FRAMINGS,
    CAMERA_MOVES,
    check_corners_covered,
    evaluate_camera_frame,
)
from dubbing_pipeline.web import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = REPO_ROOT / "packs" / "demo_sample"
STAGE_DIR = REPO_ROOT / "stage-renderer"
EXPORT_BUNDLE_SCRIPT = STAGE_DIR / "scripts" / "export_edit_bundle.py"
EXPORT_FCPXML_SCRIPT = STAGE_DIR / "scripts" / "export_fcpxml.py"


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_camera_spec_shorthand_object_compat_and_validation() -> None:
    s_hard = Shot(shot_id="S01", character="sora", text="哈？", camera="hard_cut_closeup")  # type: ignore[arg-type]
    assert s_hard.camera is not None
    assert s_hard.camera.framing == "hard_cut_closeup"
    assert s_hard.camera.move == "none"
    assert s_hard.camera.transition_frames == 0

    s_move = Shot(shot_id="S02", character="sora", text="推近", camera="dutch_left")  # type: ignore[arg-type]
    assert s_move.camera is not None
    assert s_move.camera.framing == "wide"
    assert s_move.camera.move == "dutch_left"

    s_obj = Shot(
        shot_id="S03",
        character="hana",
        text="对象形式",
        camera={"framing": "close_up", "move": "slow_push", "target": "left", "intensity": 1.3},  # type: ignore[arg-type]
    )
    assert s_obj.camera is not None
    assert s_obj.camera.framing == "close_up"
    assert s_obj.camera.move == "slow_push"
    assert s_obj.camera.target == "left"
    assert s_obj.camera.intensity == 1.3

    # hard_cut_closeup always forces transition_frames = 0 even if explicitly passed > 0
    forced = CameraSpec(framing="hard_cut_closeup", transition_frames=12)
    assert forced.transition_frames == 0

    # Backward compatibility with legacy director: [close_up]
    s_legacy = Shot(shot_id="S04", character="sora", text="旧写法", director=["close_up"])  # type: ignore[list-item]
    eff = s_legacy.resolve_effective_camera()
    assert eff is not None
    assert eff.framing == "close_up"
    assert eff.move == "none"

    # Invalid values rejected
    with pytest.raises(ValidationError):
        Shot(shot_id="E1", character="sora", text="bad", camera="invalid_preset")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Shot(shot_id="E2", character="sora", text="bad", camera={"framing": "ultra_mega"})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Shot(shot_id="E3", character="sora", text="bad", camera={"intensity": 3.5})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Shot(shot_id="E4", character="sora", text="bad", camera={"target": "bottom"})  # type: ignore[arg-type]


def test_camera_math_safe_zoom_floor_and_hard_cut_all_combos() -> None:
    dur = 60
    sample_frames = [0, dur // 2, dur - 1]
    for w, h in ((1080, 980), (1920, 1080)):
        for framing in CAMERA_FRAMINGS:
            for move in CAMERA_MOVES:
                for side in ("left", "right", "center"):
                    spec = CameraSpec(framing=framing, move=move, target="auto", intensity=1.2)  # type: ignore[arg-type]
                    for f in sample_frames:
                        st = evaluate_camera_frame(spec, f, dur, w, h, active_speaker_side=side)
                        assert st.scale >= st.safe_zoom_floor
                        assert check_corners_covered(w, h, st.scale, st.tx, st.ty, st.rotate_deg), (
                            f"Corner uncovered for {w}x{h} {framing}/{move}/{side} f={f}: {st}"
                        )
                    if framing == "hard_cut_closeup" and move == "none":
                        f0 = evaluate_camera_frame(spec, 0, dur, w, h, active_speaker_side=side)
                        f1 = evaluate_camera_frame(spec, dur - 1, dur, w, h, active_speaker_side=side)
                        assert f0.scale == f1.scale
                        assert f0.scale > 1.3


def test_python_ts_and_mjs_camera_parity() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")
    ts_pkg = STAGE_DIR / "node_modules" / "typescript" / "lib" / "typescript.js"
    if not ts_pkg.is_file():
        pytest.skip("typescript package not installed in stage-renderer/node_modules")

    cases = []
    dur = 60
    for framing in CAMERA_FRAMINGS:
        for move in CAMERA_MOVES:
            for f in (0, 30, 59):
                cases.append(
                    {
                        "camera": {"framing": framing, "move": move, "target": "auto", "intensity": 1.15},
                        "frame": f,
                        "duration_frames": dur,
                        "width": 1080,
                        "height": 980,
                        "active_speaker_side": "left" if (f % 2 == 0) else "right",
                    }
                )

    js_probe = f"""
import fs from "node:fs";
import path from "node:path";
import {{ createRequire }} from "node:module";
import {{ pathToFileURL }} from "node:url";

const require = createRequire({json.dumps(str(STAGE_DIR / "package.json"))});
const ts = require("typescript");
const tsPath = {json.dumps(str(STAGE_DIR / "src" / "camera" / "evaluateCamera.ts"))};
const mjsUrl = pathToFileURL({json.dumps(str(STAGE_DIR / "scripts" / "camera_math.mjs"))}).href;

const tsSrc = fs.readFileSync(tsPath, "utf-8");
const compiled = ts.transpileModule(tsSrc, {{
  compilerOptions: {{ module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 }},
}}).outputText;
const mod = {{ exports: {{}} }};
new Function("exports", "module", compiled)(mod.exports, mod);
const tsEval = mod.exports.evaluateCameraFrame;
const {{ evaluateCameraFrame: mjsEval }} = await import(mjsUrl);

const cases = JSON.parse(fs.readFileSync(0, "utf-8"));
const out = cases.map((c) => ({{
  ts: tsEval(c.camera, c.frame, c.duration_frames, c.width, c.height, c.active_speaker_side),
  mjs: mjsEval(c.camera, c.frame, c.duration_frames, c.width, c.height, c.active_speaker_side),
}}));
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", js_probe],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    js_results = json.loads(proc.stdout)
    assert len(js_results) == len(cases)

    for c, js_res in zip(cases, js_results):
        py_st = evaluate_camera_frame(
            c["camera"],
            c["frame"],
            c["duration_frames"],
            c["width"],
            c["height"],
            active_speaker_side=c["active_speaker_side"],
        )
        for label in ("ts", "mjs"):
            got = js_res[label]
            assert abs(py_st.scale - got["scale"]) < 1e-3, (c, py_st, got)
            assert abs(py_st.tx - got["tx"]) < 1e-3, (c, py_st, got)
            assert abs(py_st.ty - got["ty"]) < 1e-3, (c, py_st, got)
            assert abs(py_st.rotate_deg - got["rotateDeg"]) < 1e-3, (c, py_st, got)


def test_web_save_script_preserves_camera_and_director(tmp_path: Path) -> None:
    pack_dir = tmp_path / "demo_sample"
    shutil.copytree(DEMO_PACK, pack_dir)
    app = create_app(
        pack_dir=pack_dir,
        script_path=pack_dir / "scripts" / "demo_camera_dsl.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
    )
    client = TestClient(app)

    state = client.get("/api/state", params={"script_name": "demo_camera_dsl.yaml"}).json()
    shots = state["script"]["shots"]
    assert shots[1]["camera"]["framing"] == "hard_cut_closeup"

    shots[0]["director"] = [{"type": "overlap", "sec": 0.2}]
    shots[0]["text"] = "更新后的开场台词，验证 camera 和 director 不丢失。"
    for s in shots:
        s.pop("audio_url", None)

    resp = client.post(
        "/api/script/save",
        json={"script_name": "demo_camera_dsl.yaml", "title": state["script"]["title"], "shots": shots},
    )
    assert resp.status_code == 200, resp.text

    reloaded = load_script(pack_dir / "scripts" / "demo_camera_dsl.yaml")
    assert reloaded.shots[0].camera is not None
    assert reloaded.shots[0].camera.move == "slow_push"
    assert [c.type for c in reloaded.shots[0].director] == ["overlap"]
    assert reloaded.shots[1].camera is not None
    assert reloaded.shots[1].camera.framing == "hard_cut_closeup"
    assert reloaded.shots[1].camera.transition_frames == 0
    assert reloaded.shots[2].camera is not None
    assert reloaded.shots[2].camera.move == "dutch_left"
    assert reloaded.shots[3].camera is not None
    assert reloaded.shots[3].camera.move == "shift_return"


def test_director_agent_assigns_camera_presets() -> None:
    raw = (
        "sora: 今天的排练先从开场白开始。\n"
        "hana: 等等？！你认真的吗？！\n"
        "sora: ……算了，先休息一下。\n"
        "hana: 你这个笨蛋别乱说！\n"
    )
    doc = enrich_dialogue_to_script(raw, template="split_stage_9x16", project_id="cam_auto")
    assert doc.shots[0].camera is not None
    assert doc.shots[0].camera.framing == "wide"
    assert doc.shots[0].camera.move == "none"
    assert doc.shots[1].camera is not None
    assert doc.shots[1].camera.framing == "hard_cut_closeup"
    assert doc.shots[1].camera.transition_frames == 0
    assert doc.shots[2].camera is not None
    assert doc.shots[2].camera.move == "slow_push"
    assert doc.shots[3].camera is not None
    assert doc.shots[3].camera.move == "dutch_left"


def test_demo_camera_manifest_and_fcpxml_keyframe_animation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from _fake_tts import FakeTestTTSProvider

    monkeypatch.setattr(
        "dubbing_pipeline.pipeline.runner.create_tts_provider",
        lambda name, settings, voice_refs_path=None: FakeTestTTSProvider(provider_name=name),
    )
    script_path = DEMO_PACK / "scripts" / "demo_camera_dsl.yaml"
    summary = run_pipeline_sync(
        script_path=script_path,
        characters_path=DEMO_PACK / "characters.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        provider_override="edge_tts",
        base_dir=tmp_path,
        output_dir_override=tmp_path / "out",
    )
    manifest_path = Path(summary.manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["shots"]) == 4
    assert manifest["shots"][0]["camera"]["move"] == "slow_push"
    assert manifest["shots"][1]["camera"]["framing"] == "hard_cut_closeup"
    assert manifest["shots"][1]["camera"]["transition_frames"] == 0
    assert manifest["shots"][2]["camera"]["move"] == "dutch_left"
    assert manifest["shots"][3]["camera"]["move"] == "shift_return"

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")

    monkeypatch.setenv("KIRA_PACK_DIR", str(DEMO_PACK))
    monkeypatch.setenv("KIRA_PUBLIC_DIR", str(DEMO_PACK))
    export_mod = _load_script_module("export_edit_bundle", EXPORT_BUNDLE_SCRIPT)
    monkeypatch.setattr(sys, "argv", ["export_edit_bundle.py", "--manifest", str(manifest_path)])
    export_mod.main()

    bundle_dir = manifest_path.parent / "edit_bundle"
    spec = json.loads((bundle_dir / "timeline_spec.json").read_text(encoding="utf-8"))
    cam_segs = spec["camera_segments"]
    assert len(cam_segs) == 4
    assert cam_segs[0]["move"] == "slow_push"
    assert cam_segs[1]["framing"] == "hard_cut_closeup"
    assert any(b.get("camera_baked") for b in spec["tracks"]["background"])
    for b in spec["tracks"]["background"]:
        mov_p = bundle_dir / b["resolve_file"]
        assert mov_p.is_file() and mov_p.stat().st_size > 1000

    fcpxml_mod = _load_script_module("export_fcpxml", EXPORT_FCPXML_SCRIPT)
    out_xml = fcpxml_mod.build_fcpxml(manifest_path)
    assert out_xml.is_file()
    root = ET.parse(out_xml).getroot()
    assert root.tag == "fcpxml"
    kfs = root.findall(".//adjust-transform/param/keyframeAnimation")
    assert len(kfs) >= 12  # 4 dynamic shots * 3 params (position, scale, rotation)
    for ka in kfs:
        assert len(ka.findall("keyframe")) >= 2


def test_remotion_camera_rig_markers_and_static_boundaries() -> None:
    manzai_src = (STAGE_DIR / "src" / "ManzaiStage.tsx").read_text(encoding="utf-8")
    galgame_src = (STAGE_DIR / "src" / "GalgameStage.tsx").read_text(encoding="utf-8")
    assert "data-camera-rig" in manzai_src
    assert "evaluateCameraFrame" in manzai_src
    assert "data-camera-rig" in galgame_src
    assert "evaluateCameraFrame" in galgame_src
    # Bottom theater must remain OUTSIDE camera rig in ManzaiStage
    rig_idx = manzai_src.index("data-camera-rig")
    theater_idx = manzai_src.index("<TheaterBackground")
    assert rig_idx < theater_idx
    assert manzai_src.count("data-camera-rig") == 1
    assert galgame_src.count("data-camera-rig") == 1


def test_bake_live2d_decouples_prores_camera_and_webm_raw_tracks() -> None:
    bake_path = STAGE_DIR / "scripts" / "bake_live2d_30fps_alpha.mjs"
    src = bake_path.read_text(encoding="utf-8")

    # Ensure ProRes and WebM writers are tagged separately and routed to distinct buffers
    assert 'kind: "prores"' in src
    assert 'kind: "webm"' in src
    assert "wantRawFrames" in src
    assert "rawFrames: rawOut" in src
    assert 'entry.kind === "webm" ? rawBuf : camBuf' in src
    assert "compositeWithOutline(fx, null, true)" in src
    # Single WebGL render per frame inside __renderBatch
    batch_start = src.index("window.__renderBatch = async function")
    batch_end = src.index("function startServer()")
    batch_body = src[batch_start:batch_end]
    assert batch_body.count("app.renderer.render(app.stage)") == 1
    # Preserve test_stage_transitions invariant
    assert "if (!slot) continue;" not in src

    # Behavioral check on the extracted isNonIdentityCam + compositeWithOutline transform branching
    node_bin = shutil.which("node")
    if node_bin:
        fn_start = src.index("function isNonIdentityCam(cam)")
        fn_end = src.index("window.__makeTransparentFrame =")
        extracted = src[fn_start:fn_end].replace("${CANVAS_W}", "720").replace("${CANVAS_H}", "1008")
        probe = f"""
const ops = [];
const makeCtx = () => ({{
  clearRect: () => {{}},
  save: () => ops.push("save"),
  restore: () => ops.push("restore"),
  translate: (x, y) => ops.push(["translate", x, y]),
  rotate: (r) => ops.push(["rotate", r]),
  scale: (sx, sy) => ops.push(["scale", sx, sy]),
  fillRect: () => {{}},
  drawImage: () => {{}},
  globalCompositeOperation: "source-over",
  globalAlpha: 1,
  filter: "none",
  fillStyle: "#FFF",
}});
const window = {{
  __glCanvas: {{}},
  __maskCanvas: {{}},
  __maskCtx: makeCtx(),
  __outCtx: makeCtx(),
  __outCanvas: {{ toDataURL: () => "data:image/png;base64,AA==" }},
}};
const OFFSETS = [[0, 0]];
{extracted}
const idRes = isNonIdentityCam({{ scale: 1, tx: 0, ty: 0, rotateDeg: 0 }});
const dynRes = isNonIdentityCam({{ scale: 1.24, tx: 30, ty: 10, rotateDeg: -4.2 }});
ops.length = 0;
compositeWithOutline({{ alpha: 1, offsetX: 0, scale: 1, brightness: 1 }}, {{ scale: 1.24, tx: 30, ty: 10, rotateDeg: -4.2, pivotX: 615.6, pivotY: 450 }}, false);
const camRotated = ops.some((o) => Array.isArray(o) && o[0] === "rotate");
ops.length = 0;
compositeWithOutline({{ alpha: 1, offsetX: 0, scale: 1, brightness: 1 }}, null, true);
const rawRotated = ops.some((o) => Array.isArray(o) && o[0] === "rotate");
process.stdout.write(JSON.stringify({{ idRes, dynRes, camRotated, rawRotated }}));
"""
        proc = subprocess.run([node_bin, "-e", probe], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)
        assert out == {"idRes": False, "dynRes": True, "camRotated": True, "rawRotated": False}, out

