from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Callable

from fastapi.testclient import TestClient

from dubbing_pipeline.web import create_app
from dubbing_pipeline.web.jobs import parse_remotion_progress

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = REPO_ROOT / "packs" / "demo_sample"


def _copy_demo_pack(tmp_path: Path) -> Path:
    dst = tmp_path / "demo_sample"
    shutil.copytree(DEMO_PACK, dst)
    return dst


def _wait_job(client: TestClient, job_id: str, timeout_sec: float = 10.0) -> tuple[dict, list[float]]:
    seen_progress: list[float] = []
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        data = r.json()
        p = float(data["progress"])
        if not seen_progress or seen_progress[-1] != p:
            seen_progress.append(p)
        if data["status"] in ("succeeded", "failed"):
            return data, seen_progress
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_sec}s")


def test_parse_remotion_progress_formats() -> None:
    p1, s1, d1 = parse_remotion_progress("Bundling 60%")
    assert p1 is not None and 0 < p1 < 15 and s1 == "准备素材" and "60%" in (d1 or "")

    p2, s2, d2 = parse_remotion_progress("Rendered 420/1630")
    assert p2 is not None and 15 < p2 < 90 and s2 == "渲染帧" and d2 == "420/1630 帧"

    p3, s3, d3 = parse_remotion_progress("Encoding video 80%")
    assert p3 is not None and 90 < p3 <= 100 and s3 == "封装编码"

    p4, s4, d4 = parse_remotion_progress("just an informational log line")
    assert p4 is None and s4 is None and d4 is None


def test_web_console_full_api_flow(tmp_path: Path) -> None:
    pack_dir = _copy_demo_pack(tmp_path)
    from _fake_tts import make_fake_tts_factory

    app = create_app(
        pack_dir=pack_dir,
        script_path=pack_dir / "scripts" / "demo_manzai.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
        tts_provider_factory=make_fake_tts_factory,
    )
    client = TestClient(app)

    # 1. Index HTML
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "KiraStudio Web Console" in r_idx.text
    assert "出预览视频" in r_idx.text
    assert "导出/铺进达芬奇" in r_idx.text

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
            "provider": "edge_tts",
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

    # 5. Legacy synchronous run endpoint
    r_run = client.post("/api/run", json={"script_name": state["script_name"], "provider": "edge_tts"})
    assert r_run.status_code == 200
    summary = r_run.json()
    assert summary["total_shots"] == 3
    assert (tmp_path / "output" / "demo_sample" / "manifest.json").is_file()


def test_async_jobs_progress_render_and_resolve_export(tmp_path: Path) -> None:
    pack_dir = _copy_demo_pack(tmp_path)

    async def fake_runner(cmd: list[str], cwd: Path, on_line: Callable[[str], None]) -> int:
        joined = " ".join(cmd)
        if "render_manifest.mjs" in joined:
            on_line("Bundling 50%")
            on_line("Rendered 50/100")
            on_line("Rendered 100/100")
            on_line("Encoding video 100%")
            out_mp4 = Path(cmd[-1])
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
            return 0
        if "export_edit_bundle.py" in joined:
            on_line("Exported edit_bundle")
            return 0
        if "import_to_resolve.py" in joined:
            on_line("DaVinci Resolve is not running")
            return 1
        return 0

    from _fake_tts import make_fake_tts_factory

    app = create_app(
        pack_dir=pack_dir,
        script_path=pack_dir / "scripts" / "demo_manzai.yaml",
        settings_path=REPO_ROOT / "configs" / "settings.yaml",
        base_dir=tmp_path,
        command_runner=fake_runner,
        tts_provider_factory=make_fake_tts_factory,
    )
    client = TestClient(app)

    # 1. Async episode run with monotonic real progress to 100%
    r_async = client.post("/api/run/async", json={"script_name": "demo_manzai.yaml", "provider": "edge_tts"})
    assert r_async.status_code == 200
    job_run, progress_seq = _wait_job(client, r_async.json()["job_id"])
    assert job_run["status"] == "succeeded"
    assert job_run["progress"] == 100.0
    assert progress_seq == sorted(progress_seq)
    assert any("3/3 句" in line for line in job_run["logs"])

    # 2. Render preview (mock Remotion subprocess) + video stream readback
    r_ren = client.post("/api/render/preview", json={"script_name": "demo_manzai.yaml"})
    assert r_ren.status_code == 200
    job_ren, _ = _wait_job(client, r_ren.json()["job_id"])
    assert job_ren["status"] == "succeeded"
    assert job_ren["progress"] == 100.0
    assert any("Rendered 100/100" in line for line in job_ren["logs"])
    video_url = job_ren["result"]["video_url"]
    assert video_url
    r_vid = client.get(video_url)
    assert r_vid.status_code == 200
    assert b"ftypmp42" in r_vid.content

    # 3. Export to Resolve (auto_import=True when Resolve not running -> graceful message)
    r_exp = client.post("/api/export/resolve", json={"script_name": "demo_manzai.yaml", "auto_import": True})
    assert r_exp.status_code == 200
    job_exp, _ = _wait_job(client, r_exp.json()["job_id"])
    assert job_exp["status"] == "succeeded"
    assert job_exp["progress"] == 100.0
    assert job_exp["result"]["resolve_imported"] is False
    assert "DaVinci Resolve" in job_exp["detail"]
