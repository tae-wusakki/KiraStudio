from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from dubbing_pipeline.mcp_server import TOOLS, call_tool, handle_rpc_request
from dubbing_pipeline.parser import load_script

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = REPO_ROOT / "packs" / "demo_sample"


def test_new_demo_scripts_parse_cleanly() -> None:
    bi = load_script(DEMO_PACK / "scripts" / "demo_bilingual_zh_ja.yaml")
    assert bi.project_id == "demo_bilingual_zh_ja"
    assert len(bi.shots) == 4
    assert [s.lang for s in bi.shots] == ["zh", "ja", "auto", "auto"]

    png = load_script(DEMO_PACK / "scripts" / "demo_png_sprites.yaml")
    assert png.project_id == "demo_png_sprites"
    assert len(png.shots) == 2
    assert png.shots[0].stage is not None
    assert png.shots[0].stage.left is not None
    assert png.shots[0].stage.left.image == "assets/chars/sora_open.png"


def test_doctor_json_cli() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "dubbing_pipeline.cli", "doctor", "--json", "--pack", str(DEMO_PACK)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**dict(__import__("os").environ), "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["pack"]["valid"] is True
    assert data["pack"]["name"] == "demo_sample"
    assert data["pack"]["scripts_count"] >= 3
    assert "gpt_sovits_9880" in data["services"]


def test_mcp_server_rpc_and_all_5_tools(tmp_path: Path, monkeypatch) -> None:
    from _fake_tts import FakeTestTTSProvider

    monkeypatch.setattr(
        "dubbing_pipeline.mcp_server.create_tts_provider",
        lambda name, settings, voice_refs_path=None: FakeTestTTSProvider(provider_name=name),
    )
    init_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["serverInfo"]["name"] == "kirastudio-mcp"

    list_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert names == {
        "list_pack_assets",
        "validate_script",
        "synth_line",
        "render_preview",
        "export_resolve",
        "direct_script",
    }
    assert len(TOOLS) == 6

    # 1. list_pack_assets
    assets = call_tool("list_pack_assets", {"pack_dir": str(DEMO_PACK)})
    assert assets["pack"] == "demo_sample"
    assert set(assets["characters"]) == {"sora", "hana"}

    # 2. validate_script
    val = call_tool("validate_script", {"script_path": str(DEMO_PACK / "scripts" / "demo_bilingual_zh_ja.yaml")})
    assert val["valid"] is True
    assert val["shot_count"] == 4

    # 3. synth_line
    out_wav = tmp_path / "line.wav"
    syn = call_tool(
        "synth_line",
        {
            "text": "ちょっと休憩しようよ",
            "character": "hana",
            "provider": "edge_tts",
            "lang": "auto",
            "pack_dir": str(DEMO_PACK),
            "out_wav": str(out_wav),
        },
    )
    assert syn["resolved_lang"] == "ja"
    assert out_wav.is_file() and syn["duration_sec"] > 0

    # 4. render_preview
    prev = call_tool(
        "render_preview",
        {
            "script_path": str(DEMO_PACK / "scripts" / "demo_png_sprites.yaml"),
            "pack_dir": str(DEMO_PACK),
            "provider": "edge_tts",
            "output_dir": str(tmp_path / "out"),
        },
    )
    assert prev["total_shots"] == 2
    manifest_path = Path(prev["manifest_path"])
    assert manifest_path.is_file()

    # 5. export_resolve
    exp = call_tool("export_resolve", {"manifest_path": str(manifest_path)})
    assert exp["status"] == "ready"
    assert exp["shot_count"] == 2
