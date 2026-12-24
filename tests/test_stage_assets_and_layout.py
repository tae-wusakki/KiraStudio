from __future__ import annotations

import base64
import json
import shutil
import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient

from dubbing_pipeline.parser.models import StageSlot
from dubbing_pipeline.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/j0sAAAAASUVORK5CYII="
)


def _prepare_temp_pack(tmp_path: Path) -> Path:
    src_pack = REPO_ROOT / "packs" / "demo_sample"
    dst_pack = tmp_path / "demo_pack"
    shutil.copytree(src_pack, dst_pack)
    return dst_pack


def test_stage_slot_layout_defaults_and_custom_values() -> None:
    s_default = StageSlot(character="sora")
    assert s_default.scale == 1.0
    assert s_default.offset_x == 0.0
    assert s_default.offset_y == 0.0

    s_custom = StageSlot(character="hana", scale=1.25, offset_x=-40.0, offset_y=15.5)
    assert s_custom.scale == 1.25
    assert s_custom.offset_x == -40.0
    assert s_custom.offset_y == 15.5


def test_stage_assets_inspect_upload_library_file_bind_and_sync(tmp_path: Path) -> None:
    pack_dir = _prepare_temp_pack(tmp_path)
    from _fake_tts import make_fake_tts_factory

    app = create_app(pack_dir=pack_dir, base_dir=tmp_path, tts_provider_factory=make_fake_tts_factory)
    client = TestClient(app)

    state = client.get("/api/state").json()
    project_id = state["script"]["project_id"]
    script_name = state["script_name"]
    first_shot_id = state["script"]["shots"][0]["shot_id"]
    first_char = state["characters"][0]["key"]

    # 1. sync-preview-audio returns 400 when any shot audio is missing
    sync_missing = client.post(
        f"/api/assets/{project_id}/sync-preview-audio",
        json={"script_name": script_name},
    )
    assert sync_missing.status_code == 400

    # 2. Initial assets inspection works (no files in tmp stage-renderer/public)
    assets0 = client.get(f"/api/assets/{project_id}", params={"script_name": script_name})
    assert assets0.status_code == 200
    a0 = assets0.json()
    assert a0["project_id"] == project_id
    assert a0["preview_audio_ready_count"] == 0
    assert a0["total_shots"] == len(state["script"]["shots"])

    # 3. Upload validation rejects bad ext / invalid base64 / empty / traversal
    assert (
        client.post(
            f"/api/assets/{project_id}/upload",
            json={
                "filename": "evil.exe",
                "content_base64": base64.b64encode(b"abc").decode("ascii"),
                "category": "bg",
            },
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/api/assets/{project_id}/upload",
            json={
                "filename": "bad.png",
                "content_base64": "!!!not-base64!!!",
                "category": "bg",
            },
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/api/assets/{project_id}/upload",
            json={
                "filename": "empty.png",
                "content_base64": "",
                "category": "bg",
            },
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/api/assets/{project_id}/upload",
            json={
                "filename": "ok.png",
                "content_base64": base64.b64encode(TINY_PNG_BYTES).decode("ascii"),
                "category": "bg",
                "target_path": "assets/../../escape.png",
            },
        ).status_code
        == 400
    )

    # 4. Upload bg PNG with bind_to_script=True and inspect library + file route
    b64_png = base64.b64encode(TINY_PNG_BYTES).decode("ascii")
    up_bg = client.post(
        f"/api/assets/{project_id}/upload",
        json={
            "filename": "stage_bg_test.png",
            "content_base64": b64_png,
            "category": "bg",
            "bind_to_script": True,
            "script_name": script_name,
        },
    )
    assert up_bg.status_code == 200
    up_bg_data = up_bg.json()
    assert up_bg_data["uploaded"] is True
    assert up_bg_data["path"] == "assets/bg/stage_bg_test.png"
    assert up_bg_data["script_updated"] is True

    lib = client.get(f"/api/assets/{project_id}/library")
    assert lib.status_code == 200
    lib_paths = [f["path"] for f in lib.json()["files"]]
    assert "assets/bg/stage_bg_test.png" in lib_paths

    file_resp = client.get(f"/api/assets/{project_id}/file/assets/bg/stage_bg_test.png")
    assert file_resp.status_code == 200
    assert file_resp.content == TINY_PNG_BYTES

    assert client.get(f"/api/assets/{project_id}/file/assets/../../secret.txt").status_code in (400, 404)

    # 5. Bind uploaded asset to a shot image + error cases
    bind_bad_shot = client.post(
        f"/api/assets/{project_id}/bind",
        json={
            "category": "image",
            "shot_id": "S999",
            "asset_path": "assets/bg/stage_bg_test.png",
            "script_name": script_name,
        },
    )
    assert bind_bad_shot.status_code == 404

    bind_missing_file = client.post(
        f"/api/assets/{project_id}/bind",
        json={
            "category": "image",
            "shot_id": first_shot_id,
            "asset_path": "assets/images/does_not_exist.png",
            "script_name": script_name,
        },
    )
    assert bind_missing_file.status_code == 404

    bind_ok = client.post(
        f"/api/assets/{project_id}/bind",
        json={
            "category": "image",
            "shot_id": first_shot_id,
            "asset_path": "assets/bg/stage_bg_test.png",
            "script_name": script_name,
        },
    )
    assert bind_ok.status_code == 200
    assert bind_ok.json()["bound"] is True
    assert bind_ok.json()["script"]["shots"][0]["image"] == "assets/bg/stage_bg_test.png"

    # 6. Synth all shots in mock mode, then sync-preview-audio writes real 30fps mouth_envelope
    for shot in state["script"]["shots"]:
        sr = client.post(
            f"/api/shots/{shot['shot_id']}/synth",
            json={
                "provider": "edge_tts",
                "text": shot["text"],
                "character": first_char,
                "project_id": project_id,
            },
        )
        assert sr.status_code == 200

    sync_ok = client.post(
        f"/api/assets/{project_id}/sync-preview-audio",
        json={"script_name": script_name},
    )
    assert sync_ok.status_code == 200
    sync_data = sync_ok.json()
    assert sync_data["synced"] is True
    assert sync_data["provider"] == "web_preview"
    assert sync_data["total_shots"] == len(state["script"]["shots"])

    manifest_file = Path(sync_data["manifest_path"])
    assert manifest_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    for mshot in manifest["shots"]:
        assert mshot["mouth_envelope_fps"] == 30
        assert isinstance(mshot["mouth_envelope"], list) and len(mshot["mouth_envelope"]) > 0

    # Verify uploaded asset now shows ready in /api/assets/{project_id}
    assets_after = client.get(f"/api/assets/{project_id}", params={"script_name": script_name}).json()
    assert assets_after["ready"] is True
    assert assets_after["missing_count"] == 0
    assert assets_after["preview_audio_ready_count"] == len(state["script"]["shots"])


def test_render_preview_blocks_missing_assets_and_render_manifest_exits_nonzero(tmp_path: Path) -> None:
    pack_dir = _prepare_temp_pack(tmp_path)
    # Create fake node_modules dir so /api/render/preview passes dependency check and hits strict missing-asset check
    (tmp_path / "stage-renderer" / "node_modules").mkdir(parents=True, exist_ok=True)
    scripts_dir = tmp_path / "stage-renderer" / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    isolated_render_script = scripts_dir / "render_manifest.mjs"
    shutil.copy2(REPO_ROOT / "stage-renderer" / "scripts" / "render_manifest.mjs", isolated_render_script)

    from _fake_tts import make_fake_tts_factory

    app = create_app(pack_dir=pack_dir, base_dir=tmp_path, tts_provider_factory=make_fake_tts_factory)
    client = TestClient(app)

    state = client.get("/api/state").json()
    project_id = state["script"]["project_id"]
    script_name = state["script_name"]

    # Create manifest referencing non-existent bgm / bg / shot image
    out_dir = tmp_path / "output" / project_id
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest_payload = {
        "project_id": project_id,
        "title": "missing asset test",
        "template": "split_stage_9x16",
        "bgm": "assets/bgm/missing_bgm.wav",
        "default_bg": "assets/bg/missing_bg.png",
        "shots": [
            {
                "shot_id": "S01",
                "character": "sora",
                "text": "test",
                "visual_mode": "static",
                "image_path": "assets/images/missing_s01.png",
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False), encoding="utf-8")

    # 1. API /api/render/preview strict missing-asset block
    resp = client.post("/api/render/preview", json={"script_name": script_name})
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]
    job_data: dict = {}
    for _ in range(40):
        jr = client.get(f"/api/jobs/{job_id}")
        assert jr.status_code == 200
        job_data = jr.json()
        if job_data["status"] in ("failed", "succeeded"):
            break
        time.sleep(0.05)
    assert job_data["status"] == "failed"
    assert job_data["stage"] == "缺素材"
    assert "missing_bgm.wav" in job_data["error"]
    assert "missing_bg.png" in job_data["error"]

    # 2. Direct node execution of isolated render_manifest.mjs also fails with MISSING_ASSETS:
    if shutil.which("node"):
        proc = subprocess.run(
            [
                "node",
                str(isolated_render_script),
                "--manifest",
                str(manifest_path),
                "--out",
                str(out_dir / "out.mp4"),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
        )
        assert proc.returncode != 0
        assert "MISSING_ASSETS:" in proc.stderr
        assert "missing_bgm.wav" in proc.stderr
        assert "missing_bg.png" in proc.stderr
        assert "missing_s01.png" in proc.stderr


def test_stage_2d_optional_image_dedup_and_extended_asset_categories(tmp_path: Path) -> None:
    import yaml

    pack_dir = _prepare_temp_pack(tmp_path)
    script_path = pack_dir / "scripts" / "test_stage2d_assets.yaml"
    script_data = {
        "project_id": "test_stage2d_assets",
        "title": "stage_2d assets test",
        "default_bg": "assets/bg/default_bg.png",
        "bgm": "assets/bgm/test_bgm.wav",
        "shots": [
            {
                "shot_id": "S01",
                "character": "sora",
                "text": "第一句",
                "emotion": "happy",
                "visual_mode": "stage_2d",
                "image": "assets/images/optional_s01.png",
                "background": "assets/bg/override_bg.png",
                "props": [
                    {"id": "coffee", "image": "assets/props/coffee.png", "style": "prop"},
                    {"id": "mini_sora", "image": "assets/ganso_chibi/sora.png", "style": "chibi"},
                ],
                "sfx": [{"name": "pop", "at_sec": 0.1}],
            },
            {
                "shot_id": "S02",
                "character": "sora",
                "text": "第二句（重复引用）",
                "emotion": "happy",
                "visual_mode": "stage_2d",
                "background": "assets/bg/override_bg.png",
                "props": [
                    {"id": "coffee", "image": "assets/props/coffee.png", "style": "prop"},
                    {"id": "mini_sora", "image": "assets/ganso_chibi/sora.png", "style": "chibi"},
                ],
                "sfx": [{"name": "pop", "at_sec": 0.2}],
            },
        ],
    }
    script_path.write_text(yaml.safe_dump(script_data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # Provide only the required bgm / bg / override / props / chibi / sfx; omit optional image & chars & sprites
    pub = tmp_path / "stage-renderer" / "public"
    for rel, content in [
        ("assets/bg/default_bg.png", TINY_PNG_BYTES),
        ("assets/bg/override_bg.png", TINY_PNG_BYTES),
        ("assets/bgm/test_bgm.wav", b"RIFF0000WAVEfmt "),
        ("assets/props/coffee.png", TINY_PNG_BYTES),
        ("assets/ganso_chibi/sora.png", TINY_PNG_BYTES),
        ("assets/sfx/pop.wav", b"RIFF0000WAVEfmt "),
    ]:
        p = pub / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)

    app = create_app(pack_dir=pack_dir, script_path=script_path, base_dir=tmp_path)
    client = TestClient(app)

    res = client.get("/api/assets/test_stage2d_assets", params={"script_name": script_path.name})
    assert res.status_code == 200
    data = res.json()
    assert data["ready"] is True
    assert data["missing_count"] == 0

    assets = data["assets"]
    # Optional S01 image is present with required=False and not counted in missing_count
    img_entries = [a for a in assets if a["category"] == "image"]
    assert len(img_entries) == 1
    assert img_entries[0]["required"] is False
    assert img_entries[0]["exists"] is False

    # Deduplication checks
    assert len([a for a in assets if a["category"] == "char"]) == 3  # sora closed/half/open
    assert all(a["required"] is False for a in assets if a["category"] == "char")
    assert len([a for a in assets if a["category"] == "sprite"]) == 1  # sora/happy
    assert all(a["required"] is False for a in assets if a["category"] == "sprite")
    assert len([a for a in assets if a["category"] == "prop"]) == 1
    assert len([a for a in assets if a["category"] == "chibi"]) == 1
    assert len([a for a in assets if a["category"] == "sfx"]) == 1
    assert len([a for a in assets if a["path"] == "assets/bg/override_bg.png"]) == 1


def test_stage_options_auto_discovery_live2d_and_sprites(tmp_path: Path, monkeypatch) -> None:
    l2d_root = tmp_path / "fake_live2d"
    sora_dir = l2d_root / "sora"
    sora_dir.mkdir(parents=True, exist_ok=True)
    (sora_dir / "model.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    (sora_dir / "meta.json").write_text(
        json.dumps(
            {
                "expression_names": ["default", "smile01"],
                "motion_names": ["idle01", "happy01", "idle01"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("KIRA_LIVE2D_DIR", str(l2d_root))

    sprite_sora = tmp_path / "stage-renderer" / "public" / "assets" / "sprites" / "sora"
    sprite_sora.mkdir(parents=True, exist_ok=True)
    (sprite_sora / "surprised_open.png").write_bytes(TINY_PNG_BYTES)
    (sprite_sora / "surprised_closed.png").write_bytes(TINY_PNG_BYTES)

    sprite_hana = tmp_path / "stage-renderer" / "public" / "assets" / "sprites" / "hana"
    sprite_hana.mkdir(parents=True, exist_ok=True)
    (sprite_hana / "shy_open.png").write_bytes(TINY_PNG_BYTES)

    pack_dir = _prepare_temp_pack(tmp_path)
    from _fake_tts import make_fake_tts_factory

    app = create_app(pack_dir=pack_dir, base_dir=tmp_path, tts_provider_factory=make_fake_tts_factory)
    client = TestClient(app)

    res = client.get("/api/stage/options")
    assert res.status_code == 200
    data = res.json()
    assert data["live2d_available"] is True
    assert data["characters"]["sora"]["source"] == "live2d+sprites"
    assert data["characters"]["sora"]["motions"] == ["happy01", "idle01"]
    assert set(data["characters"]["sora"]["expressions"]) == {"default", "smile01", "surprised"}
    assert data["characters"]["hana"]["source"] == "sprites"
    assert data["characters"]["hana"]["expressions"] == ["shy"]
    assert "wide" in data["camera_framings"]
    assert "slow_push" in data["camera_moves"]
    assert "auto" in data["camera_targets"]


def test_render_manifest_checks_missing_assets_before_writing_job_manifest(tmp_path: Path) -> None:
    if not shutil.which("node"):
        return
    scripts_dir = tmp_path / "stage-renderer" / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    isolated_script = scripts_dir / "render_manifest.mjs"
    shutil.copy2(REPO_ROOT / "stage-renderer" / "scripts" / "render_manifest.mjs", isolated_script)

    manifest_path = tmp_path / "input_manifest.json"
    manifest_payload = {
        "project_id": "precheck_order",
        "title": "order check",
        "template": "split_stage_9x16",
        "default_bg": "assets/bg/missing_bg.png",
        "shots": [
            {
                "shot_id": "S01",
                "visual_mode": "stage_2d",
                "image_path": "assets/images/optional_missing_in_stage2d.png",
                "background": "assets/bg/missing_override.png",
                "props": [
                    {"id": "p1", "image": "assets/props/missing_prop.png"},
                    {"id": "c1", "image": "assets/ganso_chibi/missing_chibi.png", "style": "chibi"},
                ],
                "sfx": [{"name": "missing_boom"}],
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False), encoding="utf-8")

    proc = subprocess.run(
        [
            "node",
            str(isolated_script),
            "--manifest",
            str(manifest_path),
            "--out",
            str(tmp_path / "out.mp4"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )
    assert proc.returncode != 0
    assert "MISSING_ASSETS:" in proc.stderr
    assert "missing_bg.png" in proc.stderr
    assert "missing_override.png" in proc.stderr
    assert "missing_prop.png" in proc.stderr
    assert "missing_chibi.png" in proc.stderr
    assert "assets/sfx/missing_boom.wav" in proc.stderr
    # stage_2d shot image_path must NOT be reported as missing required asset
    assert "optional_missing_in_stage2d.png" not in proc.stderr
    # Runtime public/job/manifest.json must NOT be written when pre-check fails
    assert not (tmp_path / "stage-renderer" / "public" / "job" / "manifest.json").exists()


def _create_dir_link(link_path: Path, target_dir: Path) -> None:
    import os

    link_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        assert proc.returncode == 0, f"mklink /J failed: {proc.stdout} {proc.stderr}"
    else:
        os.symlink(str(target_dir), str(link_path), target_is_directory=True)


def _remove_dir_link(link_path: Path) -> None:
    import os

    if link_path.exists() or link_path.is_symlink():
        if os.name == "nt":
            os.rmdir(link_path)
        else:
            os.unlink(link_path)


def test_stage_assets_junction_traversal_and_prop_bind(tmp_path: Path) -> None:
    import yaml

    repo_root = tmp_path / "repo"
    pack_dir = repo_root / "packs" / "demo_sample"
    shutil.copytree(REPO_ROOT / "packs" / "demo_sample", pack_dir)
    (repo_root / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "configs" / "settings.yaml", repo_root / "configs" / "settings.yaml")

    # External directory outside repo_root/stage-renderer/public (simulates Windows mklink /J mount)
    ext_root = tmp_path / "external_share"
    ext_files = {
        "bgm/shared_loop.wav": b"RIFF0000WAVEfmt bgm",
        "bg/shared_room.png": TINY_PNG_BYTES,
        "props/cup.png": TINY_PNG_BYTES,
        "ganso_chibi/mini.png": TINY_PNG_BYTES,
        "sfx/pop.wav": b"RIFF0000WAVEfmt sfx",
    }
    for rel, content in ext_files.items():
        p = ext_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)

    # Outside secret file that traversal attempts must NEVER reach
    outside_secret = tmp_path / "outside_secret.png"
    outside_secret.write_bytes(b"SECRET_DATA")

    assets_dir = repo_root / "stage-renderer" / "public" / "assets"
    created_links: list[Path] = []
    try:
        for sub in ("bgm", "bg", "props", "ganso_chibi", "sfx"):
            lp = assets_dir / sub
            _create_dir_link(lp, ext_root / sub)
            created_links.append(lp)

        script_path = pack_dir / "scripts" / "junction_test.yaml"
        script_data = {
            "project_id": "junction_test",
            "title": "junction test",
            "default_bg": "assets/bg/shared_room.png",
            "bgm": "assets/bgm/shared_loop.wav",
            "shots": [
                {
                    "shot_id": "S01",
                    "character": "sora",
                    "text": "测试联接目录素材",
                    "visual_mode": "stage_2d",
                    "props": [
                        {"id": "cup_prop", "image": "assets/props/cup.png", "style": "sticker"},
                        {"id": "mini_prop", "image": "assets/ganso_chibi/mini.png", "style": "chibi"},
                    ],
                    "sfx": [{"name": "pop", "at_sec": 0.1}],
                },
                {
                    "shot_id": "S02",
                    "character": "hana",
                    "text": "测试非法绝对路径被拦下",
                    "visual_mode": "static",
                    "image": str(outside_secret),
                },
            ],
        }
        script_path.write_text(yaml.safe_dump(script_data, allow_unicode=True, sort_keys=False), encoding="utf-8")

        app = create_app(pack_dir=pack_dir, script_path=script_path, base_dir=repo_root)
        client = TestClient(app)

        # 1. _inspect_stage_assets finds all 5 junction assets, rejects external drive/abs path
        inspect_resp = client.get("/api/assets/junction_test", params={"script_name": script_path.name})
        assert inspect_resp.status_code == 200
        idata = inspect_resp.json()
        by_path = {a["path"]: a for a in idata["assets"]}
        for rel in (
            "assets/bgm/shared_loop.wav",
            "assets/bg/shared_room.png",
            "assets/props/cup.png",
            "assets/ganso_chibi/mini.png",
            "assets/sfx/pop.wav",
        ):
            assert by_path[rel]["exists"] is True, f"Expected {rel} to exist through junction"
        assert by_path["assets/props/cup.png"]["prop_id"] == "cup_prop"
        assert by_path["assets/ganso_chibi/mini.png"]["prop_id"] == "mini_prop"
        # External absolute path must be marked missing (never read)
        s02_img = next(a for a in idata["assets"] if a["shot_id"] == "S02" and a["category"] == "image")
        assert s02_img["exists"] is False

        # 2. /library traverses junctions and returns canonical assets/... paths
        lib_resp = client.get("/api/assets/junction_test/library")
        assert lib_resp.status_code == 200
        lib_paths = {f["path"] for f in lib_resp.json()["files"]}
        assert {
            "assets/bgm/shared_loop.wav",
            "assets/bg/shared_room.png",
            "assets/props/cup.png",
            "assets/ganso_chibi/mini.png",
            "assets/sfx/pop.wav",
        }.issubset(lib_paths)

        # 3. /file serves files inside junction and rejects traversal/drive paths
        f_ok = client.get("/api/assets/junction_test/file/assets/bgm/shared_loop.wav")
        assert f_ok.status_code == 200
        assert f_ok.content == b"RIFF0000WAVEfmt bgm"

        for bad_path in (
            "assets/bgm/../../outside_secret.png",
            "assets/props/../outside_secret.png",
            "C:/Windows/win.ini",
            "outside_secret.png",
            "/assets/bgm/shared_loop.wav",
        ):
            r_bad = client.get(f"/api/assets/junction_test/file/{bad_path}")
            assert r_bad.status_code in (400, 404), f"Expected block for {bad_path}, got {r_bad.status_code}"

        # 4. /upload writes into junction directory and binds prop_id to YAML props[].image
        up_resp = client.post(
            "/api/assets/junction_test/upload",
            json={
                "filename": "new_cup.png",
                "content_base64": base64.b64encode(TINY_PNG_BYTES).decode("ascii"),
                "category": "prop",
                "shot_id": "S01",
                "prop_id": "cup_prop",
                "target_path": "assets/props/new_cup.png",
                "script_name": script_path.name,
                "bind_to_script": True,
            },
        )
        assert up_resp.status_code == 200, up_resp.text
        assert up_resp.json()["uploaded"] is True
        assert up_resp.json()["script_updated"] is True
        assert (ext_root / "props" / "new_cup.png").is_file()

        # Upload traversal and drive path must still be rejected
        for bad_target in (
            "assets/props/../../outside_secret.png",
            "C:/temp/evil.png",
            "assets/props/sub\x00evil.png",
            "/assets/props/abs.png",
        ):
            r_up_bad = client.post(
                "/api/assets/junction_test/upload",
                json={
                    "filename": "x.png",
                    "content_base64": base64.b64encode(TINY_PNG_BYTES).decode("ascii"),
                    "category": "prop",
                    "target_path": bad_target,
                },
            )
            assert r_up_bad.status_code == 400, f"Expected 400 for target_path={bad_target!r}, got {r_up_bad.status_code}"

        # 5. /bind updates props[].image by (shot_id, prop_id) precisely through junction
        bind_ok = client.post(
            "/api/assets/junction_test/bind",
            json={
                "asset_path": "assets/props/cup.png",
                "category": "chibi",
                "shot_id": "S01",
                "prop_id": "mini_prop",
                "script_name": script_path.name,
            },
        )
        assert bind_ok.status_code == 200, bind_ok.text
        props_after = bind_ok.json()["script"]["shots"][0]["props"]
        assert props_after[0]["id"] == "cup_prop" and props_after[0]["image"] == "assets/props/new_cup.png"
        assert props_after[1]["id"] == "mini_prop" and props_after[1]["image"] == "assets/props/cup.png"

        # Bind missing prop_id / unknown prop_id returns 400 / 404
        assert (
            client.post(
                "/api/assets/junction_test/bind",
                json={
                    "asset_path": "assets/props/cup.png",
                    "category": "prop",
                    "shot_id": "S01",
                    "script_name": script_path.name,
                },
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/assets/junction_test/bind",
                json={
                    "asset_path": "assets/props/cup.png",
                    "category": "prop",
                    "shot_id": "S01",
                    "prop_id": "no_such_prop",
                    "script_name": script_path.name,
                },
            ).status_code
            == 404
        )
        # HTML contract uses visual picker button (no filename dropdown select)
        html = client.get("/").text
        assert "data-bind-prop=" in html
        assert "data-upload-prop=" in html
        assert "asset-bind-select" not in html
    finally:
        for lp in created_links:
            _remove_dir_link(lp)


def test_asset_library_zones_and_sfx_bind(tmp_path: Path) -> None:
    import yaml

    repo_root = tmp_path / "repo"
    pack_dir = repo_root / "packs" / "demo_sample"
    shutil.copytree(REPO_ROOT / "packs" / "demo_sample", pack_dir)
    (repo_root / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "configs" / "settings.yaml", repo_root / "configs" / "settings.yaml")

    pub = repo_root / "stage-renderer" / "public"
    zone_samples = {
        "assets/bg/room.png": TINY_PNG_BYTES,
        "assets/sample_pack/bg/park.png": TINY_PNG_BYTES,
        "assets/props/cup.png": TINY_PNG_BYTES,
        "assets/ganso_chibi/mini.png": TINY_PNG_BYTES,
        "assets/stickers/st1.png": TINY_PNG_BYTES,
        "assets/chars/sora_open.png": TINY_PNG_BYTES,
        "assets/images/gen1.png": TINY_PNG_BYTES,
        "assets/videos/clip1.mp4": b"\x00\x00\x00\x18ftypmp42",
        "assets/bgm/loop.wav": b"RIFF0000WAVEfmt bgm",
        "assets/sfx/pop.wav": b"RIFF0000WAVEfmt sfx",
        "assets/sfx/boom.wav": b"RIFF0000WAVEfmt boom",
        "assets/misc/note.png": TINY_PNG_BYTES,
    }
    for rel, content in zone_samples.items():
        p = pub / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)

    script_path = pack_dir / "scripts" / "zone_sfx_test.yaml"
    script_data = {
        "project_id": "zone_sfx_test",
        "title": "zone sfx test",
        "default_bg": "assets/bg/room.png",
        "shots": [
            {
                "shot_id": "S01",
                "character": "sora",
                "text": "测试分区与音效绑定",
                "sfx": [{"name": "pop", "at_sec": 0.1}],
            }
        ],
    }
    script_path.write_text(yaml.safe_dump(script_data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    app = create_app(pack_dir=pack_dir, script_path=script_path, base_dir=repo_root)
    client = TestClient(app)

    lib = client.get("/api/assets/zone_sfx_test/library")
    assert lib.status_code == 200
    data = lib.json()
    by_path = {f["path"]: f for f in data["files"]}
    assert by_path["assets/bg/room.png"]["zone"] == "bg"
    assert by_path["assets/sample_pack/bg/park.png"]["zone"] == "bg"
    assert by_path["assets/props/cup.png"]["zone"] == "props"
    assert by_path["assets/ganso_chibi/mini.png"]["zone"] == "chibi"
    assert by_path["assets/stickers/st1.png"]["zone"] == "stickers"
    assert by_path["assets/stickers/st1.png"]["zone_label"] == "贴纸库"
    assert by_path["assets/chars/sora_open.png"]["zone"] == "sprites"
    assert by_path["assets/images/gen1.png"]["zone"] == "images"
    assert by_path["assets/videos/clip1.mp4"]["zone"] == "videos"
    assert by_path["assets/bgm/loop.wav"]["zone"] == "audio"
    assert by_path["assets/sfx/pop.wav"]["zone"] == "audio"
    assert by_path["assets/misc/note.png"]["zone"] == "other"

    zones_map = {z["zone"]: z["count"] for z in data["zones"]}
    assert zones_map == {
        "bg": 2,
        "props": 1,
        "chibi": 1,
        "stickers": 1,
        "sprites": 1,
        "images": 1,
        "videos": 1,
        "audio": 3,
        "other": 1,
    }

    # SFX binding updates shot sfx[].name safely
    r_bind = client.post(
        "/api/assets/zone_sfx_test/bind",
        json={
            "asset_path": "assets/sfx/boom.wav",
            "category": "sfx",
            "shot_id": "S01",
            "sfx_name": "pop",
            "script_name": script_path.name,
        },
    )
    assert r_bind.status_code == 200, r_bind.text
    assert r_bind.json()["script"]["shots"][0]["sfx"][0]["name"] == "boom"
