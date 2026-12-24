from __future__ import annotations

import base64
import json
import shutil
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from dubbing_pipeline.parser.models import ComfyUISettings
from dubbing_pipeline.providers.comfyui_client import (
    DEFAULT_ANIMA_CLIP,
    DEFAULT_ANIMA_TURBO_LORA,
    DEFAULT_ANIMA_UNET,
    DEFAULT_ANIMA_VAE,
    DEFAULT_ANIME_UPSCALE_MODEL,
    DEFAULT_MINIMAX_H3_LORA_4STEP,
    DEFAULT_MINIMAX_H3_LORA_8STEP,
    ComfyUIError,
    ComfyUIVisualProvider,
    align_minimax_h3_frames,
    build_anima_i2i_workflow,
    build_anima_t2i_workflow,
    build_minimax_h3_i2v_workflow,
    build_minimax_h3_t2v_workflow,
    build_sdxl_i2i_workflow,
    build_sdxl_t2i_workflow,
    encode_ws_client_frame,
    find_output_media,
    parse_comfyui_ws_message,
    read_ws_frame,
    watch_prompt_ws,
)
from dubbing_pipeline.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/j0sAAAAASUVORK5CYII="
)


def _prepare_temp_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo_root = tmp_path / "repo"
    pack_dir = repo_root / "packs" / "demo_sample"
    shutil.copytree(REPO_ROOT / "packs" / "demo_sample", pack_dir)
    (repo_root / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "configs" / "settings.yaml", repo_root / "configs" / "settings.yaml")
    return repo_root, pack_dir


def test_default_comfyui_port_is_8188(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COMFYUI_BASE_URL", raising=False)
    assert ComfyUISettings().base_url == "http://127.0.0.1:8188"
    assert ComfyUIVisualProvider().base_url == "http://127.0.0.1:8188"


def test_minimax_h3_frame_alignment_and_workflow_builders() -> None:
    assert align_minimax_h3_frames(3.0, fps=24) == 73
    assert align_minimax_h3_frames(5.0, fps=24) == 124
    for sec in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.5):
        f = align_minimax_h3_frames(sec, fps=24)
        assert f >= 5 and f % 17 == 5

    # SDXL T2I (no upscale vs upscale)
    t2i_plain = build_sdxl_t2i_workflow(
        prompt="anime studio lounge",
        checkpoint="Illustrious-XL-v2.0.safetensors",
        width=830,
        height=1214,
        steps=24,
        cfg=6.0,
        seed=42,
        enable_upscale=False,
    )
    assert t2i_plain["1"]["class_type"] == "CheckpointLoaderSimple"
    assert t2i_plain["4"]["inputs"]["width"] == 832
    assert t2i_plain["4"]["inputs"]["height"] == 1216
    assert t2i_plain["5"]["inputs"]["seed"] == 42
    assert t2i_plain["9"]["inputs"]["images"] == ["6", 0]
    assert "7" not in t2i_plain

    t2i_up = build_sdxl_t2i_workflow(
        prompt="anime studio lounge",
        checkpoint="Illustrious-XL-v2.0.safetensors",
        seed=7,
        enable_upscale=True,
    )
    assert t2i_up["7"]["class_type"] == "UpscaleModelLoader"
    assert t2i_up["7"]["inputs"]["model_name"] == DEFAULT_ANIME_UPSCALE_MODEL
    assert t2i_up["8"]["class_type"] == "ImageUpscaleWithModel"
    assert t2i_up["9"]["inputs"]["images"] == ["8", 0]

    # SDXL I2I
    i2i_up = build_sdxl_i2i_workflow(
        prompt="dramatic sunset lighting",
        checkpoint="Illustrious-XL-v2.0.safetensors",
        image_name="ref.png",
        denoise=0.55,
        seed=99,
        enable_upscale=True,
    )
    assert i2i_up["4"]["class_type"] == "LoadImage" and i2i_up["4"]["inputs"]["image"] == "ref.png"
    assert i2i_up["5"]["class_type"] == "VAEEncode"
    assert i2i_up["6"]["inputs"]["denoise"] == 0.55
    assert i2i_up["10"]["inputs"]["images"] == ["9", 0]

    # MiniMax H3 I2V: 4-step Turbo + first & last frames + 2x upscale
    h3_4 = build_minimax_h3_i2v_workflow(
        prompt="gentle camera push in, hair swaying",
        first_frame_name="first.png",
        last_frame_name="last.png",
        width=544,
        height=960,
        duration_sec=5.0,
        turbo_mode=True,
        turbo_steps=4,
        enable_upscale=True,
        seed=1234,
    )
    assert h3_4["114"]["class_type"] == "LoadImage" and h3_4["114"]["inputs"]["image"] == "first.png"
    assert h3_4["115"]["class_type"] == "LoadImage" and h3_4["115"]["inputs"]["image"] == "last.png"
    assert h3_4["104"]["class_type"] == "MiniMaxH3ImageToVideo"
    assert h3_4["104"]["inputs"]["length"] == 124
    assert h3_4["104"]["inputs"]["first_frame"] == ["114", 0]
    assert h3_4["104"]["inputs"]["last_frame"] == ["115", 0]
    assert h3_4["121"]["inputs"]["lora_name"] == DEFAULT_MINIMAX_H3_LORA_4STEP
    assert h3_4["9"]["inputs"]["scheduler"] == "simple"
    assert h3_4["9"]["inputs"]["steps"] == 4
    assert h3_4["17"]["inputs"]["sampler_name"] == "res_multistep"
    assert h3_4["128"]["inputs"]["attention"] == "comfy kitchen attention"
    assert h3_4["130"]["class_type"] == "UpscaleModelLoader"
    assert h3_4["91"]["class_type"] == "CreateVideo" and h3_4["91"]["inputs"]["fps"] == 24.0
    assert h3_4["91"]["inputs"]["images"] == ["131", 0]
    assert h3_4["92"]["class_type"] == "SaveVideo"

    # 8-step Turbo switch
    h3_8 = build_minimax_h3_i2v_workflow(
        prompt="slow pan",
        first_frame_name="first.png",
        duration_sec=3.0,
        turbo_mode=True,
        turbo_steps=8,
        enable_upscale=False,
    )
    assert h3_8["104"]["inputs"]["length"] == 73
    assert h3_8["121"]["inputs"]["lora_name"] == DEFAULT_MINIMAX_H3_LORA_8STEP
    assert h3_8["9"]["inputs"]["steps"] == 8
    assert h3_8["91"]["inputs"]["images"] == ["10", 0]
    assert "130" not in h3_8 and "115" not in h3_8

    # Base mode (turbo off) falls back to 20 steps without LoRA
    h3_base = build_minimax_h3_i2v_workflow(
        prompt="static hold",
        turbo_mode=False,
        turbo_steps=4,
        base_steps=20,
    )
    assert "121" not in h3_base
    assert h3_base["9"]["inputs"]["steps"] == 20
    assert h3_base["128"]["inputs"]["model"] == ["6", 0]


def test_comfyui_client_http_methods_with_mock_transport(tmp_path: Path) -> None:
    src_img = tmp_path / "ref.png"
    src_img.write_bytes(TINY_PNG_BYTES)
    captured: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request.method, request.url.path))
        if request.url.path == "/system_stats":
            return httpx.Response(
                200,
                json={
                    "system": {"comfyui_version": "0.9.0"},
                    "devices": [{"name": "NVIDIA Mock GPU", "type": "cuda", "vram_total": 16 * 1024**3, "vram_free": 12 * 1024**3}],
                },
            )
        if request.url.path == "/object_info/CheckpointLoaderSimple":
            return httpx.Response(
                200,
                json={"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["Illustrious-XL-v2.0.safetensors"]]}}}},
            )
        if request.url.path == "/upload/image":
            return httpx.Response(200, json={"name": "ref.png", "subfolder": "", "type": "input"})
        if request.url.path == "/prompt":
            body = json.loads(request.content.decode("utf-8"))
            assert "prompt" in body and "client_id" in body
            return httpx.Response(200, json={"prompt_id": "pid-123"})
        if request.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [["1", "pid-123"]], "queue_pending": []})
        if request.url.path == "/history/pid-123":
            return httpx.Response(
                200,
                json={"pid-123": {"outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "image", "type": "output"}]}}}},
            )
        if request.url.path == "/view":
            return httpx.Response(200, content=TINY_PNG_BYTES)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = ComfyUIVisualProvider(base_url="http://127.0.0.1:8188")
    client._client = lambda timeout_sec: httpx.Client(transport=transport, timeout=timeout_sec)  # type: ignore[method-assign]

    stats = client.get_system_stats()
    assert stats["online"] is True
    assert stats["gpu"]["name"] == "NVIDIA Mock GPU"
    assert stats["gpu"]["vram_total_mb"] == 16384
    assert client.list_checkpoints() == ["Illustrious-XL-v2.0.safetensors"]
    assert client.upload_image(src_img) == "ref.png"
    assert client.queue_prompt({"1": {"class_type": "SaveImage", "inputs": {}}}) == "pid-123"
    assert len(client.get_queue()["queue_running"]) == 1
    hist = client.poll_history("pid-123")
    assert hist is not None
    media = find_output_media(hist)
    assert media[0]["filename"] == "out.png"
    out_file = client.download_output("out.png", subfolder="image", dest_path=tmp_path / "dl.png")
    assert out_file.read_bytes() == TINY_PNG_BYTES


class _FakeComfyClient:
    def __init__(self, online: bool = True, base_url: str = "http://127.0.0.1:8188") -> None:
        self.online = online
        self.base_url = base_url
        self.submitted_workflows: list[dict[str, Any]] = []
        self.uploaded_files: list[str] = []
        self._counter = 0

    def get_system_stats(self, timeout_sec: float = 2.0) -> dict[str, Any]:
        if not self.online:
            return {"online": False, "base_url": self.base_url, "gpu": None, "system": None}
        return {
            "online": True,
            "base_url": self.base_url,
            "gpu": {"name": "Mock RTX", "type": "cuda", "vram_total_mb": 24576, "vram_free_mb": 20000},
            "system": {"comfyui_version": "test"},
        }

    def list_checkpoints(self, timeout_sec: float = 3.0) -> list[str]:
        return ["Illustrious-XL-v2.0.safetensors"] if self.online else []

    def upload_image(self, local_path: str | Path, **kwargs: Any) -> str:
        p = Path(local_path)
        self.uploaded_files.append(p.name)
        return p.name

    def queue_prompt(self, prompt_dict: dict[str, Any], **kwargs: Any) -> str:
        self._counter += 1
        self.submitted_workflows.append(prompt_dict)
        return f"mock_pid_{self._counter}"

    def poll_history(self, prompt_id: str, timeout_sec: float = 10.0) -> dict[str, Any] | None:
        idx = int(prompt_id.rsplit("_", 1)[1]) - 1
        wf = self.submitted_workflows[idx]
        if any(n.get("class_type") == "SaveVideo" for n in wf.values()):
            return {"outputs": {"92": {"videos": [{"filename": f"{prompt_id}.mp4", "subfolder": "video", "type": "output"}]}}}
        return {"outputs": {"9": {"images": [{"filename": f"{prompt_id}.png", "subfolder": "image", "type": "output"}]}}}

    def download_output(self, filename: str, *, dest_path: str | Path, **kwargs: Any) -> Path:
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = b"\x00\x00\x00\x18ftypmp42" if filename.endswith(".mp4") else TINY_PNG_BYTES
        dest.write_bytes(payload)
        return dest


def test_web_comfyui_offline_doctor_and_503_zero_placeholders(tmp_path: Path) -> None:
    repo_root, pack_dir = _prepare_temp_repo(tmp_path)
    fake = _FakeComfyClient(online=False)
    app = create_app(pack_dir=pack_dir, base_dir=repo_root, comfyui_client_factory=lambda _u: fake)
    client = TestClient(app)

    r_doc = client.get("/api/doctor")
    assert r_doc.status_code == 200
    checks = r_doc.json()["checks"]
    assert [c["key"] for c in checks] == ["tts_engine", "live2d_assets", "ffmpeg", "remotion", "comfyui"]
    comfy_c = next(c for c in checks if c["key"] == "comfyui")
    assert comfy_c["status"] == "warn"
    assert "不影响 2D 舞台与配音" in comfy_c["reason"]

    r_st = client.get("/api/comfyui/status")
    assert r_st.status_code == 200
    assert r_st.json()["online"] is False
    assert r_st.json()["modes"] == ["t2i", "i2i", "t2v", "i2v"]
    assert r_st.json()["image_engines"] == ["sdxl", "noobai_vpred", "anima"]

    r_gen = client.post(
        "/api/comfyui/generate",
        json={"mode": "t2i", "project_id": "demo_sample", "prompt": "bright classroom"},
    )
    assert r_gen.status_code == 503
    body = r_gen.json()
    assert body["code"] == "comfyui_offline"
    assert "reason" in body and "hint" in body
    assert not list((repo_root / "stage-renderer" / "public").rglob("*.png"))
    assert not list((repo_root / "stage-renderer" / "public").rglob("*.mp4"))


def _wait_job(client: TestClient, job_id: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for _ in range(50):
        jr = client.get(f"/api/comfyui/jobs/{job_id}")
        assert jr.status_code == 200
        data = jr.json()
        if data["status"] in ("succeeded", "failed"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish in time; last={data}")


def test_web_comfyui_online_t2i_i2i_i2v_and_bind(tmp_path: Path) -> None:
    repo_root, pack_dir = _prepare_temp_repo(tmp_path)
    ref_img = repo_root / "stage-renderer" / "public" / "assets" / "bg" / "ref.png"
    ref_img.parent.mkdir(parents=True, exist_ok=True)
    ref_img.write_bytes(TINY_PNG_BYTES)

    fake = _FakeComfyClient(online=True)
    app = create_app(pack_dir=pack_dir, base_dir=repo_root, comfyui_client_factory=lambda _u: fake)
    with TestClient(app) as client:
        comfy_c = next(c for c in client.get("/api/doctor").json()["checks"] if c["key"] == "comfyui")
        assert comfy_c["status"] == "ok"
        assert "1 底模" in comfy_c["summary"]

        # 1. T2I
        r1 = client.post(
            "/api/comfyui/generate",
            json={"mode": "t2i", "project_id": "demo_sample", "shot_id": "S01", "prompt": "minimal anime stage", "enable_upscale": True},
        )
        assert r1.status_code == 200
        j1 = _wait_job(client, r1.json()["job_id"])
        assert j1["status"] == "succeeded", j1
        assert j1["result_asset_path"].startswith("assets/images/t2i_S01_")
        assert (repo_root / "stage-renderer" / "public" / j1["result_asset_path"]).is_file()

        # 2. I2I
        r2 = client.post(
            "/api/comfyui/generate",
            json={
                "mode": "i2i",
                "project_id": "demo_sample",
                "prompt": "warm golden hour",
                "first_frame_asset": "assets/bg/ref.png",
                "denoise": 0.6,
            },
        )
        assert r2.status_code == 200
        j2 = _wait_job(client, r2.json()["job_id"])
        assert j2["status"] == "succeeded", j2
        assert j2["result_asset_path"] != j1["result_asset_path"]
        assert "ref.png" in fake.uploaded_files

        # 3. MiniMax H3 I2V
        r3 = client.post(
            "/api/comfyui/generate",
            json={
                "mode": "i2v",
                "project_id": "demo_sample",
                "shot_id": "S01",
                "prompt": "subtle camera push in",
                "first_frame_asset": "assets/bg/ref.png",
                "duration_sec": 3.0,
                "turbo_steps": 8,
                "enable_upscale": True,
            },
        )
        assert r3.status_code == 200
        j3 = _wait_job(client, r3.json()["job_id"])
        assert j3["status"] == "succeeded", j3
        assert j3["media_type"] == "video"
        assert j3["result_asset_path"].startswith("assets/videos/i2v_S01_")
        h3_wf = fake.submitted_workflows[2]
        assert h3_wf["104"]["inputs"]["length"] == 73
        assert h3_wf["121"]["inputs"]["lora_name"] == DEFAULT_MINIMAX_H3_LORA_8STEP

        # 4. Bind generated image to S01
        r_bind = client.post(
            "/api/assets/demo_sample/bind",
            json={
                "asset_path": j1["result_asset_path"],
                "category": "image",
                "shot_id": "S01",
                "script_name": "demo_manzai.yaml",
            },
        )
        assert r_bind.status_code == 200
        assert r_bind.json()["script"]["shots"][0]["image"] == j1["result_asset_path"]

        # 5. Jobs list & unknown job 404
        assert client.get("/api/comfyui/jobs").json()["total"] == 3
        assert client.get("/api/comfyui/jobs/does_not_exist").status_code == 404

    # 6. Error path when ComfyUI rejects prompt
    with pytest.raises(ComfyUIError):
        bad_transport = httpx.MockTransport(lambda req: httpx.Response(500, text="bad workflow"))
        bad_client = ComfyUIVisualProvider(base_url="http://127.0.0.1:8188")
        bad_client._client = lambda t: httpx.Client(transport=bad_transport, timeout=t)  # type: ignore[method-assign]
        bad_client.queue_prompt({})


def test_ws_frame_codec_and_message_parser() -> None:
    import asyncio
    import struct

    # Roundtrip short & >125B client masked frames via StreamReader
    async def _roundtrip(payload: bytes) -> bytes:
        frame = encode_ws_client_frame(0x1, payload)
        reader = asyncio.StreamReader()
        reader.feed_data(frame)
        reader.feed_eof()
        fin, opcode, got = await read_ws_frame(reader)
        assert fin is True and opcode == 0x1
        return got

    short_msg = b'{"type":"progress","data":{"value":3,"max":10}}'
    long_msg = b"x" * 300
    assert asyncio.run(_roundtrip(short_msg)) == short_msg
    assert asyncio.run(_roundtrip(long_msg)) == long_msg

    # Unmasked server frame (>125B)
    srv_payload = b"y" * 200
    srv_frame = struct.pack("!BBH", 0x81, 126, len(srv_payload)) + srv_payload

    async def _read_unmasked() -> bytes:
        reader = asyncio.StreamReader()
        reader.feed_data(srv_frame)
        reader.feed_eof()
        fin, opcode, got = await read_ws_frame(reader)
        assert fin is True and opcode == 0x1
        return got

    assert asyncio.run(_read_unmasked()) == srv_payload

    node_types = {"5": "KSampler", "1": "CheckpointLoaderSimple"}
    ev_exec = parse_comfyui_ws_message(
        json.dumps({"type": "executing", "data": {"node": "5", "prompt_id": "p1"}}),
        "p1",
        node_types=node_types,
    )
    assert ev_exec == {"event": "executing", "done": False, "node": "5", "node_type": "KSampler"}

    ev_other = parse_comfyui_ws_message(
        json.dumps({"type": "executing", "data": {"node": "5", "prompt_id": "other"}}),
        "p1",
        node_types=node_types,
    )
    assert ev_other is None

    ev_prog = parse_comfyui_ws_message(
        json.dumps({"type": "progress", "data": {"value": 12, "max": 28, "node": "5", "prompt_id": "p1"}}),
        "p1",
        node_types=node_types,
    )
    assert ev_prog == {
        "event": "progress",
        "value": 12,
        "max": 28,
        "progress_pct": 43,
        "node": "5",
        "node_type": "KSampler",
    }

    ev_state = parse_comfyui_ws_message(
        json.dumps(
            {
                "type": "progress_state",
                "data": {"prompt_id": "p1", "nodes": {"5": {"state": "running", "value": 7, "max": 28}}},
            }
        ),
        "p1",
        node_types=node_types,
    )
    assert ev_state is not None and ev_state["progress_pct"] == 25 and ev_state["node_type"] == "KSampler"

    ev_err = parse_comfyui_ws_message(
        json.dumps(
            {
                "type": "execution_error",
                "data": {"prompt_id": "p1", "node_id": "5", "node_type": "KSampler", "exception_message": "OOM"},
            }
        ),
        "p1",
        node_types=node_types,
    )
    assert ev_err == {"event": "execution_error", "node": "5", "node_type": "KSampler", "message": "OOM"}

    ev_done = parse_comfyui_ws_message(
        json.dumps({"type": "executing", "data": {"node": None, "prompt_id": "p1"}}),
        "p1",
        node_types=node_types,
    )
    assert ev_done == {"event": "executing", "done": True, "node": None, "node_type": None}


def test_ws_progress_end_to_end_and_ui_contracts(tmp_path: Path) -> None:
    import asyncio
    import base64
    import hashlib
    import struct

    def _ws_server_text(text: str) -> bytes:
        raw = text.encode("utf-8")
        if len(raw) < 126:
            return struct.pack("!BB", 0x81, len(raw)) + raw
        return struct.pack("!BBH", 0x81, 126, len(raw)) + raw

    async def _run_ws_and_client() -> tuple[bool, list[dict[str, Any]], bool]:
        got_pong = False

        async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal got_pong
            try:
                hdr = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
                key = ""
                for line in hdr.split("\r\n"):
                    if line.lower().startswith("sec-websocket-key:"):
                        key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(
                    hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                ).decode("ascii")
                writer.write(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                await writer.drain()

                # Send ping first and verify pong reply
                writer.write(struct.pack("!BB", 0x89, 2) + b"hi")
                await writer.drain()
                _, op, p_data = await asyncio.wait_for(read_ws_frame(reader), timeout=3.0)
                if op == 0xA and p_data == b"hi":
                    got_pong = True

                msgs = [
                    {"type": "executing", "data": {"node": "5", "prompt_id": "p_ws"}},
                    {"type": "progress", "data": {"value": 14, "max": 28, "node": "5", "prompt_id": "p_ws"}},
                    {"type": "executing", "data": {"node": None, "prompt_id": "p_ws"}},
                ]
                for m in msgs:
                    writer.write(_ws_server_text(json.dumps(m)))
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        srv = await asyncio.start_server(_handle, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        events: list[dict[str, Any]] = []
        stop = asyncio.Event()
        async with srv:
            ok = await watch_prompt_ws(
                f"http://127.0.0.1:{port}",
                "cid-test",
                "p_ws",
                {"5": "KSampler"},
                events.append,
                stop,
                timeout_sec=3.0,
            )
        return ok, events, got_pong

    ok, events, got_pong = asyncio.run(_run_ws_and_client())
    assert ok is True
    assert got_pong is True
    assert events[0]["node_type"] == "KSampler"
    assert events[1]["progress_pct"] == 50 and events[1]["value"] == 14 and events[1]["max"] == 28
    assert events[2]["done"] is True

    # Verify new job progress fields and HTML contracts
    repo_root, pack_dir = _prepare_temp_repo(tmp_path)
    fake = _FakeComfyClient(online=True)
    app = create_app(pack_dir=pack_dir, base_dir=repo_root, comfyui_client_factory=lambda _u: fake)
    with TestClient(app) as client:
        r = client.post(
            "/api/comfyui/generate",
            json={"mode": "t2i", "project_id": "demo_sample", "prompt": "minimal room"},
        )
        assert r.status_code == 200
        job = _wait_job(client, r.json()["job_id"])
        assert job["status"] == "succeeded"
        assert job["progress_pct"] == 100
        assert job["stage_label"] == "已完成"
        assert "progress_value" in job and "progress_max" in job and "current_node" in job
        assert isinstance(job["elapsed_sec"], (int, float)) and job["elapsed_sec"] >= 0.0

        html = client.get("/").text
        assert 'id="assetPickerModal"' in html
        assert "comfy-progress-bar" in html
        assert 'id="comfyPickFirstBtn"' in html
        assert 'id="comfyPickLastBtn"' in html
        assert "comfyFirstFrameSelect" not in html
        assert "comfyLastFrameSelect" not in html


def test_ws_max_frame_size_and_slow_frame_not_truncated() -> None:
    import asyncio
    import hashlib
    import struct

    # 1. Oversized 64-bit frame header rejected before allocating payload
    async def _test_oversized() -> None:
        reader = asyncio.StreamReader()
        # FIN=1, text opcode=1, unmasked, length=127 (64-bit extended), size=17 MiB > 16 MiB
        oversized = 17 * 1024 * 1024
        reader.feed_data(struct.pack("!BBQ", 0x81, 127, oversized))
        reader.feed_eof()
        with pytest.raises(ValueError, match="WebSocket frame exceeds max size"):
            await read_ws_frame(reader, max_frame_bytes=16 * 1024 * 1024)

    asyncio.run(_test_oversized())

    # 2. Slow split frame (> 0.7s pause mid-frame) is NOT broken by old 0.5s timeout
    async def _test_slow_frame() -> tuple[bool, list[dict[str, Any]]]:
        payload_text = json.dumps(
            {"type": "progress", "data": {"value": 21, "max": 28, "node": "5", "prompt_id": "p_slow"}}
        ).encode("utf-8")
        frame = struct.pack("!BB", 0x81, len(payload_text)) + payload_text
        mid = len(frame) // 2

        async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                hdr = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
                key = ""
                for line in hdr.split("\r\n"):
                    if line.lower().startswith("sec-websocket-key:"):
                        key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(
                    hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                ).decode("ascii")
                writer.write(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                await writer.drain()
                writer.write(frame[:mid])
                await writer.drain()
                await asyncio.sleep(0.75)
                writer.write(frame[mid:])
                await writer.drain()
                done_msg = json.dumps({"type": "executing", "data": {"node": None, "prompt_id": "p_slow"}}).encode("utf-8")
                writer.write(struct.pack("!BB", 0x81, len(done_msg)) + done_msg)
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        srv = await asyncio.start_server(_handle, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        events: list[dict[str, Any]] = []
        stop = asyncio.Event()
        async with srv:
            ok = await watch_prompt_ws(
                f"http://127.0.0.1:{port}",
                "cid-slow",
                "p_slow",
                {"5": "KSampler"},
                events.append,
                stop,
                timeout_sec=3.0,
            )
        return ok, events

    ok, events = asyncio.run(_test_slow_frame())
    assert ok is True
    assert len(events) == 2
    assert events[0]["event"] == "progress" and events[0]["value"] == 21 and events[0]["max"] == 28
    assert events[1]["event"] == "executing" and events[1]["done"] is True


def test_ws_handshake_precedes_queue_prompt(tmp_path: Path) -> None:
    import asyncio
    import hashlib
    import struct
    import threading

    order: list[str] = []
    ready_to_stop = threading.Event()
    ws_port_box: list[int] = []
    server_started = threading.Event()

    def _run_ws_server() -> None:
        async def _serve() -> None:
            async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                try:
                    hdr = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
                    key = ""
                    for line in hdr.split("\r\n"):
                        if line.lower().startswith("sec-websocket-key:"):
                            key = line.split(":", 1)[1].strip()
                    accept = base64.b64encode(
                        hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                    ).decode("ascii")
                    writer.write(
                        (
                            "HTTP/1.1 101 Switching Protocols\r\n"
                            "Upgrade: websocket\r\n"
                            "Connection: Upgrade\r\n"
                            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                        ).encode("ascii")
                    )
                    await writer.drain()
                    order.append("ws_handshake")
                    await asyncio.sleep(0.5)
                    done_msg = json.dumps({"type": "executing", "data": {"node": None, "prompt_id": "mock_pid_1"}}).encode("utf-8")
                    writer.write(struct.pack("!BB", 0x81, len(done_msg)) + done_msg)
                    await writer.drain()
                finally:
                    writer.close()
                    await writer.wait_closed()

            srv = await asyncio.start_server(_handle, "127.0.0.1", 0)
            ws_port_box.append(srv.sockets[0].getsockname()[1])
            server_started.set()
            async with srv:
                while not ready_to_stop.is_set():
                    await asyncio.sleep(0.05)

        asyncio.run(_serve())

    t = threading.Thread(target=_run_ws_server, daemon=True)
    t.start()
    assert server_started.wait(timeout=3.0)
    try:
        repo_root, pack_dir = _prepare_temp_repo(tmp_path)

        class _OrderFakeClient(_FakeComfyClient):
            def queue_prompt(self, prompt_dict: dict[str, Any], **kwargs: Any) -> str:
                order.append("queue_prompt")
                return super().queue_prompt(prompt_dict, **kwargs)

        fake = _OrderFakeClient(online=True, base_url=f"http://127.0.0.1:{ws_port_box[0]}")
        app = create_app(pack_dir=pack_dir, base_dir=repo_root, comfyui_client_factory=lambda _u: fake)
        with TestClient(app) as client:
            r = client.post(
                "/api/comfyui/generate",
                json={"mode": "t2i", "project_id": "demo_sample", "prompt": "order test"},
            )
            assert r.status_code == 200
            job = _wait_job(client, r.json()["job_id"])
            assert job["status"] == "succeeded"
    finally:
        ready_to_stop.set()
        t.join(timeout=2.0)

    assert order[:2] == ["ws_handshake", "queue_prompt"]


def test_minimax_h3_av_decode_wiring_matches_subgraph() -> None:
    wf = build_minimax_h3_i2v_workflow(prompt="test av wiring", turbo_mode=True, turbo_steps=4)
    # Local subgraph video_minimax_h3_i2v.json connects SG:14[0] directly to SG:10[0] (LINK 225)
    # and SG:23[0] (LINK 226), with no SeparateAVLatent node in between.
    assert wf["14"]["class_type"] == "SamplerCustomAdvanced"
    assert wf["10"]["class_type"] == "VAEDecode"
    assert wf["10"]["inputs"]["samples"] == ["14", 0]
    assert wf["10"]["inputs"]["vae"] == ["11", 0]
    assert wf["23"]["class_type"] == "VAEDecodeAudio"
    assert wf["23"]["inputs"]["samples"] == ["14", 0]
    assert wf["23"]["inputs"]["vae"] == ["24", 0]
    assert wf["91"]["class_type"] == "CreateVideo"
    assert wf["91"]["inputs"]["audio"] == ["23", 0]


def test_sdxl_i2i_inserts_imagescale_when_dimensions_given() -> None:
    wf_no_scale = build_sdxl_i2i_workflow(
        prompt="keep size",
        checkpoint="Illustrious-XL-v2.0.safetensors",
        image_name="ref.png",
    )
    assert all(n["class_type"] != "ImageScale" for n in wf_no_scale.values())
    assert wf_no_scale["5"]["inputs"]["pixels"] == ["4", 0]

    wf_scaled = build_sdxl_i2i_workflow(
        prompt="resize safely",
        checkpoint="Illustrious-XL-v2.0.safetensors",
        image_name="ref_4k.png",
        width=2001,
        height=1503,
    )
    scale_nodes = [(nid, n) for nid, n in wf_scaled.items() if n["class_type"] == "ImageScale"]
    assert len(scale_nodes) == 1
    sid, snode = scale_nodes[0]
    assert snode["inputs"]["image"] == ["4", 0]
    assert snode["inputs"]["upscale_method"] == "lanczos"
    assert snode["inputs"]["crop"] == "center"
    assert snode["inputs"]["width"] % 8 == 0 and snode["inputs"]["width"] == 2008
    assert snode["inputs"]["height"] % 8 == 0 and snode["inputs"]["height"] == 1504
    assert wf_scaled["5"]["inputs"]["pixels"] == [sid, 0]


def test_comfyui_concurrent_generate_returns_409_until_finished(tmp_path: Path) -> None:
    import threading

    repo_root, pack_dir = _prepare_temp_repo(tmp_path)
    release_first = threading.Event()
    entered_poll = threading.Event()

    class _BlockingComfyClient(_FakeComfyClient):
        def poll_history(self, prompt_id: str, timeout_sec: float = 10.0) -> dict[str, Any] | None:
            if prompt_id == "mock_pid_1":
                entered_poll.set()
                release_first.wait(timeout=5.0)
            return super().poll_history(prompt_id, timeout_sec=timeout_sec)

    fake = _BlockingComfyClient(online=True)
    app = create_app(pack_dir=pack_dir, base_dir=repo_root, comfyui_client_factory=lambda _u: fake)
    with TestClient(app) as client:
        r1 = client.post(
            "/api/comfyui/generate",
            json={"mode": "t2i", "project_id": "demo_sample", "prompt": "first job"},
        )
        assert r1.status_code == 200
        assert entered_poll.wait(timeout=3.0)

        r2 = client.post(
            "/api/comfyui/generate",
            json={"mode": "t2i", "project_id": "demo_sample", "prompt": "concurrent job"},
        )
        assert r2.status_code == 409
        assert r2.json()["code"] == "comfyui_busy"

        release_first.set()
        job1 = _wait_job(client, r1.json()["job_id"])
        assert job1["status"] == "succeeded"

        r3 = client.post(
            "/api/comfyui/generate",
            json={"mode": "t2i", "project_id": "demo_sample", "prompt": "after release"},
        )
        assert r3.status_code == 200
        job3 = _wait_job(client, r3.json()["job_id"])
        assert job3["status"] == "succeeded"


def test_comfyui_empty_outputs_on_success_fails_immediately(tmp_path: Path) -> None:
    repo_root, pack_dir = _prepare_temp_repo(tmp_path)

    class _EmptyOutputClient(_FakeComfyClient):
        def poll_history(self, prompt_id: str, timeout_sec: float = 10.0) -> dict[str, Any] | None:
            return {"status": {"status_str": "success", "completed": True}, "outputs": {}}

    fake = _EmptyOutputClient(online=True)
    app = create_app(pack_dir=pack_dir, base_dir=repo_root, comfyui_client_factory=lambda _u: fake)
    t0 = time.monotonic()
    with TestClient(app) as client:
        r = client.post(
            "/api/comfyui/generate",
            json={"mode": "t2i", "project_id": "demo_sample", "prompt": "empty outputs"},
        )
        assert r.status_code == 200
        job = _wait_job(client, r.json()["job_id"])
    elapsed = time.monotonic() - t0
    assert job["status"] == "failed"
    assert elapsed < 3.0
    assert "未找到图片或视频文件" in (job.get("reason") or "")


def test_comfyui_jobs_prunes_oldest_completed_over_100(tmp_path: Path) -> None:
    repo_root, pack_dir = _prepare_temp_repo(tmp_path)
    fake = _FakeComfyClient(online=True)
    app = create_app(pack_dir=pack_dir, base_dir=repo_root, comfyui_client_factory=lambda _u: fake)
    with TestClient(app) as client:
        # Seed 105 historical completed/failed jobs plus 1 running job
        for i in range(105):
            jid = f"cui_old_{i:03d}"
            app.state.comfyui_jobs[jid] = {
                "job_id": jid,
                "status": "succeeded" if i % 2 == 0 else "failed",
                "created_at_ts": float(i),
            }
        app.state.comfyui_jobs["cui_active_keep"] = {
            "job_id": "cui_active_keep",
            "status": "running",
            "created_at_ts": 0.0,
        }
        r = client.post(
            "/api/comfyui/generate",
            json={"mode": "t2i", "project_id": "demo_sample", "prompt": "prune trigger"},
        )
        assert r.status_code == 200
        job = _wait_job(client, r.json()["job_id"])
        assert job["status"] == "succeeded"
        assert len(app.state.comfyui_jobs) <= 100
        assert "cui_active_keep" in app.state.comfyui_jobs
        assert "cui_old_000" not in app.state.comfyui_jobs


def test_new_workflow_builders_vpred_anima_and_h3_t2v() -> None:
    # 1. NoobAI V-Pred T2I & I2I insert ModelSamplingDiscrete(v_prediction, zsnr=True)
    vp_t2i = build_sdxl_t2i_workflow(
        prompt="anime rooftop",
        checkpoint="NoobAI-XL-Vpred-v1.0.safetensors",
        sampler_name="euler",
        scheduler="sgm_uniform",
        cfg=4.5,
        v_prediction=True,
        seed=11,
    )
    assert vp_t2i["12"]["class_type"] == "ModelSamplingDiscrete"
    assert vp_t2i["12"]["inputs"] == {"model": ["1", 0], "sampling": "v_prediction", "zsnr": True}
    assert vp_t2i["5"]["inputs"]["model"] == ["12", 0]
    assert vp_t2i["5"]["inputs"]["sampler_name"] == "euler"
    assert vp_t2i["5"]["inputs"]["scheduler"] == "sgm_uniform"

    vp_i2i = build_sdxl_i2i_workflow(
        prompt="refine lighting",
        checkpoint="NoobAI-XL-Vpred-v1.0.safetensors",
        image_name="ref.png",
        sampler_name="euler",
        scheduler="sgm_uniform",
        cfg=4.5,
        v_prediction=True,
        seed=12,
    )
    assert vp_i2i["12"]["class_type"] == "ModelSamplingDiscrete"
    assert vp_i2i["6"]["inputs"]["model"] == ["12", 0]

    # 2. Anima v1.0 T2I (plain vs Turbo + Upscale)
    anima_plain = build_anima_t2i_workflow(prompt="mono portrait", seed=21, enable_turbo=False, enable_upscale=False)
    assert anima_plain["1"]["class_type"] == "UNETLoader" and anima_plain["1"]["inputs"]["unet_name"] == DEFAULT_ANIMA_UNET
    assert anima_plain["3"]["class_type"] == "CLIPLoader" and anima_plain["3"]["inputs"]["clip_name"] == DEFAULT_ANIMA_CLIP
    assert anima_plain["4"]["class_type"] == "VAELoader" and anima_plain["4"]["inputs"]["vae_name"] == DEFAULT_ANIMA_VAE
    assert "2" not in anima_plain and "10" not in anima_plain
    assert anima_plain["8"]["inputs"]["model"] == ["1", 0]
    assert anima_plain["12"]["inputs"]["images"] == ["9", 0]

    anima_turbo = build_anima_t2i_workflow(prompt="fast sketch", seed=22, steps=8, cfg=1.0, enable_turbo=True, enable_upscale=True)
    assert anima_turbo["2"]["class_type"] == "LoraLoaderModelOnly"
    assert anima_turbo["2"]["inputs"]["lora_name"] == DEFAULT_ANIMA_TURBO_LORA
    assert anima_turbo["8"]["inputs"]["model"] == ["2", 0]
    assert anima_turbo["10"]["class_type"] == "UpscaleModelLoader"
    assert anima_turbo["12"]["inputs"]["images"] == ["11", 0]

    # 3. Anima v1.0 I2I (with resize + Turbo)
    anima_i2i = build_anima_i2i_workflow(
        prompt="cel shade polish",
        image_name="src.png",
        width=830,
        height=1214,
        denoise=0.55,
        enable_turbo=True,
        seed=23,
    )
    assert anima_i2i["2"]["class_type"] == "LoraLoaderModelOnly"
    assert anima_i2i["13"]["class_type"] == "ImageScale"
    assert anima_i2i["13"]["inputs"]["width"] == 832 and anima_i2i["13"]["inputs"]["height"] == 1216
    assert anima_i2i["8"]["inputs"]["pixels"] == ["13", 0]
    assert anima_i2i["9"]["inputs"]["model"] == ["2", 0]
    assert anima_i2i["9"]["inputs"]["denoise"] == 0.55

    # 4. MiniMax H3 T2V (no LoadImage nodes)
    h3_t2v = build_minimax_h3_t2v_workflow(prompt="cinematic pan", width=960, height=544, duration_sec=3.0, turbo_steps=4, seed=31)
    assert all(n["class_type"] != "LoadImage" for n in h3_t2v.values())
    assert "first_frame" not in h3_t2v["104"]["inputs"]
    assert "last_frame" not in h3_t2v["104"]["inputs"]
    assert h3_t2v["104"]["inputs"]["length"] == 73
    assert h3_t2v["92"]["inputs"]["filename_prefix"] == "video/KiraStudio_MiniMax_H3_T2V"


def test_web_comfyui_new_workflows_and_ui_controls(tmp_path: Path) -> None:
    repo_root, pack_dir = _prepare_temp_repo(tmp_path)
    ref_img = repo_root / "stage-renderer" / "public" / "assets" / "bg" / "ref.png"
    ref_img.parent.mkdir(parents=True, exist_ok=True)
    ref_img.write_bytes(TINY_PNG_BYTES)

    class _MultiCkptFakeClient(_FakeComfyClient):
        def list_checkpoints(self, timeout_sec: float = 3.0) -> list[str]:
            return ["Illustrious-XL-v0.1.safetensors", "NoobAI-XL-Vpred-v1.0.safetensors"]

    fake = _MultiCkptFakeClient(online=True)
    app = create_app(pack_dir=pack_dir, base_dir=repo_root, comfyui_client_factory=lambda _u: fake)
    with TestClient(app) as client:
        # 1. NoobAI V-Pred T2I auto-selects V-Pred checkpoint & inserts ModelSamplingDiscrete
        r1 = client.post(
            "/api/comfyui/generate",
            json={
                "mode": "t2i",
                "image_engine": "noobai_vpred",
                "project_id": "demo_sample",
                "prompt": "vpred anime night",
                "cfg": 4.5,
            },
        )
        assert r1.status_code == 200
        j1 = _wait_job(client, r1.json()["job_id"])
        assert j1["status"] == "succeeded", j1
        assert j1["image_engine"] == "noobai_vpred"
        wf1 = fake.submitted_workflows[0]
        assert wf1["1"]["inputs"]["ckpt_name"] == "NoobAI-XL-Vpred-v1.0.safetensors"
        assert wf1["12"]["class_type"] == "ModelSamplingDiscrete"
        assert wf1["5"]["inputs"]["sampler_name"] == "euler"
        assert wf1["5"]["inputs"]["scheduler"] == "sgm_uniform"

        # 2. Anima T2I with Turbo LoRA enabled (does not require checkpoint)
        r2 = client.post(
            "/api/comfyui/generate",
            json={
                "mode": "t2i",
                "image_engine": "anima",
                "enable_turbo": True,
                "project_id": "demo_sample",
                "prompt": "anima cyberpunk",
                "steps": 8,
                "cfg": 1.0,
            },
        )
        assert r2.status_code == 200
        j2 = _wait_job(client, r2.json()["job_id"])
        assert j2["status"] == "succeeded", j2
        assert j2["image_engine"] == "anima"
        wf2 = fake.submitted_workflows[1]
        assert wf2["1"]["class_type"] == "UNETLoader"
        assert wf2["2"]["class_type"] == "LoraLoaderModelOnly"

        # 3. Anima I2I
        r3 = client.post(
            "/api/comfyui/generate",
            json={
                "mode": "i2i",
                "image_engine": "anima",
                "project_id": "demo_sample",
                "prompt": "anima polish",
                "first_frame_asset": "assets/bg/ref.png",
            },
        )
        assert r3.status_code == 200
        j3 = _wait_job(client, r3.json()["job_id"])
        assert j3["status"] == "succeeded", j3
        assert fake.submitted_workflows[2]["1"]["class_type"] == "UNETLoader"
        assert fake.submitted_workflows[2]["7"]["class_type"] == "LoadImage"

        # 4. MiniMax H3 T2V (ignores missing first_frame_asset & produces video)
        r4 = client.post(
            "/api/comfyui/generate",
            json={
                "mode": "t2v",
                "project_id": "demo_sample",
                "prompt": "wide neon stage pan",
                "width": 960,
                "height": 544,
                "duration_sec": 3.0,
                "turbo_steps": 4,
            },
        )
        assert r4.status_code == 200
        j4 = _wait_job(client, r4.json()["job_id"])
        assert j4["status"] == "succeeded", j4
        assert j4["media_type"] == "video"
        assert all(n["class_type"] != "LoadImage" for n in fake.submitted_workflows[3].values())

        # 5. HTML controls exist
        html = client.get("/").text
        assert 'id="comfyModeT2vBtn"' in html
        assert 'id="comfyEngineSelect"' in html
        assert 'id="comfyAnimaTurboCheck"' in html
        assert 'value="noobai_vpred"' in html
        assert 'value="anima"' in html
