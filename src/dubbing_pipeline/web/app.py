from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import os
import re
import shutil
import socket
import stat
import sys
import tempfile
import time
import wave
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError

from dubbing_pipeline.audio.envelope import compute_mouth_envelope
from dubbing_pipeline.packs import load_pack
from dubbing_pipeline.parser import ScriptDocument, load_characters, load_script, load_settings
from dubbing_pipeline.pipeline.runner import PipelineRunner, ShotArtifact, create_tts_provider
from dubbing_pipeline.providers import (
    DEFAULT_EDGE_VOICES,
    ComfyUIError,
    ComfyUIVisualProvider,
    EdgeTTSError,
    GPTSoVITSError,
    TTSRequest,
)
from dubbing_pipeline.providers.comfyui_client import find_output_media, watch_prompt_ws
from dubbing_pipeline.providers.comfyui_workflows import (
    DEFAULT_SDXL_NEGATIVE,
    build_anima_i2i_workflow,
    build_anima_t2i_workflow,
    build_minimax_h3_i2v_workflow,
    build_minimax_h3_t2v_workflow,
    build_sdxl_i2i_workflow,
    build_sdxl_t2i_workflow,
)
from dubbing_pipeline.providers.gpt_sovits import DEFAULT_MODEL_PROFILES, detect_text_lang
from dubbing_pipeline.web.jobs import JobManager, parse_remotion_progress

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_\-\.]+$")
_ALLOWED_LIVE2D_EXTS = frozenset({".json", ".moc", ".mtn", ".png", ".js"})
_ALLOWED_VENDOR_FILES = frozenset({"live2d.min.js", "pixi.min.js", "cubism2.min.js"})

CommandRunner = Callable[[list[str], Path, Callable[[str], None]], Awaitable[int]]


def _match_emotion_ref_meta(char_ref: dict[str, Any], emotion: str | None) -> tuple[str, str]:
    base_profile = str(char_ref.get("model_profile") or "default")
    emo_map = char_ref.get("emotion_refs")
    if emotion and isinstance(emo_map, dict):
        want = emotion.strip().lower()
        for k, sub in emo_map.items():
            if isinstance(sub, dict) and str(k).strip().lower() == want:
                return str(k), str(sub.get("model_profile") or base_profile)
    return "default", base_profile


def _resolve_live2d_dir(pack_root: Path, repo_root: Path) -> Path | None:
    env_dir = os.environ.get("KIRA_LIVE2D_DIR")
    if env_dir:
        cand = Path(env_dir).resolve()
        if cand.is_dir():
            return cand
    for cand in (pack_root / "assets" / "live2d", repo_root / "assets" / "live2d"):
        if cand.is_dir():
            return cand.resolve()
    return None


def _resolve_vendor_file(repo_root: Path, filename: str) -> Path | None:
    if filename not in _ALLOWED_VENDOR_FILES:
        return None
    env_vendor = os.environ.get("KIRA_LIVE2D_VENDOR_DIR")
    candidates: list[Path] = []
    if env_vendor:
        candidates.append(Path(env_vendor) / filename)
    stage_dir = repo_root / "stage-renderer"
    candidates.append(stage_dir / "vendor" / filename)
    if filename == "pixi.min.js":
        candidates.append(stage_dir / "node_modules" / "pixi.js" / "dist" / "browser" / "pixi.min.js")
    elif filename == "cubism2.min.js":
        candidates.append(stage_dir / "node_modules" / "pixi-live2d-display" / "dist" / "cubism2.min.js")
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


class ShotEditPayload(BaseModel):
    shot_id: str = Field(..., min_length=1)
    character: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    emotion: str = Field(default="neutral")
    lang: str | None = Field(default=None)
    tts_text: str | None = Field(default=None)
    audio_override: str | None = Field(default=None)
    prefix_audio: str | None = Field(default=None)
    prefix_gap_sec: float = Field(default=0.05, ge=0.0, le=2.0)
    pause_after: float = Field(default=0.35, ge=0.0, le=10.0)
    speed: float | None = Field(default=None, gt=0.25, le=2.5)
    visual_mode: str = Field(default="stage_2d")
    image: str | None = None
    last_image: str | None = None
    motion_prompt: str | None = None
    seed: int | None = None
    use_upscale: bool = False
    video_clip: str | None = None
    background: str | None = None
    theater_bg: str | None = None
    stage: dict[str, Any] | None = None
    props: list[dict[str, Any]] = Field(default_factory=list)
    sfx: list[dict[str, Any]] = Field(default_factory=list)
    director: list[Any] = Field(default_factory=list)
    camera: str | dict[str, Any] | None = Field(default=None)


class ScriptSaveRequest(BaseModel):
    script_name: str | None = None
    title: str | None = None
    shots: list[ShotEditPayload] = Field(..., min_length=1)


class SynthLineRequest(BaseModel):
    provider: str = Field(default="gpt_sovits")
    text: str = Field(..., min_length=1)
    tts_text: str | None = Field(default=None)
    character: str = Field(..., min_length=1)
    emotion: str = Field(default="neutral")
    lang: str | None = Field(default=None)
    speed: float = Field(default=1.0, gt=0.25, le=2.5)
    model_profile: str | None = Field(default=None)
    edge_voice: str | None = Field(default=None)
    temperature: float | None = Field(default=None, ge=0.1, le=1.5)
    top_k: int | None = Field(default=None, ge=1, le=50)
    top_p: float | None = Field(default=None, ge=0.1, le=1.0)
    project_id: str = Field(default="demo_sample")


class VoiceProfileUpdateRequest(BaseModel):
    model_profile: str = Field(..., min_length=1)


class AdoptTakeRequest(BaseModel):
    take_filename: str = Field(..., min_length=1)


class RunEpisodeRequest(BaseModel):
    script_name: str | None = None
    provider: str = Field(default="gpt_sovits")


class RenderPreviewRequest(BaseModel):
    script_name: str | None = None


class ExportResolveRequest(BaseModel):
    script_name: str | None = None
    auto_import: bool = Field(default=False)


class SyncPreviewAudioRequest(BaseModel):
    script_name: str | None = None


class UploadAssetRequest(BaseModel):
    filename: str
    content_base64: str
    category: str = Field(default="image")
    shot_id: str | None = None
    prop_id: str | None = None
    target_path: str | None = None
    script_name: str | None = None
    bind_to_script: bool = Field(default=True)


class BindAssetRequest(BaseModel):
    asset_path: str
    category: str
    shot_id: str | None = None
    prop_id: str | None = None
    sfx_name: str | None = None
    script_name: str | None = None


class ComfyUIGenerateRequest(BaseModel):
    mode: Literal["t2i", "i2i", "t2v", "i2v"]
    image_engine: Literal["sdxl", "noobai_vpred", "anima"] = Field(default="sdxl")
    enable_turbo: bool = Field(default=False)
    project_id: str = Field(default="demo_sample")
    shot_id: str | None = None
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = Field(default=DEFAULT_SDXL_NEGATIVE)
    checkpoint: str | None = None
    first_frame_asset: str | None = None
    last_frame_asset: str | None = None
    width: int = Field(default=832, ge=64, le=2048)
    height: int = Field(default=1216, ge=64, le=2048)
    steps: int = Field(default=28, ge=1, le=100)
    cfg: float = Field(default=5.5, ge=1.0, le=20.0)
    denoise: float = Field(default=0.65, ge=0.05, le=1.0)
    duration_sec: float = Field(default=5.0, ge=0.5, le=15.0)
    turbo_steps: int = Field(default=4)
    enable_upscale: bool = Field(default=False)
    seed: int | None = None


def _is_dir_link(path: Path) -> bool:
    try:
        if os.path.islink(path):
            return path.is_dir()
        is_junc = getattr(os.path, "isjunction", None)
        if is_junc is not None and is_junc(path):
            return path.is_dir()
        if os.name == "nt":
            st = os.lstat(path)
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
            return bool(getattr(st, "st_file_attributes", 0) & reparse_flag) and path.is_dir()
    except OSError:
        return False
    return False


_ASSET_ZONE_ORDER: tuple[tuple[str, str], ...] = (
    ("bg", "背景"),
    ("props", "道具"),
    ("chibi", "Q版"),
    ("stickers", "贴纸库"),
    ("sprites", "立绘与差分"),
    ("images", "AI生图"),
    ("videos", "AI视频"),
    ("audio", "音频/音效"),
    ("other", "其他"),
)
_ASSET_ZONE_LABELS = dict(_ASSET_ZONE_ORDER)


def _classify_asset_zone(rel_path: str) -> tuple[str, str]:
    p = rel_path.strip().replace("\\", "/").lower()
    parts = [seg for seg in p.split("/") if seg]
    if p.startswith("assets/bg/") or (len(parts) >= 4 and parts[0] == "assets" and parts[2] == "bg"):
        key = "bg"
    elif p.startswith("assets/props/"):
        key = "props"
    elif p.startswith("assets/ganso_chibi/"):
        key = "chibi"
    elif p.startswith("assets/stickers/"):
        key = "stickers"
    elif (
        p.startswith("assets/chars/")
        or p.startswith("assets/sprites/")
        or (len(parts) >= 4 and parts[0] == "assets" and parts[2] == "sprites")
    ):
        key = "sprites"
    elif p.startswith("assets/images/") or p.startswith("assets/uploads/"):
        key = "images"
    elif p.startswith("assets/videos/"):
        key = "videos"
    elif p.startswith("assets/bgm/") or p.startswith("assets/sfx/"):
        key = "audio"
    else:
        key = "other"
    return key, _ASSET_ZONE_LABELS[key]


def _serialize_comfy_job(rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in rec.items() if k != "finished_at_ts"}
    end_ts = rec.get("finished_at_ts") or time.time()
    start_ts = float(rec.get("created_at_ts") or end_ts)
    out["elapsed_sec"] = round(max(0.0, float(end_ts) - start_ts), 1)
    return out


def _map_comfy_node_stage(node_type: str | None) -> str:
    nt = str(node_type or "")
    if nt in {
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "CheckpointLoaderSimple",
        "LoraLoaderModelOnly",
        "UpscaleModelLoader",
    }:
        return "加载模型中"
    if nt == "ModelSamplingDiscrete":
        return "配置 V-Pred 采样"
    if nt == "ImageUpscaleWithModel":
        return "2x 动漫超分中"
    if nt in {"VAEDecode", "VAEDecodeAudio"}:
        return "解码画面中"
    if nt in {"CreateVideo", "SaveVideo", "SaveImage"}:
        return "封装保存中"
    if nt in {"KSampler", "SamplerCustomAdvanced", "MiniMaxH3ImageToVideo"}:
        return "推理采样中"
    if nt == "LoadImage":
        return "读取参考图"
    return f"执行节点 {nt}" if nt else "推理中"


def _is_path_within(child: Path, parent: Path) -> bool:
    c = Path(os.path.normcase(os.path.abspath(str(child))))
    p = Path(os.path.normcase(os.path.abspath(str(parent))))
    return c == p or p in c.parents


def _normalize_stage_asset_rel(rel_path: str | None, *, allow_assets_only: bool = True) -> str | None:
    if not rel_path or not isinstance(rel_path, str):
        return None
    if "\x00" in rel_path:
        return None
    raw = rel_path.strip().replace("\\", "/")
    if not raw:
        return None
    # Reject absolute POSIX paths, UNC paths, and Windows drive-letter paths (e.g. C:/...)
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        return None
    parts = [seg for seg in raw.split("/") if seg not in ("", ".")]
    if not parts:
        return None
    if any(seg == ".." or ":" in seg or "\x00" in seg for seg in parts):
        return None
    if allow_assets_only and parts[0] != "assets":
        return None
    return "/".join(parts)


def _resolve_stage_asset_path(
    stage_public_dir: Path, rel_path: str | None, *, allow_assets_only: bool = True
) -> Path | None:
    """Resolve a stage asset path while permitting legitimate directory junctions/symlinks
    mounted directly under ``stage-renderer/public/assets/`` and blocking traversal escapes.
    """
    clean = _normalize_stage_asset_rel(rel_path, allow_assets_only=allow_assets_only)
    if clean is None:
        return None
    parts = clean.split("/")
    public_logical = Path(os.path.abspath(str(stage_public_dir)))
    public_real = public_logical.resolve()
    allowed_real = public_real
    cur_logical = public_logical
    inside_mounted_link = False
    for idx, seg in enumerate(parts):
        next_logical = cur_logical / seg
        if idx < len(parts) - 1 and parts[0] == "assets" and _is_dir_link(next_logical):
            # Only trust directory links that themselves reside inside public_real.
            # Nested links inside an already-mounted external directory cannot widen allowed_real.
            if not inside_mounted_link:
                try:
                    allowed_real = next_logical.resolve()
                    inside_mounted_link = True
                except OSError:
                    return None
        cur_logical = next_logical
    try:
        real_target = cur_logical.resolve()
    except OSError:
        return None
    if real_target == allowed_real or not _is_path_within(real_target, allowed_real):
        return None
    return real_target


def _load_voice_refs_safe(refs_path: Path) -> dict[str, Any]:
    if not refs_path.is_file():
        return {"default_api_url": "http://127.0.0.1:9880", "default_text_lang": "zh", "characters": {}}
    return json.loads(refs_path.read_text(encoding="utf-8"))


def _list_model_profiles(voice_refs: dict[str, Any]) -> list[str]:
    profiles: list[str] = list(DEFAULT_MODEL_PROFILES.keys())
    user_profiles = voice_refs.get("model_profiles")
    if isinstance(user_profiles, dict):
        for k in user_profiles.keys():
            name = str(k).strip()
            if name and name not in profiles:
                profiles.append(name)
    return profiles


def _validate_safe_segment(value: str, field_name: str = "segment") -> str:
    if (
        not value
        or value in {".", ".."}
        or ".." in value
        or "/" in value
        or "\\" in value
        or not _SAFE_SEGMENT_RE.match(value)
    ):
        raise HTTPException(status_code=400, detail=f"Invalid {field_name}")
    return value


def _resolve_script_path(pack_dir: Path, script_path: Path | None, script_name: str | None) -> Path:
    scripts_dir = (pack_dir / "scripts").resolve()
    if script_name:
        _validate_safe_segment(script_name, "script_name")
        candidate = (scripts_dir / script_name).resolve()
        if candidate.parent != scripts_dir or not candidate.is_file():
            raise HTTPException(status_code=404, detail=f"Script not found: {script_name}")
        return candidate
    if script_path and script_path.is_file():
        return script_path.resolve()
    if scripts_dir.is_dir():
        yamls = sorted(scripts_dir.glob("*.yaml"))
        if yamls:
            return yamls[0].resolve()
    raise HTTPException(status_code=404, detail="No YAML scripts found in pack scripts/ directory")


async def _default_command_runner(
    cmd: list[str],
    cwd: Path,
    on_line: Callable[[str], None],
) -> int:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None
    while True:
        raw = await proc.stdout.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").rstrip()
        if line:
            on_line(line)
    return await proc.wait()


_SUPPORTED_WEB_PROVIDERS = frozenset({"gpt_sovits", "edge_tts"})


def _check_tcp_port(host: str, port: int, timeout: float = 0.35) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _format_tts_error(provider: str, exc: Exception) -> dict[str, str]:
    if isinstance(exc, EdgeTTSError):
        reason = exc.reason
        hint = exc.hint
        return {"detail": f"{reason}\n建议：{hint}" if hint else reason, "reason": reason, "hint": hint}
    if isinstance(exc, GPTSoVITSError):
        raw = str(exc)
        reason = raw
        if "api_v2.py" in raw or "ConnectError" in raw or "无法连接" in raw or "Connection" in raw:
            hint = "请先启动本地 GPT-SoVITS（默认监听 127.0.0.1:9880），或把顶栏配音引擎切换为 edge_tts（免费在线通用语音）。"
        elif "未在 voice_refs.json" in raw:
            hint = "请先在当前素材包的 voice_refs.json 中配置该角色的参考干声，或先切换到 edge_tts 试听。"
        else:
            hint = "请检查本地 GPT-SoVITS 日志与参考音频配置，或暂时切换到 edge_tts 排查。"
        return {"detail": f"{reason}\n建议：{hint}", "reason": reason, "hint": hint}
    reason = str(exc)
    if provider == "gpt_sovits":
        hint = "请确认本地 GPT-SoVITS（127.0.0.1:9880）已启动，或切换至 edge_tts 在线语音。"
    else:
        hint = "请执行 pip install edge-tts 并检查网络连接后重试。"
    return {"detail": f"{reason}\n建议：{hint}", "reason": reason, "hint": hint}


def _unsupported_provider_response(provider: str) -> JSONResponse:
    if provider == "mock":
        reason = "已移除白噪音/正弦波 mock 假配音引擎，严禁输出假音频占位。"
        hint = "请选择 gpt_sovits（本地角色克隆 AI）或 edge_tts（免费在线通用语音，需先执行 pip install edge-tts）。"
    else:
        reason = f"不支持的配音引擎：{provider}"
        hint = "可用引擎：gpt_sovits（本地角色克隆 AI）、edge_tts（免费在线通用语音）。"
    return JSONResponse(
        status_code=400,
        content={"detail": f"{reason}\n建议：{hint}", "reason": reason, "hint": hint},
    )


def create_app(
    pack_dir: str | Path = "packs/demo_sample",
    script_path: str | Path | None = None,
    settings_path: str | Path | None = None,
    base_dir: str | Path | None = None,
    command_runner: CommandRunner | None = None,
    tts_provider_factory: Callable[[str, Any, Path], Any] | None = None,
    comfyui_client_factory: Callable[[str], Any] | None = None,
) -> FastAPI:
    repo_root = Path(base_dir).resolve() if base_dir else Path.cwd().resolve()
    pack_root, pack_cfg = load_pack(pack_dir)
    resolved_settings_path = (
        Path(settings_path).resolve()
        if settings_path
        else (repo_root / "configs" / "settings.yaml").resolve()
    )
    default_script_path = Path(script_path).resolve() if script_path else None
    output_root = (repo_root / "output").resolve()
    preview_root = (output_root / "web_preview").resolve()
    preview_root.mkdir(parents=True, exist_ok=True)
    runner_exec: CommandRunner = command_runner or _default_command_runner
    jobs = JobManager()

    app = FastAPI(title="KiraStudio Web Console", version="0.2.0")
    app.state.pack_root = pack_root
    app.state.pack_cfg = pack_cfg
    app.state.repo_root = repo_root
    app.state.settings_path = resolved_settings_path
    app.state.default_script_path = default_script_path
    app.state.preview_root = preview_root
    app.state.output_root = output_root
    app.state.jobs = jobs
    app.state.provider_cache = {}
    app.state.bg_tasks = set()
    app.state.heavy_job_lock = asyncio.Lock()
    app.state.comfyui_jobs = {}
    app.state.comfyui_job_lock = asyncio.Lock()

    def _prune_comfyui_jobs(max_items: int = 100) -> None:
        all_jobs = app.state.comfyui_jobs
        if len(all_jobs) <= max_items:
            return
        removable = sorted(
            (
                (float(j.get("created_at_ts") or 0.0), jid)
                for jid, j in all_jobs.items()
                if j.get("status") not in ("queued", "running")
            ),
            key=lambda item: item[0],
        )
        for _, jid in removable:
            if len(all_jobs) <= max_items:
                break
            all_jobs.pop(jid, None)

    def _get_comfyui_client() -> Any:
        settings = load_settings(resolved_settings_path)
        env_url = os.environ.get("COMFYUI_BASE_URL")
        base_url = (env_url or settings.comfyui.base_url or "http://127.0.0.1:8188").rstrip("/")
        if comfyui_client_factory is not None:
            return comfyui_client_factory(base_url)
        return ComfyUIVisualProvider(base_url=base_url, workflows=settings.comfyui.workflows)

    def _spawn_bg(coro: Awaitable[None]) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        app.state.bg_tasks.add(task)
        task.add_done_callback(app.state.bg_tasks.discard)
        return task

    def _get_provider(provider_name: str, settings: Any, voice_refs_path: Path) -> Any:
        if tts_provider_factory is not None:
            return tts_provider_factory(provider_name, settings, voice_refs_path)
        mtime_ns = voice_refs_path.stat().st_mtime_ns if voice_refs_path.is_file() else 0
        key = (provider_name, str(voice_refs_path.resolve()), mtime_ns)
        cached = app.state.provider_cache.get(key)
        if cached is not None:
            return cached
        prov = create_tts_provider(provider_name, settings, voice_refs_path=voice_refs_path)
        app.state.provider_cache[key] = prov
        return prov

    @app.get("/api/doctor")
    async def get_doctor_status() -> dict[str, Any]:
        # 1. TTS engines
        gpt_up = _check_tcp_port("127.0.0.1", 9880)
        edge_installed = bool(importlib.util.find_spec("edge_tts"))
        if gpt_up:
            tts_item = {
                "key": "tts_engine",
                "label": "配音引擎",
                "status": "ok",
                "summary": "GPT-SoVITS 在线" + (" · Edge TTS 可用" if edge_installed else ""),
                "reason": "本地 GPT-SoVITS 服务已在 127.0.0.1:9880 响应。",
                "hint": "可直接使用本地角色克隆 AI 配音。" if edge_installed else "如需零门槛在线通用语音，也可安装 edge-tts 作为备用。",
                "command": "" if edge_installed else "pip install edge-tts",
                "action": None,
                "details": {"gpt_sovits_reachable": True, "edge_tts_installed": edge_installed},
            }
        elif edge_installed:
            tts_item = {
                "key": "tts_engine",
                "label": "配音引擎",
                "status": "warn",
                "summary": "本地未启动 · Edge TTS 可用",
                "reason": "未检测到本地 GPT-SoVITS 服务（127.0.0.1:9880）。",
                "hint": "新手可一键切换到 Edge TTS（免费在线通用语音，需联网）；要使用角色克隆 AI 请先启动本地 GPT-SoVITS。",
                "command": "",
                "action": "switch_edge_tts",
                "details": {"gpt_sovits_reachable": False, "edge_tts_installed": True},
            }
        else:
            tts_item = {
                "key": "tts_engine",
                "label": "配音引擎",
                "status": "error",
                "summary": "无可用配音引擎",
                "reason": "本地 GPT-SoVITS（127.0.0.1:9880）未启动，且当前环境未安装 edge-tts。",
                "hint": "请启动本地 GPT-SoVITS 服务，或先安装免费的 Edge TTS 在线通用语音后再试听。",
                "command": "pip install edge-tts",
                "action": "switch_edge_tts",
                "details": {"gpt_sovits_reachable": False, "edge_tts_installed": False},
            }

        # 2. Live2D & stage assets
        l2d_dir = _resolve_live2d_dir(pack_root, repo_root)
        l2d_count = 0
        if l2d_dir is not None and l2d_dir.is_dir():
            l2d_count = sum(
                1
                for sub in l2d_dir.iterdir()
                if sub.is_dir() and ((sub / "model.json").is_file() or (sub / "meta.json").is_file())
            )
        if l2d_dir is not None and l2d_count > 0:
            l2d_label = "KIRA_LIVE2D_DIR" if os.environ.get("KIRA_LIVE2D_DIR") else "assets/live2d"
            l2d_item = {
                "key": "live2d_assets",
                "label": "Live2D 与舞台素材",
                "status": "ok",
                "summary": f"{l2d_count} 个 Live2D 角色",
                "reason": f"已在 {l2d_label} 识别到 {l2d_count} 个 Live2D 角色模型。",
                "hint": "可在「舞台素材」页核对背景/BGM/道具就绪度并调整站位。",
                "command": "",
                "action": "open_assets",
                "details": {"live2d_dir_label": l2d_label, "live2d_char_count": l2d_count},
            }
        else:
            env_set = bool(os.environ.get("KIRA_LIVE2D_DIR"))
            l2d_item = {
                "key": "live2d_assets",
                "label": "Live2D 与舞台素材",
                "status": "warn",
                "summary": "未识别到 Live2D 模型",
                "reason": (
                    "KIRA_LIVE2D_DIR 已设置，但目录不存在或其中未找到 model.json/meta.json。"
                    if env_set
                    else "未配置 KIRA_LIVE2D_DIR，且默认 assets/live2d/ 目录为空。"
                ),
                "hint": "仍可使用 PNG 差分立绘模式；如需 Live2D 预览与动作下拉，请设置 KIRA_LIVE2D_DIR 指向模型根目录并重启工作台。",
                "command": "set KIRA_LIVE2D_DIR=<your_live2d_dir>",
                "action": "open_assets",
                "details": {"live2d_dir_label": "KIRA_LIVE2D_DIR" if env_set else "未配置", "live2d_char_count": 0},
            }

        # 3. FFmpeg
        ffmpeg_ok = bool(shutil.which("ffmpeg"))
        if ffmpeg_ok:
            ffmpeg_item = {
                "key": "ffmpeg",
                "label": "FFmpeg",
                "status": "ok",
                "summary": "已就绪",
                "reason": "系统 PATH 中已检测到 ffmpeg，可进行 Edge TTS 转码与音视频合成。",
                "hint": "无需额外操作。",
                "command": "",
                "action": None,
                "details": {"available": True},
            }
        else:
            ffmpeg_item = {
                "key": "ffmpeg",
                "label": "FFmpeg",
                "status": "warn",
                "summary": "未检测到",
                "reason": "系统 PATH 中未找到 ffmpeg。",
                "hint": "仅影响 Edge TTS 转码与最终音频/视频合成，不影响编写台本与调整摆位。",
                "command": "winget install Gyan.FFmpeg",
                "action": None,
                "details": {"available": False},
            }

        # 4. Remotion render environment
        node_ok = bool(shutil.which("node"))
        stage_dir = repo_root / "stage-renderer"
        nm_ok = (stage_dir / "node_modules" / "@remotion").is_dir() or (stage_dir / "node_modules").is_dir()
        if node_ok and nm_ok:
            remotion_item = {
                "key": "remotion",
                "label": "Remotion 渲染",
                "status": "ok",
                "summary": "Node 与依赖就绪",
                "reason": "已检测到 node 可执行文件及 stage-renderer/node_modules。",
                "hint": "素材齐全后即可直接点击「出预览视频」。",
                "command": "",
                "action": "open_assets",
                "details": {"node_available": True, "node_modules_ready": True},
            }
        elif not node_ok:
            remotion_item = {
                "key": "remotion",
                "label": "Remotion 渲染",
                "status": "error",
                "summary": "缺少 Node.js",
                "reason": "系统 PATH 中未检测到 node。",
                "hint": "不影响编辑台本与试听配音；如需渲染预览视频，请先安装 Node.js 18+ 并在 stage-renderer 执行 npm install。",
                "command": "cd stage-renderer && npm install",
                "action": None,
                "details": {"node_available": False, "node_modules_ready": nm_ok},
            }
        else:
            remotion_item = {
                "key": "remotion",
                "label": "Remotion 渲染",
                "status": "warn",
                "summary": "缺少前端依赖",
                "reason": "已检测到 Node.js，但未找到 stage-renderer/node_modules。",
                "hint": "不影响编辑台本与试听配音；渲染预览视频前请先安装 Remotion 依赖。",
                "command": "cd stage-renderer && npm install",
                "action": None,
                "details": {"node_available": True, "node_modules_ready": False},
            }

        # 5. ComfyUI local visual generation server
        comfy_client = _get_comfyui_client()
        comfy_stats = await asyncio.to_thread(comfy_client.get_system_stats, 1.5)
        comfy_online = bool(comfy_stats.get("online"))
        if comfy_online:
            comfy_ckpts = await asyncio.to_thread(comfy_client.list_checkpoints, 2.0)
            gpu = comfy_stats.get("gpu") or {}
            gpu_name = gpu.get("name") or "未知 GPU"
            vram_free = gpu.get("vram_free_mb")
            vram_total = gpu.get("vram_total_mb")
            vram_txt = f"{vram_free}/{vram_total} MB" if vram_total else "显存信息未知"
            comfy_item = {
                "key": "comfyui",
                "label": "ComfyUI",
                "status": "ok",
                "summary": f"在线 · {len(comfy_ckpts)} 底模",
                "reason": f"已在 {comfy_stats.get('base_url')} 响应（{gpu_name}，可用显存 {vram_txt}）。",
                "hint": "可前往「AI 生图/视频」页执行 SDXL 文生图 / 图生图或 MiniMax H3 图生视频。",
                "command": "",
                "action": "open_comfyui",
                "details": {
                    "online": True,
                    "base_url": comfy_stats.get("base_url"),
                    "gpu": gpu or None,
                    "checkpoint_count": len(comfy_ckpts),
                },
            }
        else:
            comfy_item = {
                "key": "comfyui",
                "label": "ComfyUI",
                "status": "warn",
                "summary": "未启动",
                "reason": f"未检测到本地 ComfyUI 服务（{comfy_stats.get('base_url')}）。未启动 ComfyUI，不影响 2D 舞台与配音。",
                "hint": "如需使用 AI 生图或 MiniMax H3 视频生成，请先启动本地 ComfyUI（默认端口 8188）后再点刷新。",
                "command": "",
                "action": "open_comfyui",
                "details": {
                    "online": False,
                    "base_url": comfy_stats.get("base_url"),
                    "gpu": None,
                    "checkpoint_count": 0,
                },
            }

        checks = [tts_item, l2d_item, ffmpeg_item, remotion_item, comfy_item]
        statuses = {c["status"] for c in checks}
        overall = "error" if "error" in statuses else ("warn" if "warn" in statuses else "ok")
        return {
            "status": overall,
            "checks": checks,
            "edge_voices": DEFAULT_EDGE_VOICES,
        }

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        if not html_file.is_file():
            raise HTTPException(status_code=500, detail="index.html missing")
        return HTMLResponse(content=html_file.read_text(encoding="utf-8"))

    @app.get("/api/state")
    async def get_state(script_name: str | None = None) -> dict[str, Any]:
        scripts_dir = pack_root / "scripts"
        available_scripts = sorted(p.name for p in scripts_dir.glob("*.yaml")) if scripts_dir.is_dir() else []
        target_script = _resolve_script_path(pack_root, default_script_path, script_name)
        doc = load_script(target_script)
        chars_cfg = load_characters(pack_cfg.resolve_characters_path(pack_root))
        voice_refs_path = pack_cfg.resolve_voice_refs_path(pack_root)
        voice_refs = _load_voice_refs_safe(voice_refs_path)
        char_refs = voice_refs.get("characters") or {}

        characters_list = []
        for key, cfg in chars_cfg.characters.items():
            vr = char_refs.get(key) or {}
            emo_refs = vr.get("emotion_refs")
            emo_keys = sorted(str(k) for k in emo_refs.keys()) if isinstance(emo_refs, dict) else []
            characters_list.append(
                {
                    "key": key,
                    "display_name": cfg.display_name,
                    "provider": cfg.provider,
                    "default_speed": cfg.default_speed,
                    "model_profile": vr.get("model_profile") or "default",
                    "prompt_lang": vr.get("prompt_lang") or "-",
                    "text_lang": vr.get("text_lang") or voice_refs.get("default_text_lang", "zh"),
                    "emotion_refs": emo_keys,
                }
            )

        shots_payload = []
        for s in doc.shots:
            wav_file = preview_root / doc.project_id / f"{s.shot_id}.wav"
            audio_url = f"/api/audio/{doc.project_id}/{s.shot_id}.wav" if wav_file.is_file() else None
            shots_payload.append({**s.model_dump(mode="json"), "audio_url": audio_url})

        manifest_file = output_root / doc.project_id / "manifest.json"
        preview_mp4 = output_root / doc.project_id / f"{doc.project_id}_preview.mp4"

        return {
            "pack": {
                "name": pack_cfg.name,
                "display_name": pack_cfg.display_name or pack_cfg.name,
                "version": pack_cfg.version,
                "character_mode": pack_cfg.character_mode,
                "scripts": available_scripts,
            },
            "script_name": target_script.name,
            "script": {
                "title": doc.title,
                "project_id": doc.project_id,
                "template": doc.template,
                "aspect_ratio": doc.aspect_ratio,
                "default_pause_after": doc.default_pause_after,
                "default_bg": doc.default_bg,
                "shots": shots_payload,
            },
            "manifest_exists": manifest_file.is_file(),
            "preview_video_url": f"/api/video/{doc.project_id}/{preview_mp4.name}" if preview_mp4.is_file() else None,
            "characters": characters_list,
            "model_profiles": _list_model_profiles(voice_refs),
            "providers": ["gpt_sovits", "edge_tts"],
            "edge_voices": DEFAULT_EDGE_VOICES,
        }

    @app.get("/api/jobs/{job_id}")
    async def get_job_status(job_id: str) -> dict[str, Any]:
        rec = jobs.get_job(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return rec

    @app.post("/api/script/save")
    async def save_script(req: ScriptSaveRequest) -> dict[str, Any]:
        target_script = _resolve_script_path(pack_root, default_script_path, req.script_name)
        existing_raw = yaml.safe_load(target_script.read_text(encoding="utf-8")) or {}
        new_data: dict[str, Any] = {
            "title": req.title or existing_raw.get("title") or target_script.stem,
            "project_id": existing_raw.get("project_id") or target_script.stem,
            "aspect_ratio": existing_raw.get("aspect_ratio") or "9:16",
            "template": existing_raw.get("template") or "split_stage_9x16",
            "default_pause_after": existing_raw.get("default_pause_after", 0.35),
        }
        if existing_raw.get("default_bg"):
            new_data["default_bg"] = existing_raw["default_bg"]
        if existing_raw.get("bgm"):
            new_data["bgm"] = existing_raw["bgm"]

        clean_shots = []
        for item in req.shots:
            s_dict = item.model_dump(exclude_none=True)
            if not s_dict.get("props"):
                s_dict.pop("props", None)
            if not s_dict.get("sfx"):
                s_dict.pop("sfx", None)
            if not s_dict.get("director"):
                s_dict.pop("director", None)
            if not s_dict.get("use_upscale"):
                s_dict.pop("use_upscale", None)
            clean_shots.append(s_dict)
        new_data["shots"] = clean_shots

        try:
            validated = ScriptDocument.model_validate(new_data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        yaml_text = yaml.safe_dump(new_data, allow_unicode=True, sort_keys=False)
        fd, tmp_name = tempfile.mkstemp(prefix=".save_", suffix=".yaml.tmp", dir=str(target_script.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(yaml_text)
            os.replace(str(tmp_path), str(target_script))
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return {
            "status": "saved",
            "script_name": target_script.name,
            "shot_count": len(validated.shots),
        }

    @app.post("/api/characters/{char_key}/voice_profile")
    async def update_character_voice_profile(char_key: str, req: VoiceProfileUpdateRequest) -> dict[str, Any]:
        _validate_safe_segment(char_key, "char_key")
        voice_refs_path = pack_cfg.resolve_voice_refs_path(pack_root)
        if not voice_refs_path.is_file():
            raise HTTPException(status_code=404, detail="voice_refs.json not found")
        data = _load_voice_refs_safe(voice_refs_path)
        chars = data.get("characters")
        if not isinstance(chars, dict) or char_key not in chars or not isinstance(chars[char_key], dict):
            raise HTTPException(status_code=404, detail=f"Character not found in voice_refs.json: {char_key}")
        available_profiles = _list_model_profiles(data)
        target_profile = req.model_profile.strip()
        if target_profile not in available_profiles:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown model_profile '{target_profile}' (available: {', '.join(available_profiles)})",
            )
        chars[char_key]["model_profile"] = target_profile
        chars[char_key].pop("gpt_weights_path", None)
        chars[char_key].pop("sovits_weights_path", None)

        json_text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".vr_", suffix=".json.tmp", dir=str(voice_refs_path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json_text)
            os.replace(str(tmp_path), str(voice_refs_path))
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return {
            "status": "updated",
            "character": char_key,
            "model_profile": target_profile,
        }

    @app.post("/api/shots/{shot_id}/synth")
    async def synth_shot(shot_id: str, req: SynthLineRequest) -> dict[str, Any]:
        _validate_safe_segment(shot_id, "shot_id")
        _validate_safe_segment(req.project_id, "project_id")
        if req.provider not in _SUPPORTED_WEB_PROVIDERS:
            return _unsupported_provider_response(req.provider)

        voice_refs_path = pack_cfg.resolve_voice_refs_path(pack_root)
        voice_refs = _load_voice_refs_safe(voice_refs_path)
        char_ref = (voice_refs.get("characters") or {}).get(req.character) or {}
        raw_text = (req.tts_text or "").strip() or req.text
        used_text = raw_text.replace("/", "").strip() or req.text.replace("/", "")
        matched_emotion_ref, effective_profile = _match_emotion_ref_meta(char_ref, req.emotion)
        available_profiles = _list_model_profiles(voice_refs)
        override_profile = req.model_profile.strip() if req.model_profile else None
        if override_profile and override_profile != "default":
            if override_profile not in available_profiles:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown model_profile '{override_profile}' (available: {', '.join(available_profiles)})",
                )
            effective_profile = override_profile
        else:
            override_profile = None
        model_profile = (
            effective_profile if (req.provider == "gpt_sovits" and (char_ref or override_profile))
            else ("edge_tts" if req.provider == "edge_tts" else "default")
        )
        passthrough_auto = bool(req.lang and req.lang.strip().lower() == "auto")
        resolved_lang = detect_text_lang(
            used_text,
            explicit_lang=req.lang,
            default_lang=str(char_ref.get("text_lang") or voice_refs.get("default_text_lang") or "zh"),
            passthrough_auto=passthrough_auto,
        )

        extra_params: dict[str, Any] = {}
        if req.provider == "edge_tts" and req.edge_voice:
            extra_params["edge_voice"] = req.edge_voice.strip()
        if passthrough_auto:
            extra_params["passthrough_auto"] = True
        if override_profile:
            extra_params["model_profile"] = override_profile
        if req.temperature is not None:
            extra_params["temperature"] = float(req.temperature)
        if req.top_k is not None:
            extra_params["top_k"] = int(req.top_k)
        if req.top_p is not None:
            extra_params["top_p"] = float(req.top_p)

        settings = load_settings(resolved_settings_path)
        provider = _get_provider(req.provider, settings, voice_refs_path)
        tts_req = TTSRequest(
            shot_id=shot_id,
            character=req.character,
            voice_id=req.character,
            text=used_text,
            emotion=req.emotion,
            lang=resolved_lang,
            speed=req.speed,
            audio_format="wav",
            extra_params=extra_params,
        )

        t0 = time.perf_counter()
        try:
            res = await provider.synthesize(tts_req)
        except Exception as exc:
            err_body = _format_tts_error(req.provider, exc)
            status_code = 503 if isinstance(exc, EdgeTTSError) and exc.code in {"edge_tts_missing", "ffmpeg_missing"} else 502
            return JSONResponse(status_code=status_code, content=err_body)
        elapsed = round(time.perf_counter() - t0, 3)

        out_dir = (preview_root / req.project_id).resolve()
        if preview_root not in out_dir.parents:
            raise HTTPException(status_code=400, detail="Invalid project_id path")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_wav = (out_dir / f"{shot_id}.wav").resolve()
        if preview_root not in out_wav.parents:
            raise HTTPException(status_code=400, detail="Invalid output audio path")
        out_wav.write_bytes(res.audio_bytes)

        takes_dir = (out_dir / "takes").resolve()
        if preview_root not in takes_dir.parents:
            raise HTTPException(status_code=400, detail="Invalid takes path")
        takes_dir.mkdir(parents=True, exist_ok=True)
        safe_prof = re.sub(r"[^A-Za-z0-9_\-]", "", model_profile if req.provider == "gpt_sovits" else (req.edge_voice or "edge")) or "default"
        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        take_filename = f"{shot_id}__{ts_tag}__{safe_prof}.wav"
        take_wav = (takes_dir / take_filename).resolve()
        if takes_dir not in take_wav.parents:
            raise HTTPException(status_code=400, detail="Invalid take audio path")
        take_wav.write_bytes(res.audio_bytes)

        return {
            "shot_id": shot_id,
            "provider": req.provider,
            "model_profile": model_profile if req.provider == "gpt_sovits" else (req.edge_voice or "edge-tts"),
            "matched_emotion_ref": matched_emotion_ref,
            "resolved_lang": resolved_lang,
            "used_text": used_text,
            "take_filename": take_filename,
            "duration_sec": res.duration_sec,
            "sample_rate": res.sample_rate,
            "elapsed_sec": elapsed,
            "audio_url": f"/api/audio/{req.project_id}/{shot_id}.wav?t={int(time.time() * 1000)}",
        }

    @app.get("/api/live2d/catalog")
    async def get_live2d_catalog() -> dict[str, Any]:
        vendor_files_ready = {fn: (_resolve_vendor_file(repo_root, fn) is not None) for fn in sorted(_ALLOWED_VENDOR_FILES)}
        vendor_ready = all(vendor_files_ready.values())
        if pack_cfg.character_mode != "live2d":
            return {
                "available": False,
                "vendor_ready": vendor_ready,
                "vendor_files": vendor_files_ready,
                "character_mode": pack_cfg.character_mode,
                "hint": f"当前素材包为 {pack_cfg.character_mode} 模式（非 live2d），无需加载 Live2D 动作试看器。",
                "characters": {},
            }
        l2d_dir = _resolve_live2d_dir(pack_root, repo_root)
        if l2d_dir is None:
            return {
                "available": False,
                "vendor_ready": vendor_ready,
                "vendor_files": vendor_files_ready,
                "character_mode": pack_cfg.character_mode,
                "hint": "未检测到 Live2D 模型目录，请设置环境变量 KIRA_LIVE2D_DIR 或将模型放入 assets/live2d/。",
                "characters": {},
            }
        chars_out: dict[str, Any] = {}
        for sub in sorted(p for p in l2d_dir.iterdir() if p.is_dir()):
            model_json = sub / "model.json"
            if not model_json.is_file():
                continue
            ck = sub.name
            expressions: list[str] = []
            motions: list[str] = []
            try:
                mj = json.loads(model_json.read_text(encoding="utf-8"))
                if isinstance(mj.get("expressions"), list):
                    expressions = [str(e["name"]) for e in mj["expressions"] if isinstance(e, dict) and e.get("name")]
                if isinstance(mj.get("motions"), dict):
                    motions = sorted(str(k) for k in mj["motions"].keys())
            except Exception:
                pass
            meta_json = sub / "meta.json"
            if meta_json.is_file():
                try:
                    meta = json.loads(meta_json.read_text(encoding="utf-8"))
                    if not expressions and isinstance(meta.get("expressions"), list):
                        expressions = [str(e) for e in meta["expressions"]]
                    if not motions and isinstance(meta.get("motions"), list):
                        motions = [str(m) for m in meta["motions"]]
                except Exception:
                    pass
            chars_out[ck] = {
                "expressions": expressions,
                "motions": motions,
                "model_url": f"/api/live2d/assets/{ck}/model.json",
            }
        hint = (
            ""
            if vendor_ready
            else "已发现 Live2D 模型，但缺少前端运行库（live2d.min.js / pixi.min.js / cubism2.min.js），请配置 KIRA_LIVE2D_VENDOR_DIR。"
        )
        return {
            "available": len(chars_out) > 0,
            "vendor_ready": vendor_ready,
            "vendor_files": vendor_files_ready,
            "character_mode": pack_cfg.character_mode,
            "hint": hint,
            "characters": chars_out,
        }

    @app.get("/api/stage/options")
    async def get_stage_options() -> dict[str, Any]:
        """Return per-character selectable expressions/motions from Live2D and/or static sprite folders."""
        chars_out: dict[str, dict[str, Any]] = {}
        l2d_dir = _resolve_live2d_dir(pack_root, repo_root)
        l2d_available = False
        if l2d_dir is not None and l2d_dir.is_dir():
            for sub in sorted(p for p in l2d_dir.iterdir() if p.is_dir()):
                ck = sub.name
                exps: list[str] = []
                mots: list[str] = []
                model_json = sub / "model.json"
                if model_json.is_file():
                    try:
                        mj = json.loads(model_json.read_text(encoding="utf-8"))
                        if isinstance(mj.get("expressions"), list):
                            exps = [str(e["name"]) for e in mj["expressions"] if isinstance(e, dict) and e.get("name")]
                        if isinstance(mj.get("motions"), dict):
                            mots = sorted(str(k) for k in mj["motions"].keys())
                    except Exception:
                        pass
                meta_json = sub / "meta.json"
                if meta_json.is_file():
                    try:
                        meta = json.loads(meta_json.read_text(encoding="utf-8"))
                        if not exps:
                            raw_e = meta.get("expressions") or meta.get("expression_names") or []
                            if isinstance(raw_e, list):
                                exps = [str(e) for e in raw_e if e]
                        if not mots:
                            raw_m = meta.get("motions") or meta.get("motion_names") or []
                            if isinstance(raw_m, list):
                                mots = sorted({str(m) for m in raw_m if m})
                    except Exception:
                        pass
                if exps or mots or model_json.is_file():
                    l2d_available = True
                    chars_out[ck] = {
                        "expressions": sorted(set(exps)),
                        "motions": sorted(set(mots)),
                        "source": "live2d",
                    }

        sprites_root = (repo_root / "stage-renderer" / "public" / "assets" / "sprites").resolve()
        if sprites_root.is_dir():
            for sub in sorted(p for p in sprites_root.iterdir() if p.is_dir()):
                ck = sub.name
                sprite_emos: set[str] = set()
                for img in sub.glob("*.png"):
                    stem = img.stem
                    for suffix in ("_closed", "_half", "_open"):
                        if stem.endswith(suffix):
                            emo = stem[: -len(suffix)].strip()
                            if emo:
                                sprite_emos.add(emo)
                            break
                if sprite_emos:
                    if ck in chars_out:
                        merged = sorted(set(chars_out[ck]["expressions"]) | sprite_emos)
                        chars_out[ck]["expressions"] = merged
                        chars_out[ck]["source"] = "live2d+sprites"
                    else:
                        chars_out[ck] = {
                            "expressions": sorted(sprite_emos),
                            "motions": [],
                            "source": "sprites",
                        }

        return {
            "live2d_available": l2d_available,
            "live2d_hint": "" if l2d_available else "未检测到 Live2D 模型目录（可设置 KIRA_LIVE2D_DIR 或放入 assets/live2d/）",
            "characters": chars_out,
            "camera_framings": ["wide", "medium", "close_up", "extreme_closeup", "hard_cut_closeup"],
            "camera_moves": ["none", "slow_push", "shift_return", "slow_pan", "dutch_left", "dutch_right"],
            "camera_targets": ["auto", "left", "right", "center"],
        }

    @app.get("/api/live2d/assets/{char_key}/{file_path:path}")
    async def get_live2d_asset(char_key: str, file_path: str) -> FileResponse:
        _validate_safe_segment(char_key, "char_key")
        if not file_path or ".." in file_path or "\\" in file_path:
            raise HTTPException(status_code=400, detail="Invalid asset path")
        l2d_dir = _resolve_live2d_dir(pack_root, repo_root)
        if l2d_dir is None:
            raise HTTPException(status_code=404, detail="Live2D directory not configured")
        char_dir = (l2d_dir / char_key).resolve()
        if l2d_dir not in char_dir.parents or not char_dir.is_dir():
            raise HTTPException(status_code=404, detail="Character Live2D folder not found")
        target = (char_dir / file_path).resolve()
        if char_dir not in target.parents:
            raise HTTPException(status_code=403, detail="Access outside character directory denied")
        if target.suffix.lower() not in _ALLOWED_LIVE2D_EXTS:
            raise HTTPException(status_code=403, detail=f"Disallowed file extension: {target.suffix}")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Live2D asset not found")
        mime_map = {
            ".json": "application/json",
            ".moc": "application/octet-stream",
            ".mtn": "text/plain; charset=utf-8",
            ".png": "image/png",
            ".js": "application/javascript",
        }
        return FileResponse(target, media_type=mime_map.get(target.suffix.lower(), "application/octet-stream"))

    @app.get("/api/live2d/vendor/{filename}")
    async def get_live2d_vendor(filename: str) -> FileResponse:
        _validate_safe_segment(filename, "filename")
        target = _resolve_vendor_file(repo_root, filename)
        if target is None:
            raise HTTPException(status_code=404, detail=f"Vendor script not found: {filename}")
        return FileResponse(target, media_type="application/javascript")

    def _probe_wav_meta(wav_path: Path) -> tuple[float, int]:
        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate() or 32000
                frames = wf.getnframes()
                return round(frames / float(sr), 2), sr
        except Exception:
            return 0.0, 0

    def _parse_take_profile(take_stem: str) -> str:
        parts = take_stem.split("__")
        return parts[2] if len(parts) >= 3 else ""

    @app.get("/api/audio/{project_id}")
    async def list_project_audio(project_id: str) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        proj_dir = (preview_root / project_id).resolve()
        if preview_root not in proj_dir.parents:
            raise HTTPException(status_code=400, detail="Invalid project_id path")
        if not proj_dir.is_dir():
            return {
                "project_id": project_id,
                "files": [],
                "total_files": 0,
                "total_bytes": 0,
                "total_duration_sec": 0.0,
                "total_takes_count": 0,
                "total_takes_bytes": 0,
            }
        takes_dir = (proj_dir / "takes").resolve()
        takes_by_shot: dict[str, list[dict[str, Any]]] = {}
        total_takes_count = 0
        total_takes_bytes = 0
        if takes_dir.is_dir() and proj_dir in takes_dir.parents:
            take_paths = sorted(
                (p for p in takes_dir.glob("*.wav") if p.is_file()),
                key=lambda p: (p.stat().st_mtime, p.name),
                reverse=True,
            )
            for tp in take_paths:
                if "__" not in tp.stem:
                    continue
                sid = tp.stem.split("__", 1)[0]
                tst = tp.stat()
                tdur, tsr = _probe_wav_meta(tp)
                total_takes_count += 1
                total_takes_bytes += tst.st_size
                takes_by_shot.setdefault(sid, []).append(
                    {
                        "filename": tp.name,
                        "shot_id": sid,
                        "model_profile": _parse_take_profile(tp.stem),
                        "size_bytes": tst.st_size,
                        "duration_sec": tdur,
                        "sample_rate": tsr,
                        "modified_at": datetime.fromtimestamp(tst.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                        "audio_url": f"/api/audio/{project_id}/takes/{tp.name}?t={int(tst.st_mtime * 1000)}",
                    }
                )
        items: list[dict[str, Any]] = []
        total_bytes = 0
        total_dur = 0.0
        for p in sorted(proj_dir.glob("*.wav")):
            if not p.is_file():
                continue
            st = p.stat()
            dur, sr = _probe_wav_meta(p)
            total_bytes += st.st_size
            total_dur += dur
            shot_takes = takes_by_shot.get(p.stem, [])
            items.append(
                {
                    "filename": p.name,
                    "shot_id": p.stem,
                    "size_bytes": st.st_size,
                    "duration_sec": dur,
                    "sample_rate": sr,
                    "modified_at": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "audio_url": f"/api/audio/{project_id}/{p.name}?t={int(st.st_mtime * 1000)}",
                    "takes_count": len(shot_takes),
                    "takes": shot_takes,
                }
            )
        return {
            "project_id": project_id,
            "files": items,
            "total_files": len(items),
            "total_bytes": total_bytes,
            "total_duration_sec": round(total_dur, 2),
            "total_takes_count": total_takes_count,
            "total_takes_bytes": total_takes_bytes,
        }

    @app.get("/api/audio/{project_id}/takes/{filename}")
    async def get_project_audio_take(project_id: str, filename: str) -> FileResponse:
        _validate_safe_segment(project_id, "project_id")
        _validate_safe_segment(filename, "filename")
        if not filename.lower().endswith(".wav"):
            raise HTTPException(status_code=400, detail="Only .wav files are accessible")
        takes_dir = (preview_root / project_id / "takes").resolve()
        target = (takes_dir / filename).resolve()
        if preview_root not in target.parents or takes_dir not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Take audio file not found")
        return FileResponse(target, media_type="audio/wav")

    @app.delete("/api/audio/{project_id}/takes/{filename}")
    async def delete_project_audio_take(project_id: str, filename: str) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        _validate_safe_segment(filename, "filename")
        if not filename.lower().endswith(".wav"):
            raise HTTPException(status_code=400, detail="Only .wav files can be deleted")
        takes_dir = (preview_root / project_id / "takes").resolve()
        target = (takes_dir / filename).resolve()
        if preview_root not in target.parents or takes_dir not in target.parents:
            raise HTTPException(status_code=400, detail="Invalid take audio path")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Take audio file not found")
        freed = target.stat().st_size
        target.unlink()
        return {"deleted": True, "filename": filename, "freed_bytes": freed}

    @app.post("/api/audio/{project_id}/{shot_id}/adopt")
    async def adopt_project_audio_take(
        project_id: str, shot_id: str, req: AdoptTakeRequest
    ) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        _validate_safe_segment(shot_id, "shot_id")
        _validate_safe_segment(req.take_filename, "take_filename")
        if not req.take_filename.lower().endswith(".wav"):
            raise HTTPException(status_code=400, detail="Only .wav take files can be adopted")
        if not req.take_filename.startswith(f"{shot_id}__"):
            raise HTTPException(status_code=400, detail="Take file does not match shot_id")
        proj_dir = (preview_root / project_id).resolve()
        takes_dir = (proj_dir / "takes").resolve()
        src = (takes_dir / req.take_filename).resolve()
        if preview_root not in src.parents or takes_dir not in src.parents or not src.is_file():
            raise HTTPException(status_code=404, detail="Take audio file not found")
        dst = (proj_dir / f"{shot_id}.wav").resolve()
        if preview_root not in dst.parents:
            raise HTTPException(status_code=400, detail="Invalid target audio path")
        tmp_dst = (proj_dir / f".{shot_id}.wav.tmp").resolve()
        tmp_dst.write_bytes(src.read_bytes())
        os.replace(tmp_dst, dst)
        st = dst.stat()
        dur, sr = _probe_wav_meta(dst)
        return {
            "adopted": True,
            "shot_id": shot_id,
            "take_filename": req.take_filename,
            "duration_sec": dur,
            "sample_rate": sr,
            "size_bytes": st.st_size,
            "audio_url": f"/api/audio/{project_id}/{dst.name}?t={int(st.st_mtime * 1000)}",
        }

    @app.delete("/api/audio/{project_id}/{filename}")
    async def delete_project_audio(project_id: str, filename: str) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        _validate_safe_segment(filename, "filename")
        if not filename.lower().endswith(".wav"):
            raise HTTPException(status_code=400, detail="Only .wav files can be deleted")
        target = (preview_root / project_id / filename).resolve()
        if preview_root not in target.parents:
            raise HTTPException(status_code=400, detail="Invalid audio path")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Audio file not found")
        freed = target.stat().st_size
        target.unlink()
        return {"deleted": True, "filename": filename, "freed_bytes": freed}

    @app.post("/api/audio/{project_id}/clear")
    async def clear_project_audio(project_id: str) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        proj_dir = (preview_root / project_id).resolve()
        if preview_root not in proj_dir.parents:
            raise HTTPException(status_code=400, detail="Invalid project_id path")
        deleted_count = 0
        freed_bytes = 0
        if proj_dir.is_dir():
            for p in list(proj_dir.glob("*.wav")):
                if p.is_file():
                    freed_bytes += p.stat().st_size
                    p.unlink()
                    deleted_count += 1
            takes_dir = (proj_dir / "takes").resolve()
            if takes_dir.is_dir() and proj_dir in takes_dir.parents:
                for tp in list(takes_dir.glob("*.wav")):
                    if tp.is_file():
                        freed_bytes += tp.stat().st_size
                        tp.unlink()
                        deleted_count += 1
        return {"deleted_count": deleted_count, "freed_bytes": freed_bytes}

    def _inspect_stage_assets(
        doc: ScriptDocument, stage_public_dir: Path, manifest_path: Path | None
    ) -> dict[str, Any]:
        manifest_data: dict[str, Any] = {}
        if manifest_path is not None and manifest_path.is_file():
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    manifest_data = raw
            except Exception:
                manifest_data = {}
        manifest_shots_by_id: dict[str, dict[str, Any]] = {
            str(s.get("shot_id")): s
            for s in (manifest_data.get("shots") or [])
            if isinstance(s, dict) and s.get("shot_id")
        }

        def _check_rel(
            category: str,
            label: str,
            rel_path: str | None,
            shot_id: str | None = None,
            required: bool = True,
            prop_id: str | None = None,
        ) -> dict[str, Any] | None:
            if not rel_path or not isinstance(rel_path, str):
                return None
            clean = rel_path.strip().replace("\\", "/")
            if not clean:
                return None
            resolved = _resolve_stage_asset_path(stage_public_dir, clean, allow_assets_only=True)
            exists = False
            size_bytes = 0
            if resolved is not None:
                try:
                    if resolved.is_file():
                        exists = True
                        size_bytes = resolved.stat().st_size
                except OSError:
                    exists = False
            item: dict[str, Any] = {
                "category": category,
                "label": label,
                "shot_id": shot_id,
                "path": clean,
                "required": required,
                "exists": exists,
                "status": "ok" if exists else "missing",
                "size_bytes": size_bytes,
            }
            if prop_id is not None:
                item["prop_id"] = prop_id
            return item

        assets: list[dict[str, Any]] = []
        bgm_rel = manifest_data.get("bgm") if "bgm" in manifest_data else getattr(doc, "bgm", None)
        bg_rel = manifest_data.get("default_bg") if "default_bg" in manifest_data else getattr(doc, "default_bg", None)
        bgm_entry = _check_rel("bgm", "BGM", bgm_rel, required=True)
        if bgm_entry:
            assets.append(bgm_entry)
        bg_entry = _check_rel("bg", "默认背景", bg_rel, required=True)
        if bg_entry:
            assets.append(bg_entry)

        proj_preview_dir = (preview_root / doc.project_id).resolve()
        preview_audio: list[dict[str, Any]] = []
        ready_audio_count = 0
        seen_chars: set[str] = set()
        seen_sprites: set[tuple[str, str]] = set()
        seen_props: set[str] = set()
        seen_sfx: set[str] = set()
        seen_bgs: set[str] = set()

        for s in doc.shots:
            mshot = manifest_shots_by_id.get(s.shot_id, {})
            mode_val = mshot.get("visual_mode") or getattr(s, "visual_mode", "stage_2d")
            mode = str(getattr(mode_val, "value", mode_val) or "stage_2d").lower()
            img_required = mode in {"static", "comfy_t2i"}
            vid_required = mode in {"comfy_i2v", "comfy_lipsync"}
            img_rel = mshot.get("image_path") if "image_path" in mshot and mshot.get("image_path") else s.image
            vid_rel = mshot.get("video_clip") if "video_clip" in mshot else s.video_clip
            bg_ov = mshot.get("background") if "background" in mshot and mshot.get("background") else s.background
            if bg_ov and str(bg_ov) not in seen_bgs:
                seen_bgs.add(str(bg_ov))
                bg_ov_entry = _check_rel("bg", f"{s.shot_id} 背景覆盖", bg_ov, shot_id=s.shot_id, required=True)
                if bg_ov_entry:
                    assets.append(bg_ov_entry)
            img_entry = _check_rel("image", f"{s.shot_id} 画面", img_rel, shot_id=s.shot_id, required=img_required)
            if img_entry:
                assets.append(img_entry)
            vid_entry = _check_rel("video", f"{s.shot_id} 视频片段", vid_rel, shot_id=s.shot_id, required=vid_required)
            if vid_entry:
                assets.append(vid_entry)

            # Collect characters & emotions across main speaker and stage slots
            slot_pairs: list[tuple[str, str]] = [(s.character, s.emotion)]
            if s.stage is not None:
                for slot_obj in (s.stage.left, s.stage.right, s.stage.center):
                    if slot_obj is not None:
                        slot_pairs.append((slot_obj.character, slot_obj.emotion))
            for ck, emo in slot_pairs:
                ck_s = str(ck or "").strip()
                if ck_s and ck_s not in seen_chars:
                    seen_chars.add(ck_s)
                    for mouth in ("closed", "half", "open"):
                        ce = _check_rel(
                            "char",
                            f"立绘 · {ck_s} ({mouth})",
                            f"assets/chars/{ck_s}_{mouth}.png",
                            required=False,
                        )
                        if ce:
                            assets.append(ce)
                emo_s = str(emo or "").strip().lower()
                if ck_s and emo_s and emo_s != "neutral" and (ck_s, emo_s) not in seen_sprites:
                    seen_sprites.add((ck_s, emo_s))
                    se = _check_rel(
                        "sprite",
                        f"表情差分 · {ck_s}/{emo_s}",
                        f"assets/sprites/{ck_s}/{emo_s}_open.png",
                        required=False,
                    )
                    if se:
                        assets.append(se)

            # Props & Q版 (chibi) stickers explicitly referenced in script
            for prop in getattr(s, "props", None) or []:
                p_img = getattr(prop, "image", None)
                if not p_img or str(p_img) in seen_props:
                    continue
                seen_props.add(str(p_img))
                is_chibi = str(getattr(prop, "style", "") or "").lower() == "chibi"
                pe = _check_rel(
                    "chibi" if is_chibi else "prop",
                    f"{'Q版' if is_chibi else '道具'} · {prop.id}",
                    p_img,
                    shot_id=s.shot_id,
                    required=True,
                    prop_id=str(prop.id),
                )
                if pe:
                    assets.append(pe)

            # SFX cues explicitly referenced in script
            for cue in getattr(s, "sfx", None) or []:
                cname = str(getattr(cue, "name", "") or "").strip()
                if not cname or cname in seen_sfx:
                    continue
                seen_sfx.add(cname)
                sfxe = _check_rel(
                    "sfx",
                    f"音效 · {cname}",
                    f"assets/sfx/{cname}.wav",
                    shot_id=s.shot_id,
                    required=True,
                )
                if sfxe:
                    sfxe["sfx_name"] = cname
                    assets.append(sfxe)

            wav_path = (proj_preview_dir / f"{s.shot_id}.wav").resolve()
            wav_exists = preview_root in wav_path.parents and wav_path.is_file()
            dur, sr = _probe_wav_meta(wav_path) if wav_exists else (0.0, 0)
            size_b = wav_path.stat().st_size if wav_exists else 0
            if wav_exists:
                ready_audio_count += 1
            preview_audio.append(
                {
                    "shot_id": s.shot_id,
                    "character": s.character,
                    "exists": wav_exists,
                    "status": "ok" if wav_exists else "missing",
                    "duration_sec": dur,
                    "sample_rate": sr,
                    "size_bytes": size_b,
                }
            )

        dynamic_tracks: list[dict[str, Any]] = []
        for side, fname in (("左槽位 30fps 动态轨", "left_30fps_alpha.webm"), ("右槽位 30fps 动态轨", "right_30fps_alpha.webm")):
            entry = _check_rel(
                "dynamic_track",
                side,
                f"assets/clips_30fps/{doc.project_id}/{fname}",
                required=False,
            )
            if entry:
                dynamic_tracks.append(entry)

        missing_required = [a for a in assets if a["required"] and not a["exists"]]
        return {
            "project_id": doc.project_id,
            "public_root_label": "stage-renderer/public",
            "assets": assets,
            "dynamic_tracks": dynamic_tracks,
            "missing_required": missing_required,
            "missing_count": len(missing_required),
            "ready": len(missing_required) == 0,
            "preview_audio": preview_audio,
            "preview_audio_ready_count": ready_audio_count,
            "total_shots": len(doc.shots),
            "manifest_provider": manifest_data.get("provider"),
            "manifest_exists": bool(manifest_data),
        }

    @app.get("/api/assets/{project_id}")
    async def get_project_assets(project_id: str, script_name: str | None = None) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        target_script = _resolve_script_path(pack_root, default_script_path, script_name)
        doc = load_script(target_script)
        stage_public_dir = repo_root / "stage-renderer" / "public"
        manifest_file = output_root / doc.project_id / "manifest.json"
        return _inspect_stage_assets(doc, stage_public_dir, manifest_file)

    @app.post("/api/assets/{project_id}/sync-preview-audio")
    async def sync_preview_audio_to_manifest(
        project_id: str, req: SyncPreviewAudioRequest
    ) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        target_script = _resolve_script_path(pack_root, default_script_path, req.script_name)
        doc = load_script(target_script)
        proj_preview_dir = (preview_root / doc.project_id).resolve()
        if preview_root not in proj_preview_dir.parents:
            raise HTTPException(status_code=400, detail="Invalid project_id path")

        missing_shots: list[str] = []
        for s in doc.shots:
            wp = (proj_preview_dir / f"{s.shot_id}.wav").resolve()
            if not (preview_root in wp.parents and wp.is_file()):
                missing_shots.append(s.shot_id)
        if missing_shots:
            raise HTTPException(
                status_code=400,
                detail=f"以下镜头缺少定稿试听音频，无法同步到 manifest：{', '.join(missing_shots)}",
            )

        chars_cfg = load_characters(pack_cfg.resolve_characters_path(pack_root))
        out_dir = (output_root / doc.project_id).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_file = (out_dir / "manifest.json").resolve()
        existing_shots: dict[str, dict[str, Any]] = {}
        if manifest_file.is_file():
            try:
                old_raw = json.loads(manifest_file.read_text(encoding="utf-8"))
                if isinstance(old_raw, dict):
                    for os_item in old_raw.get("shots") or []:
                        if isinstance(os_item, dict) and os_item.get("shot_id"):
                            existing_shots[str(os_item["shot_id"])] = os_item
            except Exception:
                existing_shots = {}

        shots_payload: list[dict[str, Any]] = []
        total_audio_sec = 0.0
        for s in doc.shots:
            wp = (proj_preview_dir / f"{s.shot_id}.wav").resolve()
            dur, _sr = _probe_wav_meta(wp)
            total_audio_sec += dur
            envelope = compute_mouth_envelope(wp, fps=30)
            old_s = existing_shots.get(s.shot_id, {})
            char_meta = chars_cfg.characters.get(s.character)
            display_name = char_meta.display_name if char_meta else old_s.get("display_name", s.character)
            shot_entry: dict[str, Any] = {
                **old_s,
                "shot_id": s.shot_id,
                "character": s.character,
                "display_name": display_name,
                "text": s.text,
                "emotion": s.emotion,
                "pause_after": s.pause_after,
                "audio_path": str(wp),
                "cached": True,
                "duration_sec": round(dur, 3),
                "visual_mode": s.visual_mode,
                "image_path": s.image if s.image is not None else old_s.get("image_path"),
                "motion_prompt": s.motion_prompt if s.motion_prompt is not None else old_s.get("motion_prompt"),
                "use_upscale": s.use_upscale,
                "video_clip": s.video_clip if s.video_clip is not None else old_s.get("video_clip"),
                "mouth_envelope_fps": 30,
                "mouth_envelope": envelope,
            }
            if s.stage is not None:
                shot_entry["stage"] = s.stage.model_dump(exclude_none=True)
            shots_payload.append(shot_entry)

        manifest_payload: dict[str, Any] = {
            "project_id": doc.project_id,
            "title": doc.title,
            "provider": "web_preview",
            "aspect_ratio": doc.aspect_ratio,
            "template": getattr(doc, "template", "split_stage_9x16"),
            "bgm": getattr(doc, "bgm", None),
            "default_bg": getattr(doc, "default_bg", None),
            "total_shots": len(shots_payload),
            "generated": 0,
            "cached": len(shots_payload),
            "total_audio_sec": round(total_audio_sec, 3),
            "pending_visual_count": 0,
            "manifest_path": str(manifest_file),
            "shots": shots_payload,
        }
        tmp_manifest = out_dir / ".manifest.json.tmp"
        tmp_manifest.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, manifest_file)
        return {
            "synced": True,
            "project_id": doc.project_id,
            "provider": "web_preview",
            "total_shots": len(shots_payload),
            "total_audio_sec": round(total_audio_sec, 3),
            "manifest_path": str(manifest_file),
        }

    _ALLOWED_STAGE_ASSET_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".wav", ".mp3", ".webm", ".mp4"})
    _MAX_UPLOAD_BYTES = 30 * 1024 * 1024

    def _safe_asset_rel(rel_path: str) -> str:
        clean = _normalize_stage_asset_rel(rel_path, allow_assets_only=True)
        if clean is None:
            raise HTTPException(status_code=400, detail="Invalid asset relative path (must stay under assets/)")
        return clean

    def _bind_asset_to_script(
        target_script: Path,
        category: str,
        shot_id: str | None,
        rel_path: str,
        prop_id: str | None = None,
        sfx_name: str | None = None,
    ) -> dict[str, Any]:
        raw = yaml.safe_load(target_script.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise HTTPException(status_code=400, detail="Invalid script YAML")
        if category == "bgm":
            raw["bgm"] = rel_path
        elif category == "bg":
            raw["default_bg"] = rel_path
        elif category in {"image", "video"}:
            if not shot_id:
                raise HTTPException(status_code=400, detail="shot_id is required for shot asset binding")
            field = "image" if category == "image" else "video_clip"
            matched = False
            for item in raw.get("shots") or []:
                if isinstance(item, dict) and str(item.get("shot_id")) == shot_id:
                    item[field] = rel_path
                    matched = True
                    break
            if not matched:
                raise HTTPException(status_code=404, detail=f"Shot not found: {shot_id}")
        elif category in {"prop", "chibi"}:
            if not shot_id or not prop_id:
                raise HTTPException(status_code=400, detail="shot_id and prop_id are required for prop asset binding")
            matched_shot = None
            for item in raw.get("shots") or []:
                if isinstance(item, dict) and str(item.get("shot_id")) == shot_id:
                    matched_shot = item
                    break
            if matched_shot is None:
                raise HTTPException(status_code=404, detail=f"Shot not found: {shot_id}")
            matched_prop = False
            for prop_item in matched_shot.get("props") or []:
                if isinstance(prop_item, dict) and str(prop_item.get("id")) == prop_id:
                    prop_item["image"] = rel_path
                    matched_prop = True
                    break
            if not matched_prop:
                raise HTTPException(status_code=404, detail=f"Prop not found in shot {shot_id}: {prop_id}")
        elif category == "sfx":
            if not shot_id:
                raise HTTPException(status_code=400, detail="shot_id is required for sfx binding")
            matched_shot = None
            for item in raw.get("shots") or []:
                if isinstance(item, dict) and str(item.get("shot_id")) == shot_id:
                    matched_shot = item
                    break
            if matched_shot is None:
                raise HTTPException(status_code=404, detail=f"Shot not found: {shot_id}")
            new_sfx_name = Path(rel_path).stem.strip()
            if not new_sfx_name:
                raise HTTPException(status_code=400, detail="Invalid sfx asset path")
            sfx_list = matched_shot.get("sfx") or []
            matched_sfx = False
            for cue in sfx_list:
                if not isinstance(cue, dict):
                    continue
                if sfx_name is None or str(cue.get("name")) == sfx_name:
                    cue["name"] = new_sfx_name
                    matched_sfx = True
                    break
            if not matched_sfx:
                raise HTTPException(status_code=404, detail=f"SFX cue not found in shot {shot_id}: {sfx_name}")
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported asset category: {category}")
        validated = ScriptDocument.model_validate(raw)
        tmp_path = target_script.with_suffix(target_script.suffix + ".tmp")
        tmp_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
        os.replace(tmp_path, target_script)
        return validated.model_dump(mode="json")

    @app.get("/api/assets/{project_id}/library")
    async def list_stage_asset_library(project_id: str) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        public_logical = Path(os.path.abspath(str(repo_root / "stage-renderer" / "public")))
        assets_logical = public_logical / "assets"
        files: list[dict[str, Any]] = []
        seen_rel: set[str] = set()
        zone_counts: dict[str, int] = {}
        if assets_logical.is_dir():
            visited_real_dirs: set[str] = set()
            for dirpath, dirnames, filenames in os.walk(assets_logical, topdown=True, followlinks=True):
                try:
                    real_dir = os.path.normcase(os.path.realpath(dirpath))
                except OSError:
                    dirnames[:] = []
                    continue
                if real_dir in visited_real_dirs:
                    dirnames[:] = []
                    continue
                visited_real_dirs.add(real_dir)
                dirnames.sort()
                dir_p = Path(dirpath)
                for fname in sorted(filenames):
                    ext = Path(fname).suffix.lower()
                    if ext not in _ALLOWED_STAGE_ASSET_EXTS:
                        continue
                    logical_p = dir_p / fname
                    try:
                        rel = logical_p.relative_to(public_logical).as_posix()
                    except ValueError:
                        continue
                    if rel in seen_rel:
                        continue
                    resolved = _resolve_stage_asset_path(public_logical, rel, allow_assets_only=True)
                    if resolved is None:
                        continue
                    try:
                        if not resolved.is_file():
                            continue
                        size_b = resolved.stat().st_size
                    except OSError:
                        continue
                    seen_rel.add(rel)
                    z_key, z_label = _classify_asset_zone(rel)
                    zone_counts[z_key] = zone_counts.get(z_key, 0) + 1
                    files.append(
                        {
                            "path": rel,
                            "name": fname,
                            "ext": ext,
                            "size_bytes": size_b,
                            "zone": z_key,
                            "zone_label": z_label,
                        }
                    )
            files.sort(key=lambda x: x["path"])
        zones = [
            {"zone": k, "label": lbl, "count": zone_counts[k]}
            for k, lbl in _ASSET_ZONE_ORDER
            if zone_counts.get(k, 0) > 0
        ]
        return {"project_id": project_id, "files": files, "total": len(files), "zones": zones}

    @app.get("/api/assets/{project_id}/file/{file_path:path}")
    async def get_stage_asset_file(project_id: str, file_path: str) -> FileResponse:
        _validate_safe_segment(project_id, "project_id")
        clean = _safe_asset_rel(file_path)
        public_logical = Path(os.path.abspath(str(repo_root / "stage-renderer" / "public")))
        target = _resolve_stage_asset_path(public_logical, clean, allow_assets_only=True)
        if target is None or not target.is_file():
            raise HTTPException(status_code=404, detail="Stage asset not found")
        if target.suffix.lower() not in _ALLOWED_STAGE_ASSET_EXTS:
            raise HTTPException(status_code=403, detail="Disallowed asset file extension")
        return FileResponse(target)

    @app.post("/api/assets/{project_id}/upload")
    async def upload_stage_asset(project_id: str, req: UploadAssetRequest) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        clean_name = Path(req.filename).name
        if not clean_name or ".." in clean_name or not _SAFE_SEGMENT_RE.match(clean_name):
            raise HTTPException(status_code=400, detail="Invalid upload filename")
        ext = Path(clean_name).suffix.lower()
        if ext not in _ALLOWED_STAGE_ASSET_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported asset extension: {ext}")
        try:
            raw_b64 = req.content_base64.split(",", 1)[1] if "," in req.content_base64 else req.content_base64
            data = base64.b64decode(raw_b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 file content") from exc
        if len(data) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(data) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 30 MB limit")

        public_logical = Path(os.path.abspath(str(repo_root / "stage-renderer" / "public")))
        if req.target_path:
            rel_path = _safe_asset_rel(req.target_path)
        else:
            subdir_map = {
                "bgm": "assets/bgm",
                "bg": "assets/bg",
                "image": "assets/images",
                "video": "assets/videos",
                "char": "assets/chars",
                "sprite": "assets/sprites",
                "prop": "assets/props",
                "chibi": "assets/ganso_chibi",
                "sfx": "assets/sfx",
            }
            subdir = subdir_map.get(req.category, "assets/uploads")
            rel_path = f"{subdir}/{clean_name}"
        dest = _resolve_stage_asset_path(public_logical, rel_path, allow_assets_only=True)
        if dest is None:
            raise HTTPException(status_code=400, detail="Target path escapes public directory")
        if dest.suffix.lower() not in _ALLOWED_STAGE_ASSET_EXTS:
            raise HTTPException(status_code=400, detail=f"Target extension not allowed: {dest.suffix}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
        tmp_dest.write_bytes(data)
        os.replace(tmp_dest, dest)

        script_updated = False
        if req.bind_to_script and (
            req.category in {"bgm", "bg", "image", "video"}
            or (req.category in {"prop", "chibi"} and req.shot_id and req.prop_id)
        ):
            target_script = _resolve_script_path(pack_root, default_script_path, req.script_name)
            _bind_asset_to_script(target_script, req.category, req.shot_id, rel_path, prop_id=req.prop_id)
            script_updated = True
        return {
            "uploaded": True,
            "path": rel_path,
            "size_bytes": len(data),
            "script_updated": script_updated,
        }

    @app.post("/api/assets/{project_id}/bind")
    async def bind_stage_asset(project_id: str, req: BindAssetRequest) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        rel_path = _safe_asset_rel(req.asset_path)
        public_logical = Path(os.path.abspath(str(repo_root / "stage-renderer" / "public")))
        target = _resolve_stage_asset_path(public_logical, rel_path, allow_assets_only=True)
        if target is None or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Asset file not found: {rel_path}")
        target_script = _resolve_script_path(pack_root, default_script_path, req.script_name)
        updated_script = _bind_asset_to_script(
            target_script,
            req.category,
            req.shot_id,
            rel_path,
            prop_id=req.prop_id,
            sfx_name=req.sfx_name,
        )
        return {
            "bound": True,
            "path": rel_path,
            "category": req.category,
            "shot_id": req.shot_id,
            "prop_id": req.prop_id,
            "sfx_name": req.sfx_name,
            "script": updated_script,
        }

    @app.get("/api/audio/{project_id}/{filename}")
    async def get_audio(project_id: str, filename: str) -> FileResponse:
        _validate_safe_segment(project_id, "project_id")
        _validate_safe_segment(filename, "filename")
        target = (preview_root / project_id / filename).resolve()
        if preview_root not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Audio file not found")
        return FileResponse(target, media_type="audio/wav")

    @app.get("/api/video/{project_id}/{filename}")
    async def get_video(project_id: str, filename: str) -> FileResponse:
        _validate_safe_segment(project_id, "project_id")
        _validate_safe_segment(filename, "filename")
        target = (output_root / project_id / filename).resolve()
        if output_root not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Video file not found")
        return FileResponse(target, media_type="video/mp4")

    @app.post("/api/run")
    async def run_episode(req: RunEpisodeRequest) -> dict[str, Any]:
        if req.provider not in _SUPPORTED_WEB_PROVIDERS:
            return _unsupported_provider_response(req.provider)
        target_script = _resolve_script_path(pack_root, default_script_path, req.script_name)
        voice_refs_path = pack_cfg.resolve_voice_refs_path(pack_root)
        try:
            settings = load_settings(resolved_settings_path)
            settings.pipeline.output_dir = str(output_root)
            chars_cfg = load_characters(pack_cfg.resolve_characters_path(pack_root))
            doc = load_script(target_script)
            provider = _get_provider(req.provider, settings, voice_refs_path)
            runner = PipelineRunner(
                settings=settings,
                characters=chars_cfg,
                provider=provider,
                base_dir=repo_root,
                pack_dir=pack_root,
            )
            summary = await runner.run_document(doc)
        except Exception as exc:
            err_body = _format_tts_error(req.provider, exc)
            return JSONResponse(status_code=502, content=err_body)
        return {
            "project_id": summary.project_id,
            "title": summary.title,
            "provider": summary.provider,
            "total_shots": summary.total_shots,
            "generated": summary.generated,
            "cached": summary.cached,
            "total_audio_sec": round(summary.total_audio_sec, 3),
            "manifest_path": Path(summary.manifest_path).name,
        }

    @app.post("/api/run/async")
    async def run_episode_async(req: RunEpisodeRequest) -> dict[str, Any]:
        if req.provider not in _SUPPORTED_WEB_PROVIDERS:
            return _unsupported_provider_response(req.provider)
        target_script = _resolve_script_path(pack_root, default_script_path, req.script_name)
        doc = load_script(target_script)
        job = jobs.create_job("run_episode", stage="准备合成", detail=f"0/{len(doc.shots)} 句")

        async def _worker() -> None:
            try:
                jobs.update_job(job.job_id, status="running", progress=0.0, stage="合成音频", detail=f"0/{len(doc.shots)} 句")
                voice_refs_path = pack_cfg.resolve_voice_refs_path(pack_root)
                voice_refs = _load_voice_refs_safe(voice_refs_path)
                char_refs = voice_refs.get("characters") or {}

                settings = load_settings(resolved_settings_path)
                settings.pipeline.output_dir = str(output_root)
                chars_cfg = load_characters(pack_cfg.resolve_characters_path(pack_root))
                provider = _get_provider(req.provider, settings, voice_refs_path)
                runner = PipelineRunner(
                    settings=settings,
                    characters=chars_cfg,
                    provider=provider,
                    base_dir=repo_root,
                    pack_dir=pack_root,
                )

                def _on_shot_done(done: int, total: int, art: ShotArtifact) -> None:
                    c_ref = char_refs.get(art.character) or {}
                    prof = str(c_ref.get("model_profile") or req.provider)
                    pct = round((done / max(1, total)) * 100.0, 1)
                    tag = "CACHE" if art.cached else "GEN"
                    detail = f"{done}/{total} 句 · {art.shot_id} {art.character} ({prof})"
                    jobs.append_log(job.job_id, f"[{tag}] {detail} -> {art.duration_sec:.2f}s")
                    jobs.update_job(job.job_id, progress=pct, stage="合成音频", detail=detail)

                summary = await runner.run_document(doc, on_shot_done=_on_shot_done)
                jobs.update_job(
                    job.job_id,
                    status="succeeded",
                    progress=100.0,
                    stage="已完成",
                    detail=f"{summary.total_shots}/{summary.total_shots} 句 · 总长 {summary.total_audio_sec:.2f}s",
                    result={
                        "project_id": summary.project_id,
                        "total_shots": summary.total_shots,
                        "generated": summary.generated,
                        "cached": summary.cached,
                        "total_audio_sec": round(summary.total_audio_sec, 3),
                        "manifest_path": Path(summary.manifest_path).name,
                    },
                )
            except Exception as exc:
                err_body = _format_tts_error(req.provider, exc)
                jobs.append_log(job.job_id, f"ERROR: {err_body['reason']}")
                if err_body["hint"]:
                    jobs.append_log(job.job_id, f"建议：{err_body['hint']}")
                jobs.update_job(
                    job.job_id,
                    status="failed",
                    stage="合成失败",
                    detail=err_body["reason"],
                    error=err_body["detail"],
                )

        _spawn_bg(_worker())
        return {"job_id": job.job_id, "status": job.status}

    @app.post("/api/render/preview")
    async def render_preview(req: RenderPreviewRequest) -> dict[str, Any]:
        if app.state.heavy_job_lock.locked():
            raise HTTPException(status_code=409, detail="已有渲染或导出任务正在运行，请稍候再试")
        target_script = _resolve_script_path(pack_root, default_script_path, req.script_name)
        doc = load_script(target_script)
        job = jobs.create_job("render_preview", stage="校验渲染条件", detail=doc.project_id)

        async def _worker() -> None:
            async with app.state.heavy_job_lock:
                try:
                    jobs.update_job(job.job_id, status="running", progress=5.0, stage="校验渲染条件", detail=doc.project_id)
                    manifest_file = output_root / doc.project_id / "manifest.json"
                    if not manifest_file.is_file():
                        msg = "请先点击「一键运行全集」生成 manifest.json 后再渲染预览视频"
                        jobs.append_log(job.job_id, msg)
                        jobs.update_job(job.job_id, status="failed", stage="缺少 manifest", detail=msg, error=msg)
                        return

                    stage_dir = repo_root / "stage-renderer"
                    node_modules = stage_dir / "node_modules"
                    if command_runner is None and not node_modules.is_dir():
                        msg = "未检测到 stage-renderer/node_modules，请先在该目录执行 npm install"
                        jobs.append_log(job.job_id, msg)
                        jobs.update_job(job.job_id, status="failed", stage="缺少 Remotion 依赖", detail=msg, error=msg)
                        return

                    if command_runner is None:
                        asset_report = _inspect_stage_assets(doc, stage_dir / "public", manifest_file)
                        if not asset_report["ready"]:
                            missing_lines = [
                                f"- {item['label']}: {item['path']}" for item in asset_report["missing_required"]
                            ]
                            msg = f"缺素材 {asset_report['missing_count']} 项，已阻止渲染（不使用占位素材）"
                            jobs.append_log(job.job_id, msg)
                            for line in missing_lines:
                                jobs.append_log(job.job_id, line)
                            jobs.update_job(
                                job.job_id,
                                status="failed",
                                stage="缺素材",
                                detail=msg,
                                error="\n".join([msg, *missing_lines]),
                            )
                            return

                    out_mp4 = output_root / doc.project_id / f"{doc.project_id}_preview.mp4"
                    out_mp4.parent.mkdir(parents=True, exist_ok=True)
                    render_script = stage_dir / "scripts" / "render_manifest.mjs"
                    cmd = ["node", str(render_script), "--manifest", str(manifest_file), "--out", str(out_mp4)]
                    jobs.update_job(job.job_id, progress=10.0, stage="准备素材", detail="启动 Remotion 渲染器")
                    jobs.append_log(job.job_id, f"$ {' '.join(cmd)}")

                    def on_line(line: str) -> None:
                        jobs.append_log(job.job_id, line)
                        pct, stg, det = parse_remotion_progress(line)
                        if pct is not None:
                            jobs.update_job(job.job_id, progress=pct, stage=stg, detail=det)

                    rc = await runner_exec(cmd, stage_dir, on_line)
                    if rc != 0:
                        msg = f"Remotion 渲染失败 (exit={rc})"
                        jobs.update_job(job.job_id, status="failed", stage="渲染失败", detail=msg, error=msg)
                        return

                    video_url = f"/api/video/{doc.project_id}/{out_mp4.name}" if out_mp4.is_file() else None
                    jobs.update_job(
                        job.job_id,
                        status="succeeded",
                        progress=100.0,
                        stage="预览渲染完成",
                        detail=out_mp4.name,
                        result={"output_mp4": str(out_mp4), "video_url": video_url},
                    )
                except Exception as exc:
                    jobs.append_log(job.job_id, f"ERROR: {exc}")
                    jobs.update_job(job.job_id, status="failed", stage="渲染异常", detail=str(exc), error=str(exc))

        _spawn_bg(_worker())
        return {"job_id": job.job_id, "status": job.status}

    @app.post("/api/export/resolve")
    async def export_resolve(req: ExportResolveRequest) -> dict[str, Any]:
        if app.state.heavy_job_lock.locked():
            raise HTTPException(status_code=409, detail="已有渲染或导出任务正在运行，请稍候再试")
        target_script = _resolve_script_path(pack_root, default_script_path, req.script_name)
        doc = load_script(target_script)
        job = jobs.create_job("export_resolve", stage="校验 manifest", detail=doc.project_id)

        async def _worker() -> None:
            async with app.state.heavy_job_lock:
                try:
                    jobs.update_job(job.job_id, status="running", progress=20.0, stage="校验 manifest", detail=doc.project_id)
                    manifest_file = output_root / doc.project_id / "manifest.json"
                    if not manifest_file.is_file():
                        msg = "请先点击「一键运行全集」生成 manifest.json 后再导出达芬奇工程包"
                        jobs.append_log(job.job_id, msg)
                        jobs.update_job(job.job_id, status="failed", stage="缺少 manifest", detail=msg, error=msg)
                        return

                    bundle_dir = output_root / doc.project_id / "edit_bundle"
                    stage_dir = repo_root / "stage-renderer"
                    export_script = stage_dir / "scripts" / "export_edit_bundle.py"
                    import_script = stage_dir / "scripts" / "import_to_resolve.py"

                    jobs.update_job(job.job_id, progress=50.0, stage="导出 edit_bundle", detail=f"{doc.project_id}/edit_bundle")
                    exp_cmd = [sys.executable, str(export_script), "--manifest", str(manifest_file)]
                    jobs.append_log(job.job_id, f"$ {' '.join(exp_cmd)}")
                    exp_lines: list[str] = []

                    def on_exp_line(line: str) -> None:
                        exp_lines.append(line)
                        jobs.append_log(job.job_id, line)

                    rc = await runner_exec(exp_cmd, repo_root, on_exp_line)
                    if rc != 0:
                        msg = f"export_edit_bundle 失败 (exit={rc})"
                        jobs.update_job(job.job_id, status="failed", stage="导出失败", detail=msg, error=msg)
                        return

                    if not req.auto_import:
                        jobs.update_job(
                            job.job_id,
                            status="succeeded",
                            progress=100.0,
                            stage="edit_bundle 导出完成",
                            detail=str(bundle_dir.name),
                            result={"bundle_dir": str(bundle_dir), "resolve_imported": False},
                        )
                        return

                    jobs.update_job(job.job_id, progress=75.0, stage="连接 DaVinci Resolve", detail="尝试导入多轨时间线")
                    imp_cmd = [sys.executable, str(import_script), "--bundle", str(bundle_dir)]
                    jobs.append_log(job.job_id, f"$ {' '.join(imp_cmd)}")
                    imp_lines: list[str] = []

                    def on_imp_line(line: str) -> None:
                        imp_lines.append(line)
                        jobs.append_log(job.job_id, line)

                    rc_imp = await runner_exec(imp_cmd, repo_root, on_imp_line)
                    joined = "\n".join(imp_lines).lower()
                    if rc_imp != 0:
                        if any(
                            k in joined
                            for k in (
                                "not running",
                                "未启动",
                                "cannot connect",
                                "resolve not found",
                                "unavailable",
                                "blocked",
                            )
                        ):
                            msg = "edit_bundle 已生成，请打开 DaVinci Resolve 后再次点击一键导入"
                            jobs.append_log(job.job_id, msg)
                            jobs.update_job(
                                job.job_id,
                                status="succeeded",
                                progress=100.0,
                                stage="等待打开 DaVinci Resolve",
                                detail=msg,
                                result={"bundle_dir": str(bundle_dir), "resolve_imported": False},
                            )
                            return
                        msg = f"import_to_resolve 失败 (exit={rc_imp})"
                        jobs.update_job(job.job_id, status="failed", stage="导入失败", detail=msg, error=msg)
                        return

                    jobs.update_job(
                        job.job_id,
                        status="succeeded",
                        progress=100.0,
                        stage="多轨铺轨与缩放校准",
                        detail="已导入 DaVinci Resolve 时间线",
                        result={"bundle_dir": str(bundle_dir), "resolve_imported": True},
                    )
                except Exception as exc:
                    jobs.append_log(job.job_id, f"ERROR: {exc}")
                    jobs.update_job(job.job_id, status="failed", stage="导出异常", detail=str(exc), error=str(exc))

        _spawn_bg(_worker())
        return {"job_id": job.job_id, "status": job.status}

    @app.get("/api/comfyui/status")
    async def get_comfyui_status() -> dict[str, Any]:
        client = _get_comfyui_client()
        stats = await asyncio.to_thread(client.get_system_stats, 2.0)
        checkpoints: list[str] = []
        if stats.get("online"):
            checkpoints = await asyncio.to_thread(client.list_checkpoints, 3.0)
        return {
            "online": bool(stats.get("online")),
            "base_url": stats.get("base_url"),
            "gpu": stats.get("gpu"),
            "checkpoints": checkpoints,
            "modes": ["t2i", "i2i", "t2v", "i2v"],
            "image_engines": ["sdxl", "noobai_vpred", "anima"],
        }

    @app.get("/api/comfyui/jobs")
    async def list_comfyui_jobs() -> dict[str, Any]:
        items = sorted(
            app.state.comfyui_jobs.values(),
            key=lambda j: j.get("created_at_ts", 0.0),
            reverse=True,
        )
        return {"jobs": [_serialize_comfy_job(j) for j in items[:50]], "total": len(items)}

    @app.get("/api/comfyui/jobs/{job_id}")
    async def get_comfyui_job(job_id: str) -> dict[str, Any]:
        rec = app.state.comfyui_jobs.get(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"ComfyUI job not found: {job_id}")
        return _serialize_comfy_job(rec)

    @app.post("/api/comfyui/generate")
    async def generate_comfyui_media(req: ComfyUIGenerateRequest) -> Any:
        _validate_safe_segment(req.project_id, "project_id")
        if req.shot_id:
            _validate_safe_segment(req.shot_id, "shot_id")
        prompt_text = req.prompt.strip()
        if not prompt_text:
            raise HTTPException(status_code=400, detail="prompt 不能为空")
        if app.state.comfyui_job_lock.locked():
            reason = "已有 AI 生图/视频任务正在运行，请稍候完成后再提交，避免 8GB 显存溢出。"
            hint = "可在「最近任务队列」中查看当前任务进度，完成后再次提交。"
            return JSONResponse(
                status_code=409,
                content={
                    "detail": f"{reason}\n建议：{hint}",
                    "reason": reason,
                    "hint": hint,
                    "code": "comfyui_busy",
                },
            )

        is_video_mode = req.mode in ("t2v", "i2v")
        if is_video_mode and req.turbo_steps not in (0, 4, 8):
            raise HTTPException(status_code=400, detail="turbo_steps 仅支持 4、8 或 0（关闭 Turbo）")

        public_logical = Path(os.path.abspath(str(repo_root / "stage-renderer" / "public")))
        first_frame_local: Path | None = None
        last_frame_local: Path | None = None
        if req.mode == "i2i" and not req.first_frame_asset:
            raise HTTPException(status_code=400, detail="I2I 模式必须选择参考图（first_frame_asset）")
        if not req.mode == "t2v":
            if req.first_frame_asset:
                rel_ff = _safe_asset_rel(req.first_frame_asset)
                resolved_ff = _resolve_stage_asset_path(public_logical, rel_ff, allow_assets_only=True)
                if resolved_ff is None or not resolved_ff.is_file():
                    raise HTTPException(status_code=404, detail=f"参考图不存在：{rel_ff}")
                first_frame_local = resolved_ff
            if req.last_frame_asset:
                rel_lf = _safe_asset_rel(req.last_frame_asset)
                resolved_lf = _resolve_stage_asset_path(public_logical, rel_lf, allow_assets_only=True)
                if resolved_lf is None or not resolved_lf.is_file():
                    raise HTTPException(status_code=404, detail=f"尾帧图不存在：{rel_lf}")
                last_frame_local = resolved_lf

        client = _get_comfyui_client()
        stats = await asyncio.to_thread(client.get_system_stats, 2.0)
        if not stats.get("online"):
            reason = f"本地 ComfyUI 服务（{stats.get('base_url')}）未启动，未生成任何占位文件。"
            hint = "请先启动本机 ComfyUI（默认监听 127.0.0.1:8188），待顶栏 ComfyUI 亮绿灯后重试。未启动不影响 2D 舞台与配音。"
            return JSONResponse(
                status_code=503,
                content={
                    "detail": f"{reason}\n建议：{hint}",
                    "reason": reason,
                    "hint": hint,
                    "code": "comfyui_offline",
                },
            )

        selected_ckpt = (req.checkpoint or "").strip() or None
        if req.mode in ("t2i", "i2i"):
            if req.image_engine == "anima":
                selected_ckpt = None
            else:
                ckpts = await asyncio.to_thread(client.list_checkpoints, 3.0)
                if not selected_ckpt:
                    if not ckpts:
                        reason = "ComfyUI 中未检测到可用 SDXL 底模（checkpoints/ 为空）。"
                        hint = "请将 SDXL 单文件底模（如 Illustrious-XL-v0.1.safetensors 或 NoobAI-XL-Vpred-v1.0.safetensors）放入 ComfyUI models/checkpoints/ 后刷新。"
                        return JSONResponse(
                            status_code=400,
                            content={
                                "detail": f"{reason}\n建议：{hint}",
                                "reason": reason,
                                "hint": hint,
                                "code": "checkpoint_missing",
                            },
                        )
                    if req.image_engine == "noobai_vpred":
                        vpred_match = next(
                            (c for c in ckpts if "vpred" in c.lower() or "noob" in c.lower()),
                            None,
                        )
                        selected_ckpt = vpred_match or ckpts[0]
                    else:
                        selected_ckpt = ckpts[0]

        import uuid as _uuid

        job_id = f"cui_{_uuid.uuid4().hex[:10]}"
        now_ts = time.time()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_id = _uuid.uuid4().hex[:6]
        shot_tag = f"_{req.shot_id}" if req.shot_id else ""
        rec: dict[str, Any] = {
            "job_id": job_id,
            "mode": req.mode,
            "project_id": req.project_id,
            "shot_id": req.shot_id,
            "prompt": prompt_text,
            "checkpoint": selected_ckpt,
            "status": "queued",
            "progress": 5,
            "progress_pct": None,
            "progress_value": None,
            "progress_max": None,
            "current_node": None,
            "stage": "排队中",
            "stage_label": "排队中",
            "prompt_id": None,
            "result_asset_path": None,
            "result_url": None,
            "media_type": "video" if is_video_mode else "image",
            "image_engine": req.image_engine if not is_video_mode else None,
            "error": None,
            "reason": None,
            "hint": None,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "created_at_ts": now_ts,
            "finished_at_ts": None,
        }
        if app.state.comfyui_job_lock.locked():
            reason = "已有 AI 生图/视频任务正在运行，请稍候完成后再提交，避免 8GB 显存溢出。"
            hint = "可在「最近任务队列」中查看当前任务进度，完成后再次提交。"
            return JSONResponse(
                status_code=409,
                content={
                    "detail": f"{reason}\n建议：{hint}",
                    "reason": reason,
                    "hint": hint,
                    "code": "comfyui_busy",
                },
            )
        await app.state.comfyui_job_lock.acquire()

        app.state.comfyui_jobs[job_id] = rec
        _prune_comfyui_jobs(max_items=100)

        async def _comfy_worker() -> None:
            ws_stop = asyncio.Event()
            ws_ready = asyncio.Event()
            ws_task: asyncio.Task[bool] | None = None
            ws_error_msg: list[str] = []
            try:
                rec["status"] = "running"
                rec["progress"] = 12
                rec["progress_pct"] = None
                uploaded_first: str | None = None
                uploaded_last: str | None = None
                if first_frame_local is not None:
                    rec["stage"] = "上传参考图"
                    rec["stage_label"] = "上传参考图"
                    uploaded_first = await asyncio.to_thread(client.upload_image, first_frame_local)
                if last_frame_local is not None:
                    rec["stage"] = "上传尾帧"
                    rec["stage_label"] = "上传尾帧"
                    uploaded_last = await asyncio.to_thread(client.upload_image, last_frame_local)

                rec["stage"] = "构建 API 工作流"
                rec["stage_label"] = "构建工作流"
                rec["progress"] = 20
                if req.mode == "t2i":
                    if req.image_engine == "anima":
                        wf = build_anima_t2i_workflow(
                            prompt=prompt_text,
                            negative_prompt=req.negative_prompt,
                            width=req.width,
                            height=req.height,
                            steps=req.steps,
                            cfg=req.cfg,
                            seed=req.seed,
                            enable_turbo=req.enable_turbo,
                            enable_upscale=req.enable_upscale,
                        )
                    elif req.image_engine == "noobai_vpred":
                        wf = build_sdxl_t2i_workflow(
                            prompt=prompt_text,
                            checkpoint=str(selected_ckpt),
                            negative_prompt=req.negative_prompt,
                            width=req.width,
                            height=req.height,
                            steps=req.steps,
                            cfg=req.cfg,
                            sampler_name="euler",
                            scheduler="sgm_uniform",
                            seed=req.seed,
                            v_prediction=True,
                            enable_upscale=req.enable_upscale,
                        )
                    else:
                        wf = build_sdxl_t2i_workflow(
                            prompt=prompt_text,
                            checkpoint=str(selected_ckpt),
                            negative_prompt=req.negative_prompt,
                            width=req.width,
                            height=req.height,
                            steps=req.steps,
                            cfg=req.cfg,
                            seed=req.seed,
                            enable_upscale=req.enable_upscale,
                        )
                elif req.mode == "i2i":
                    if req.image_engine == "anima":
                        wf = build_anima_i2i_workflow(
                            prompt=prompt_text,
                            image_name=str(uploaded_first),
                            negative_prompt=req.negative_prompt,
                            width=req.width,
                            height=req.height,
                            steps=req.steps,
                            cfg=req.cfg,
                            denoise=req.denoise,
                            seed=req.seed,
                            enable_turbo=req.enable_turbo,
                            enable_upscale=req.enable_upscale,
                        )
                    elif req.image_engine == "noobai_vpred":
                        wf = build_sdxl_i2i_workflow(
                            prompt=prompt_text,
                            checkpoint=str(selected_ckpt),
                            image_name=str(uploaded_first),
                            negative_prompt=req.negative_prompt,
                            width=req.width,
                            height=req.height,
                            steps=req.steps,
                            cfg=req.cfg,
                            denoise=req.denoise,
                            sampler_name="euler",
                            scheduler="sgm_uniform",
                            seed=req.seed,
                            v_prediction=True,
                            enable_upscale=req.enable_upscale,
                        )
                    else:
                        wf = build_sdxl_i2i_workflow(
                            prompt=prompt_text,
                            checkpoint=str(selected_ckpt),
                            image_name=str(uploaded_first),
                            negative_prompt=req.negative_prompt,
                            width=req.width,
                            height=req.height,
                            steps=req.steps,
                            cfg=req.cfg,
                            denoise=req.denoise,
                            seed=req.seed,
                            enable_upscale=req.enable_upscale,
                        )
                elif req.mode == "t2v":
                    wf = build_minimax_h3_t2v_workflow(
                        prompt=prompt_text,
                        width=req.width,
                        height=req.height,
                        duration_sec=req.duration_sec,
                        turbo_mode=(req.turbo_steps in (4, 8)),
                        turbo_steps=req.turbo_steps,
                        enable_upscale=req.enable_upscale,
                        seed=req.seed,
                    )
                else:
                    wf = build_minimax_h3_i2v_workflow(
                        prompt=prompt_text,
                        first_frame_name=uploaded_first,
                        last_frame_name=uploaded_last,
                        width=req.width,
                        height=req.height,
                        duration_sec=req.duration_sec,
                        turbo_mode=(req.turbo_steps in (4, 8)),
                        turbo_steps=req.turbo_steps,
                        enable_upscale=req.enable_upscale,
                        seed=req.seed,
                    )

                rec["stage"] = "排队中"
                rec["stage_label"] = "排队中"
                rec["progress"] = 25
                client_id = _uuid.uuid4().hex
                node_types = {str(nid): str(node.get("class_type") or "") for nid, node in wf.items() if isinstance(node, dict)}
                ws_seen_event = False
                prompt_id_ref: list[str] = []

                def _on_ws_event(ev: dict[str, Any]) -> None:
                    nonlocal ws_seen_event
                    ws_seen_event = True
                    etype = ev.get("event")
                    if etype == "executing":
                        if ev.get("done"):
                            rec["stage_label"] = "拉取结果"
                            rec["stage"] = "拉取结果"
                            rec["progress_pct"] = 95
                            rec["progress"] = 95
                            return
                        nt = ev.get("node_type") or ev.get("node")
                        rec["current_node"] = nt
                        lbl = _map_comfy_node_stage(nt)
                        rec["stage_label"] = lbl
                        rec["stage"] = lbl
                        if lbl in ("加载模型中", "2x 动漫超分中"):
                            rec["progress_pct"] = None
                            rec["progress_value"] = None
                            rec["progress_max"] = None
                    elif etype in ("progress", "progress_state"):
                        val = ev.get("value")
                        mx = ev.get("max")
                        pct = ev.get("progress_pct")
                        if ev.get("node_type"):
                            rec["current_node"] = ev["node_type"]
                        rec["progress_value"] = val
                        rec["progress_max"] = mx
                        rec["progress_pct"] = pct
                        if pct is not None:
                            rec["progress"] = max(30, min(92, int(pct)))
                        if mx:
                            lbl = f"采样中 {val}/{mx} 步"
                            rec["stage_label"] = lbl
                            rec["stage"] = lbl
                    elif etype == "execution_error":
                        msg = str(ev.get("message") or "ComfyUI 执行出错")
                        rec["current_node"] = ev.get("node_type") or ev.get("node")
                        ws_error_msg.append(msg)

                ws_base_url = str(getattr(client, "base_url", "") or "")
                if ws_base_url.startswith(("http://", "https://", "ws://", "wss://")):
                    ws_task = asyncio.create_task(
                        watch_prompt_ws(
                            ws_base_url,
                            client_id,
                            prompt_id_ref,
                            node_types,
                            _on_ws_event,
                            ws_stop,
                            ready_event=ws_ready,
                        )
                    )
                    try:
                        await asyncio.wait_for(ws_ready.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        pass

                try:
                    prompt_id = await asyncio.to_thread(client.queue_prompt, wf, client_id=client_id)
                except TypeError:
                    prompt_id = await asyncio.to_thread(client.queue_prompt, wf)
                prompt_id_ref.append(str(prompt_id))
                rec["prompt_id"] = prompt_id

                max_wait = 900.0 if is_video_mode else 180.0
                poll_interval = 1.5 if is_video_mode else 0.6
                deadline = time.monotonic() + max_wait
                history_entry: dict[str, Any] | None = None
                step_i = 0
                while time.monotonic() < deadline:
                    if ws_error_msg:
                        raise ComfyUIError(
                            "ComfyUI 推理执行失败",
                            reason=ws_error_msg[0],
                            hint="请查看 ComfyUI 控制台报错日志（如显存不足、缺少模型或节点参数不匹配）。",
                            code="comfyui_exec_error",
                        )
                    history_entry = await asyncio.to_thread(client.poll_history, prompt_id)
                    if history_entry is not None:
                        status_obj = history_entry.get("status") or {}
                        if isinstance(status_obj, dict) and status_obj.get("status_str") == "error":
                            raise ComfyUIError(
                                "ComfyUI 推理执行失败",
                                reason=str(status_obj.get("messages") or "ComfyUI 返回 status_str=error"),
                                hint="请查看 ComfyUI 控制台报错日志（如显存不足、缺少模型或节点参数不匹配）。",
                                code="comfyui_exec_error",
                            )
                        if find_output_media(history_entry):
                            break
                        if isinstance(status_obj, dict) and (
                            status_obj.get("status_str") == "success" or status_obj.get("completed") is True
                        ):
                            raise ComfyUIError(
                                "ComfyUI 工作流未返回可下载媒体文件",
                                reason=(
                                    f"prompt_id={prompt_id} 已完成（status_str={status_obj.get('status_str')}, "
                                    f"completed={status_obj.get('completed')}），但 outputs 中未找到图片或视频文件。"
                                ),
                                hint="请检查 ComfyUI 工作流末尾是否包含 SaveImage / SaveVideo 节点，以及控制台是否有静默跳过。",
                                code="comfyui_empty_output",
                            )
                    if not ws_seen_event and hasattr(client, "get_queue"):
                        try:
                            q = await asyncio.to_thread(client.get_queue)
                            running_ids = {str(x[1]) for x in (q.get("queue_running") or []) if isinstance(x, (list, tuple)) and len(x) > 1}
                            if prompt_id in running_ids:
                                rec["stage"] = "推理中（轮询）"
                                rec["stage_label"] = "推理中"
                            else:
                                rec["stage"] = "排队中"
                                rec["stage_label"] = "排队中"
                        except Exception:
                            pass
                    step_i += 1
                    if rec["progress_pct"] is None:
                        rec["progress"] = min(88, 30 + step_i * 2)
                    await asyncio.sleep(poll_interval)
                else:
                    raise ComfyUIError(
                        "等待 ComfyUI 输出超时",
                        reason=f"在 {int(max_wait)} 秒内未收到 prompt_id={prompt_id} 的输出文件。",
                        hint="请检查 ComfyUI 队列状态与显存占用，稍后刷新重试。",
                        code="comfyui_timeout",
                    )

                media_list = find_output_media(history_entry or {})
                if is_video_mode:
                    picked = next((m for m in media_list if m["media_key"] in ("videos", "gifs")), media_list[0])
                else:
                    picked = next((m for m in media_list if m["media_key"] == "images"), media_list[0])

                raw_ext = Path(picked["filename"]).suffix.lower()
                allowed_img = {".png", ".jpg", ".jpeg", ".webp"}
                allowed_vid = {".mp4", ".webm"}
                if is_video_mode:
                    ext = raw_ext if raw_ext in allowed_vid else ".mp4"
                    subdir = "assets/videos"
                else:
                    ext = raw_ext if raw_ext in allowed_img else ".png"
                    subdir = "assets/images"

                out_name = f"{req.mode}{shot_tag}_{stamp}_{short_id}{ext}"
                rel_out = f"{subdir}/{out_name}"
                dest_path = _resolve_stage_asset_path(public_logical, rel_out, allow_assets_only=True)
                if dest_path is None:
                    raise ComfyUIError(
                        "产物目标路径校验失败",
                        reason=f"拒绝写入不安全路径：{rel_out}",
                        hint="请检查 project_id 与 shot_id 命名。",
                        code="unsafe_output_path",
                    )

                rec["stage"] = "拉取结果"
                rec["stage_label"] = "拉取结果"
                rec["progress"] = 95
                rec["progress_pct"] = 95
                await asyncio.to_thread(
                    client.download_output,
                    picked["filename"],
                    subfolder=picked["subfolder"],
                    output_type=picked["type"],
                    dest_path=dest_path,
                )

                rec["result_asset_path"] = rel_out
                rec["result_url"] = f"/api/assets/{req.project_id}/file/{rel_out}"
                rec["media_type"] = "video" if ext in allowed_vid else "image"
                rec["size_bytes"] = dest_path.stat().st_size if dest_path.is_file() else 0
                rec["progress"] = 100
                rec["progress_pct"] = 100
                rec["stage"] = "已完成"
                rec["stage_label"] = "已完成"
                rec["finished_at_ts"] = time.time()
                final_status = "succeeded"
            except ComfyUIError as exc:
                rec["stage"] = "生成失败"
                rec["stage_label"] = "生成失败"
                rec["finished_at_ts"] = time.time()
                rec["error"] = f"{exc.reason}\n建议：{exc.hint}" if exc.hint else exc.reason
                rec["reason"] = exc.reason
                rec["hint"] = exc.hint
                final_status = "failed"
            except Exception as exc:
                rec["stage"] = "生成异常"
                rec["stage_label"] = "生成失败"
                rec["finished_at_ts"] = time.time()
                rec["error"] = str(exc)
                rec["reason"] = str(exc)
                rec["hint"] = "请检查 ComfyUI 服务状态与后端日志。"
                final_status = "failed"
            else:
                final_status = "succeeded"
            finally:
                ws_stop.set()
                if ws_task is not None:
                    try:
                        await asyncio.wait_for(ws_task, timeout=1.5)
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        ws_task.cancel()
                    except Exception:
                        pass
                if app.state.comfyui_job_lock.locked():
                    app.state.comfyui_job_lock.release()
                # Publish terminal status AFTER lock release so callers seeing done can immediately submit next job
                rec["status"] = final_status

        try:
            _spawn_bg(_comfy_worker())
        except Exception:
            if app.state.comfyui_job_lock.locked():
                app.state.comfyui_job_lock.release()
            raise
        return {
            "job_id": job_id,
            "status": rec["status"],
            "mode": req.mode,
            "project_id": req.project_id,
            "shot_id": req.shot_id,
        }

    return app
