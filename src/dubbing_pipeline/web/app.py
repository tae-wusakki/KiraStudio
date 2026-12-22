from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
import time
import wave
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, ValidationError

from dubbing_pipeline.packs import load_pack
from dubbing_pipeline.parser import ScriptDocument, load_characters, load_script, load_settings
from dubbing_pipeline.pipeline.runner import PipelineRunner, ShotArtifact, create_tts_provider
from dubbing_pipeline.providers import TTSRequest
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
    provider: str = Field(default="mock")
    text: str = Field(..., min_length=1)
    tts_text: str | None = Field(default=None)
    character: str = Field(..., min_length=1)
    emotion: str = Field(default="neutral")
    lang: str | None = Field(default=None)
    speed: float = Field(default=1.0, gt=0.25, le=2.5)
    model_profile: str | None = Field(default=None)
    temperature: float | None = Field(default=None, ge=0.1, le=1.5)
    top_k: int | None = Field(default=None, ge=1, le=50)
    top_p: float | None = Field(default=None, ge=0.1, le=1.0)
    project_id: str = Field(default="demo_sample")


class VoiceProfileUpdateRequest(BaseModel):
    model_profile: str = Field(..., min_length=1)


class RunEpisodeRequest(BaseModel):
    script_name: str | None = None
    provider: str = Field(default="mock")


class RenderPreviewRequest(BaseModel):
    script_name: str | None = None


class ExportResolveRequest(BaseModel):
    script_name: str | None = None
    auto_import: bool = Field(default=False)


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


def create_app(
    pack_dir: str | Path = "packs/demo_sample",
    script_path: str | Path | None = None,
    settings_path: str | Path | None = None,
    base_dir: str | Path | None = None,
    command_runner: CommandRunner | None = None,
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

    def _spawn_bg(coro: Awaitable[None]) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        app.state.bg_tasks.add(task)
        task.add_done_callback(app.state.bg_tasks.discard)
        return task

    def _get_provider(provider_name: str, settings: Any, voice_refs_path: Path) -> Any:
        mtime_ns = voice_refs_path.stat().st_mtime_ns if voice_refs_path.is_file() else 0
        key = (provider_name, str(voice_refs_path.resolve()), mtime_ns)
        cached = app.state.provider_cache.get(key)
        if cached is not None:
            return cached
        prov = create_tts_provider(provider_name, settings, voice_refs_path=voice_refs_path)
        app.state.provider_cache[key] = prov
        return prov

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
            "providers": ["mock", "gpt_sovits"],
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
        if req.provider not in {"mock", "gpt_sovits"}:
            raise HTTPException(status_code=400, detail=f"Unsupported provider: {req.provider}")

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
            effective_profile if (char_ref or override_profile) else ("mock" if req.provider == "mock" else "default")
        )
        passthrough_auto = bool(req.lang and req.lang.strip().lower() == "auto")
        resolved_lang = detect_text_lang(
            used_text,
            explicit_lang=req.lang,
            default_lang=str(char_ref.get("text_lang") or voice_refs.get("default_text_lang") or "zh"),
            passthrough_auto=passthrough_auto,
        )

        extra_params: dict[str, Any] = {}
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
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        elapsed = round(time.perf_counter() - t0, 3)

        out_dir = (preview_root / req.project_id).resolve()
        if preview_root not in out_dir.parents:
            raise HTTPException(status_code=400, detail="Invalid project_id path")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_wav = (out_dir / f"{shot_id}.wav").resolve()
        if preview_root not in out_wav.parents:
            raise HTTPException(status_code=400, detail="Invalid output audio path")
        out_wav.write_bytes(res.audio_bytes)

        return {
            "shot_id": shot_id,
            "provider": req.provider,
            "model_profile": model_profile if req.provider == "gpt_sovits" else "mock-sine",
            "matched_emotion_ref": matched_emotion_ref,
            "resolved_lang": resolved_lang,
            "used_text": used_text,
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

    @app.get("/api/audio/{project_id}")
    async def list_project_audio(project_id: str) -> dict[str, Any]:
        _validate_safe_segment(project_id, "project_id")
        proj_dir = (preview_root / project_id).resolve()
        if preview_root not in proj_dir.parents:
            raise HTTPException(status_code=400, detail="Invalid project_id path")
        if not proj_dir.is_dir():
            return {"project_id": project_id, "files": [], "total_files": 0, "total_bytes": 0, "total_duration_sec": 0.0}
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
            items.append(
                {
                    "filename": p.name,
                    "shot_id": p.stem,
                    "size_bytes": st.st_size,
                    "duration_sec": dur,
                    "sample_rate": sr,
                    "modified_at": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "audio_url": f"/api/audio/{project_id}/{p.name}?t={int(st.st_mtime * 1000)}",
                }
            )
        return {
            "project_id": project_id,
            "files": items,
            "total_files": len(items),
            "total_bytes": total_bytes,
            "total_duration_sec": round(total_dur, 2),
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
        return {"deleted_count": deleted_count, "freed_bytes": freed_bytes}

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
        if req.provider not in {"mock", "gpt_sovits"}:
            raise HTTPException(status_code=400, detail=f"Unsupported provider: {req.provider}")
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
            raise HTTPException(status_code=500, detail=str(exc)) from exc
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
        if req.provider not in {"mock", "gpt_sovits"}:
            raise HTTPException(status_code=400, detail=f"Unsupported provider: {req.provider}")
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
                jobs.append_log(job.job_id, f"ERROR: {exc}")
                jobs.update_job(job.job_id, status="failed", stage="合成失败", detail=str(exc), error=str(exc))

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

    return app
