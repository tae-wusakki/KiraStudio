from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from dubbing_pipeline.packs import load_pack
from dubbing_pipeline.parser import ScriptDocument, load_characters, load_script, load_settings
from dubbing_pipeline.pipeline.runner import PipelineRunner, create_tts_provider
from dubbing_pipeline.providers import TTSRequest
from dubbing_pipeline.providers.gpt_sovits import detect_text_lang

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_\-\.]+$")


class ShotEditPayload(BaseModel):
    shot_id: str = Field(..., min_length=1)
    character: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    emotion: str = Field(default="neutral")
    lang: str | None = Field(default=None)
    pause_after: float = Field(default=0.35, ge=0.0, le=10.0)
    speed: float | None = Field(default=None, gt=0.25, le=2.5)
    visual_mode: str = Field(default="stage_2d")
    background: str | None = None
    theater_bg: str | None = None
    stage: dict[str, Any] | None = None
    props: list[dict[str, Any]] = Field(default_factory=list)
    sfx: list[dict[str, Any]] = Field(default_factory=list)


class ScriptSaveRequest(BaseModel):
    script_name: str | None = None
    title: str | None = None
    shots: list[ShotEditPayload] = Field(..., min_length=1)


class SynthLineRequest(BaseModel):
    provider: str = Field(default="mock")
    text: str = Field(..., min_length=1)
    character: str = Field(..., min_length=1)
    emotion: str = Field(default="neutral")
    lang: str | None = Field(default=None)
    speed: float = Field(default=1.0, gt=0.25, le=2.5)
    project_id: str = Field(default="demo_sample")


class RunEpisodeRequest(BaseModel):
    script_name: str | None = None
    provider: str = Field(default="mock")


def _load_voice_refs_safe(refs_path: Path) -> dict[str, Any]:
    if not refs_path.is_file():
        return {"default_api_url": "http://127.0.0.1:9880", "default_text_lang": "zh", "characters": {}}
    return json.loads(refs_path.read_text(encoding="utf-8"))


def _resolve_script_path(pack_dir: Path, script_path: Path | None, script_name: str | None) -> Path:
    scripts_dir = (pack_dir / "scripts").resolve()
    if script_name:
        if not _SAFE_SEGMENT_RE.match(script_name):
            raise HTTPException(status_code=400, detail="Invalid script_name")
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


def create_app(
    pack_dir: str | Path = "packs/demo_sample",
    script_path: str | Path | None = None,
    settings_path: str | Path | None = None,
    base_dir: str | Path | None = None,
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

    app = FastAPI(title="KiraStudio Web Console", version="0.1.0")
    app.state.pack_root = pack_root
    app.state.pack_cfg = pack_cfg
    app.state.repo_root = repo_root
    app.state.settings_path = resolved_settings_path
    app.state.default_script_path = default_script_path
    app.state.preview_root = preview_root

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
            characters_list.append(
                {
                    "key": key,
                    "display_name": cfg.display_name,
                    "provider": cfg.provider,
                    "default_speed": cfg.default_speed,
                    "model_profile": vr.get("model_profile") or "default",
                    "prompt_lang": vr.get("prompt_lang") or "-",
                    "text_lang": vr.get("text_lang") or voice_refs.get("default_text_lang", "zh"),
                }
            )

        shots_payload = []
        for s in doc.shots:
            wav_file = preview_root / doc.project_id / f"{s.shot_id}.wav"
            audio_url = f"/api/audio/{doc.project_id}/{s.shot_id}.wav" if wav_file.is_file() else None
            shots_payload.append(
                {
                    **s.model_dump(mode="json"),
                    "audio_url": audio_url,
                }
            )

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
                "aspect_ratio": doc.aspect_ratio,
                "default_pause_after": doc.default_pause_after,
                "default_bg": doc.default_bg,
                "shots": shots_payload,
            },
            "characters": characters_list,
            "providers": ["mock", "gpt_sovits"],
        }

    @app.post("/api/script/save")
    async def save_script(req: ScriptSaveRequest) -> dict[str, Any]:
        target_script = _resolve_script_path(pack_root, default_script_path, req.script_name)
        existing_raw = yaml.safe_load(target_script.read_text(encoding="utf-8")) or {}
        new_data: dict[str, Any] = {
            "title": req.title or existing_raw.get("title") or target_script.stem,
            "project_id": existing_raw.get("project_id") or target_script.stem,
            "aspect_ratio": existing_raw.get("aspect_ratio") or "9:16",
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
            clean_shots.append(s_dict)
        new_data["shots"] = clean_shots

        # Validate strictly with Pydantic before writing to disk
        validated = ScriptDocument.model_validate(new_data)
        target_script.write_text(
            yaml.safe_dump(new_data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return {
            "status": "saved",
            "script_name": target_script.name,
            "shot_count": len(validated.shots),
        }

    @app.post("/api/shots/{shot_id}/synth")
    async def synth_shot(shot_id: str, req: SynthLineRequest) -> dict[str, Any]:
        if not _SAFE_SEGMENT_RE.match(shot_id) or not _SAFE_SEGMENT_RE.match(req.project_id):
            raise HTTPException(status_code=400, detail="Invalid shot_id or project_id")
        if req.provider not in {"mock", "gpt_sovits"}:
            raise HTTPException(status_code=400, detail=f"Unsupported provider: {req.provider}")

        os.environ.setdefault("KIRA_PACK_DIR", str(pack_root))
        voice_refs_path = pack_cfg.resolve_voice_refs_path(pack_root)
        os.environ.setdefault("GPT_SOVITS_VOICE_REFS", str(voice_refs_path))

        voice_refs = _load_voice_refs_safe(voice_refs_path)
        char_ref = (voice_refs.get("characters") or {}).get(req.character) or {}
        model_profile = str(char_ref.get("model_profile") or ("mock" if req.provider == "mock" else "default"))
        resolved_lang = detect_text_lang(
            req.text,
            explicit_lang=req.lang,
            default_lang=str(char_ref.get("text_lang") or voice_refs.get("default_text_lang") or "zh"),
        )

        settings = load_settings(resolved_settings_path)
        provider = create_tts_provider(req.provider, settings)
        tts_req = TTSRequest(
            shot_id=shot_id,
            character=req.character,
            voice_id=req.character,
            text=req.text.replace("/", ""),
            emotion=req.emotion,
            lang=resolved_lang,
            speed=req.speed,
            audio_format="wav",
        )

        t0 = time.perf_counter()
        try:
            res = await provider.synthesize(tts_req)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        elapsed = round(time.perf_counter() - t0, 3)

        out_dir = (preview_root / req.project_id).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_wav = out_dir / f"{shot_id}.wav"
        out_wav.write_bytes(res.audio_bytes)

        return {
            "shot_id": shot_id,
            "provider": req.provider,
            "model_profile": model_profile if req.provider == "gpt_sovits" else "mock-sine",
            "resolved_lang": resolved_lang,
            "duration_sec": res.duration_sec,
            "sample_rate": res.sample_rate,
            "elapsed_sec": elapsed,
            "audio_url": f"/api/audio/{req.project_id}/{shot_id}.wav?t={int(time.time() * 1000)}",
        }

    @app.get("/api/audio/{project_id}/{filename}")
    async def get_audio(project_id: str, filename: str) -> FileResponse:
        if not _SAFE_SEGMENT_RE.match(project_id) or not _SAFE_SEGMENT_RE.match(filename):
            raise HTTPException(status_code=400, detail="Invalid audio path")
        target = (preview_root / project_id / filename).resolve()
        if preview_root not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Audio file not found")
        return FileResponse(target, media_type="audio/wav")

    @app.post("/api/run")
    async def run_episode(req: RunEpisodeRequest) -> dict[str, Any]:
        if req.provider not in {"mock", "gpt_sovits"}:
            raise HTTPException(status_code=400, detail=f"Unsupported provider: {req.provider}")
        target_script = _resolve_script_path(pack_root, default_script_path, req.script_name)
        os.environ.setdefault("KIRA_PACK_DIR", str(pack_root))
        os.environ.setdefault("GPT_SOVITS_VOICE_REFS", str(pack_cfg.resolve_voice_refs_path(pack_root)))
        try:
            settings = load_settings(resolved_settings_path)
            settings.pipeline.output_dir = str(output_root)
            chars_cfg = load_characters(pack_cfg.resolve_characters_path(pack_root))
            doc = load_script(target_script)
            provider = create_tts_provider(req.provider, settings)
            runner = PipelineRunner(
                settings=settings,
                characters=chars_cfg,
                provider=provider,
                base_dir=repo_root,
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

    return app
