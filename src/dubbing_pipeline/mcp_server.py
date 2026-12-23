from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import socket
import sys
from pathlib import Path
from typing import Any

from dubbing_pipeline.director_agent import enrich_dialogue_to_script, script_to_yaml
from dubbing_pipeline.packs import load_pack
from dubbing_pipeline.parser import load_characters, load_script, load_settings
from dubbing_pipeline.pipeline.runner import PipelineRunner, create_tts_provider
from dubbing_pipeline.providers import TTSRequest
from dubbing_pipeline.providers.gpt_sovits import detect_text_lang

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_pack_assets",
        "description": "List characters, scripts, and assets inside a KiraStudio pack directory.",
        "inputSchema": {
            "type": "object",
            "properties": {"pack_dir": {"type": "string", "default": "packs/demo_sample"}},
        },
    },
    {
        "name": "validate_script",
        "description": "Validate a YAML or Markdown KiraStudio script and return shot metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {"script_path": {"type": "string"}},
            "required": ["script_path"],
        },
    },
    {
        "name": "synth_line",
        "description": "Synthesize a single dialogue line with local gpt_sovits or online edge_tts provider.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "character": {"type": "string"},
                "provider": {"type": "string", "default": "gpt_sovits"},
                "lang": {"type": "string", "default": "auto"},
                "pack_dir": {"type": "string", "default": "packs/demo_sample"},
                "out_wav": {"type": "string"},
            },
            "required": ["text", "character"],
        },
    },
    {
        "name": "render_preview",
        "description": "Run pipeline to generate audio files, 30fps mouth envelopes, and manifest.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "script_path": {"type": "string"},
                "pack_dir": {"type": "string", "default": "packs/demo_sample"},
                "provider": {"type": "string", "default": "gpt_sovits"},
                "output_dir": {"type": "string", "default": "output"},
            },
            "required": ["script_path"],
        },
    },
    {
        "name": "export_resolve",
        "description": "Export Resolve-ready edit bundle metadata pointer for an existing manifest.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "manifest_path": {"type": "string"},
            },
            "required": ["manifest_path"],
        },
    },
    {
        "name": "direct_script",
        "description": "Enrich plain dialogue text with emotions, language tags, Director DSL cues, and optional I2V shots.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "raw_dialogue": {"type": "string"},
                "template": {"type": "string", "default": "split_stage_9x16"},
                "project_id": {"type": "string", "default": "directed_ep"},
                "out_yaml": {"type": "string"},
            },
            "required": ["raw_dialogue"],
        },
    },
]


def _find_repo_root(pack_root: Path) -> Path:
    for cand in (pack_root, *pack_root.parents):
        if (cand / "configs" / "settings.yaml").is_file():
            return cand
    return Path.cwd().resolve()


def _check_port(host: str, port: int, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def collect_doctor_report(pack_dir: str | Path = "packs/demo_sample") -> dict[str, Any]:
    pack_path = Path(pack_dir)
    pack_status: dict[str, Any] = {"path": str(pack_path), "valid": False}
    try:
        root, cfg = load_pack(pack_path)
        scripts_dir = root / "scripts"
        pack_status = {
            "path": str(pack_path),
            "valid": True,
            "name": cfg.name,
            "character_mode": cfg.character_mode,
            "scripts_count": len(list(scripts_dir.glob("*.yaml"))) if scripts_dir.is_dir() else 0,
            "characters_exists": cfg.resolve_characters_path(root).is_file(),
            "assets_exists": cfg.resolve_assets_dir(root).is_dir(),
        }
    except Exception as exc:
        pack_status["error"] = str(exc)

    return {
        "python": {
            "version": sys.version.split()[0],
            "executable": Path(sys.executable).name,
        },
        "tools": {
            "ffmpeg": bool(shutil.which("ffmpeg")),
            "ffprobe": bool(shutil.which("ffprobe")),
            "nvidia_smi": bool(shutil.which("nvidia-smi")),
        },
        "packages": {
            name: bool(importlib.util.find_spec(name))
            for name in ("fastapi", "uvicorn", "httpx", "pydantic", "yaml", "PIL", "numpy", "jieba")
        },
        "services": {
            "gpt_sovits_9880": _check_port("127.0.0.1", 9880),
        },
        "pack": pack_status,
    }


def call_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    args = arguments or {}
    if name == "list_pack_assets":
        pack_root, cfg = load_pack(args.get("pack_dir", "packs/demo_sample"))
        chars = load_characters(cfg.resolve_characters_path(pack_root))
        scripts_dir = pack_root / "scripts"
        assets_dir = cfg.resolve_assets_dir(pack_root)
        return {
            "pack": cfg.name,
            "character_mode": cfg.character_mode,
            "characters": sorted(chars.characters.keys()),
            "scripts": sorted(p.name for p in scripts_dir.glob("*.yaml")) if scripts_dir.is_dir() else [],
            "assets_count": sum(1 for p in assets_dir.rglob("*") if p.is_file()) if assets_dir.is_dir() else 0,
        }

    if name == "validate_script":
        doc = load_script(args["script_path"])
        return {
            "valid": True,
            "title": doc.title,
            "project_id": doc.project_id,
            "shot_count": len(doc.shots),
            "langs": [s.lang or "auto" for s in doc.shots],
        }

    if name == "synth_line":
        pack_root, cfg = load_pack(args.get("pack_dir", "packs/demo_sample"))
        voice_refs_path = cfg.resolve_voice_refs_path(pack_root)
        repo_root = _find_repo_root(pack_root)
        settings_path = Path("configs/settings.yaml")
        if not settings_path.is_file():
            settings_path = repo_root / "configs" / "settings.yaml"
        settings = load_settings(settings_path)
        provider_name = str(args.get("provider", "gpt_sovits"))
        provider = create_tts_provider(provider_name, settings, voice_refs_path=voice_refs_path)
        text = str(args["text"])
        lang = detect_text_lang(text, explicit_lang=str(args.get("lang", "auto")))
        req = TTSRequest(
            shot_id="MCP01",
            character=str(args["character"]),
            voice_id=str(args["character"]),
            text=text,
            lang=lang,
            audio_format="wav",
        )
        res = asyncio.run(provider.synthesize(req))
        out_path = Path(args.get("out_wav") or f"output/mcp_preview/{args['character']}.wav")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(res.audio_bytes)
        return {
            "provider": provider_name,
            "resolved_lang": lang,
            "out_wav": str(out_path),
            "duration_sec": res.duration_sec,
            "sample_rate": res.sample_rate,
            "bytes": len(res.audio_bytes),
        }

    if name == "render_preview":
        pack_root, cfg = load_pack(args.get("pack_dir", "packs/demo_sample"))
        voice_refs_path = cfg.resolve_voice_refs_path(pack_root)
        repo_root = _find_repo_root(pack_root)
        settings_path = Path("configs/settings.yaml")
        if not settings_path.is_file():
            settings_path = repo_root / "configs" / "settings.yaml"
        settings = load_settings(settings_path)
        settings.pipeline.output_dir = str(args.get("output_dir", "output"))
        chars = load_characters(cfg.resolve_characters_path(pack_root))
        doc = load_script(args["script_path"])
        provider = create_tts_provider(
            str(args.get("provider", "gpt_sovits")),
            settings,
            voice_refs_path=voice_refs_path,
        )
        runner = PipelineRunner(
            settings=settings,
            characters=chars,
            provider=provider,
            base_dir=repo_root,
            pack_dir=pack_root,
        )
        summary = asyncio.run(runner.run_document(doc))
        return {
            "project_id": summary.project_id,
            "total_shots": summary.total_shots,
            "generated": summary.generated,
            "cached": summary.cached,
            "total_audio_sec": round(summary.total_audio_sec, 3),
            "manifest_path": str(summary.manifest_path),
        }

    if name == "export_resolve":
        manifest_path = Path(args["manifest_path"])
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {
            "status": "ready",
            "project_id": data.get("project_id"),
            "shot_count": len(data.get("shots") or []),
            "next_commands": [
                "python stage-renderer/scripts/export_edit_bundle.py",
                "python stage-renderer/scripts/export_fcpxml.py",
                "python stage-renderer/scripts/import_to_resolve.py",
            ],
        }

    if name == "direct_script":
        doc = enrich_dialogue_to_script(
            raw_dialogue=str(args["raw_dialogue"]),
            template=str(args.get("template", "split_stage_9x16")),
            project_id=str(args.get("project_id", "directed_ep")),
        )
        yaml_text = script_to_yaml(doc)
        out_yaml = args.get("out_yaml")
        if out_yaml:
            p = Path(out_yaml)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(yaml_text, encoding="utf-8")
        return {
            "project_id": doc.project_id,
            "template": doc.template,
            "shot_count": len(doc.shots),
            "out_yaml": str(out_yaml) if out_yaml else None,
            "yaml": yaml_text,
        }

    raise ValueError(f"Unknown tool: {name}")


def handle_rpc_request(req: dict[str, Any]) -> dict[str, Any]:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "kirastudio-mcp", "version": "0.1.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = params.get("name", "")
        targs = params.get("arguments") or {}
        try:
            payload = call_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        if not isinstance(req, dict) or "id" not in req:
            continue
        resp = handle_rpc_request(req)
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
