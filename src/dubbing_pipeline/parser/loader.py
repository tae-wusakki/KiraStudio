from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .models import CharactersRegistry, ScriptDocument, SettingsBundle, Shot, VisualMode

# 极简 Markdown 剧本行语法：
# [S01 | mutsumi | frustrated | pause=0.4 | visual=comfy_i2v | image=assets/a.png] 台词正文
_MD_LINE_RE = re.compile(r"^\[(?P<meta>[^\]]+)\]\s*(?P<text>.+?)\s*$")


def load_settings(path: str | Path) -> SettingsBundle:
    p = Path(path)
    if not p.exists():
        return SettingsBundle()
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return SettingsBundle.model_validate(raw)


def load_characters(path: str | Path) -> CharactersRegistry:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return CharactersRegistry.model_validate(raw)


def _parse_markdown_script(path: Path) -> ScriptDocument:
    title = path.stem
    project_id = re.sub(r"[^A-Za-z0-9_\-]+", "_", path.stem).strip("_") or "md_project"
    shots: list[Shot] = []

    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("<!--"):
            continue
        if line.startswith("# "):
            title = line[2:].strip()
            continue

        m = _MD_LINE_RE.match(line)
        if not m:
            continue

        meta_parts = [part.strip() for part in m.group("meta").split("|") if part.strip()]
        if len(meta_parts) < 2:
            raise ValueError(f"{path}:{lineno}: 镜头标记至少需要 [shot_id | character]")

        shot_data: dict[str, Any] = {
            "shot_id": meta_parts[0],
            "character": meta_parts[1],
            "text": m.group("text").strip(),
        }

        for item in meta_parts[2:]:
            if "=" in item:
                k, v = [x.strip() for x in item.split("=", 1)]
                if k in ("pause", "pause_after"):
                    shot_data["pause_after"] = float(v)
                elif k in ("visual", "visual_mode"):
                    shot_data["visual_mode"] = VisualMode(v)
                elif k == "image":
                    shot_data["image"] = v
                elif k == "last_image":
                    shot_data["last_image"] = v
                elif k == "motion":
                    shot_data["motion_prompt"] = v
                elif k == "upscale":
                    shot_data["use_upscale"] = v.lower() in ("1", "true", "yes")
                elif k == "seed":
                    shot_data["seed"] = int(v)
                elif k == "emotion":
                    shot_data["emotion"] = v
            else:
                shot_data.setdefault("emotion", item)

        shots.append(Shot.model_validate(shot_data))

    return ScriptDocument(title=title, project_id=project_id, shots=shots)


def load_script(path: str | Path) -> ScriptDocument:
    """加载并强校验 YAML 或极简 Markdown 剧本。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Script file not found: {p}")

    suffix = p.suffix.lower()
    if suffix in (".yaml", ".yml"):
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid YAML script root in {p}")
        default_pause = raw.get("default_pause_after", 0.35)
        for shot in raw.get("shots", []):
            if isinstance(shot, dict) and "pause_after" not in shot:
                shot["pause_after"] = default_pause
        return ScriptDocument.model_validate(raw)

    if suffix in (".md", ".markdown"):
        return _parse_markdown_script(p)

    raise ValueError(f"Unsupported script extension '{suffix}'. Expected .yaml/.yml/.md")
