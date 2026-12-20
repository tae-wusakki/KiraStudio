from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class PackConfig(BaseModel):
    """可插拔素材包配置（对应 packs/<pack_name>/pack.yaml）。"""

    name: str = Field(..., min_length=1)
    display_name: str = Field(default="")
    version: str = Field(default="0.1.0")
    character_mode: str = Field(default="png", description="png 或 live2d")
    characters_file: str = Field(default="characters.yaml")
    voice_refs_file: str = Field(default="voice_refs.json")
    assets_dir: str = Field(default="assets")
    default_bg: str | None = Field(default=None)

    def resolve_characters_path(self, pack_dir: Path) -> Path:
        return (pack_dir / self.characters_file).resolve()

    def resolve_voice_refs_path(self, pack_dir: Path) -> Path:
        return (pack_dir / self.voice_refs_file).resolve()

    def resolve_assets_dir(self, pack_dir: Path) -> Path:
        return (pack_dir / self.assets_dir).resolve()


def load_pack(pack_dir: str | Path) -> tuple[Path, PackConfig]:
    root = Path(pack_dir).resolve()
    manifest_path = root / "pack.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Pack manifest not found: {manifest_path}")
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    cfg = PackConfig.model_validate(raw)
    if cfg.character_mode not in {"png", "live2d"}:
        raise ValueError(f"Unsupported character_mode '{cfg.character_mode}' (allowed: png, live2d)")
    return root, cfg
