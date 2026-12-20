from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dubbing_pipeline.providers.base import TTSRequest, TTSResult


class AudioCacheManager:
    """基于规范 JSON + SHA-256 的单句音频缓存管理器。"""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_key(provider_name: str, req: TTSRequest) -> str:
        canonical = {
            "provider": provider_name,
            "voice_id": req.voice_id,
            "text": req.text,
            "emotion": req.emotion,
            "speed": round(req.speed, 4),
            "audio_format": req.audio_format,
            "extra_params": req.extra_params,
        }
        raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def audio_path(self, key: str, ext: str = "wav") -> Path:
        return self.cache_dir / f"{key}.{ext}"

    def meta_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.meta.json"

    def get(self, provider_name: str, req: TTSRequest) -> tuple[Path, dict[str, Any]] | None:
        key = self.compute_key(provider_name, req)
        apath = self.audio_path(key, req.audio_format)
        mpath = self.meta_path(key)
        if apath.exists() and apath.stat().st_size > 0 and mpath.exists():
            meta = json.loads(mpath.read_text(encoding="utf-8"))
            return apath, meta
        return None

    def put(self, provider_name: str, req: TTSRequest, result: TTSResult) -> tuple[str, Path, dict[str, Any]]:
        key = self.compute_key(provider_name, req)
        apath = self.audio_path(key, result.audio_format)
        mpath = self.meta_path(key)

        apath.write_bytes(result.audio_bytes)
        meta = {
            "cache_key": key,
            "provider": provider_name,
            "character": req.character,
            "voice_id": req.voice_id,
            "text": req.text,
            "emotion": req.emotion,
            "speed": req.speed,
            "audio_format": result.audio_format,
            "duration_sec": result.duration_sec,
            "sample_rate": result.sample_rate,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        mpath.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return key, apath, meta
