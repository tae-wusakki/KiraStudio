from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from dubbing_pipeline.audio import compute_mouth_envelope, split_subtitle_chunks
from dubbing_pipeline.parser import (
    CharactersRegistry,
    DirectorCue,
    PropItem,
    ScriptDocument,
    SettingsBundle,
    SfxCue,
    StageLayout,
    VisualMode,
    load_characters,
    load_script,
    load_settings,
)
from dubbing_pipeline.providers import (
    FishAudioProvider,
    GPTSoVITSProvider,
    MockTTSProvider,
    TTSProvider,
    TTSRequest,
    VisualRequest,
    build_visual_cache_key,
)
from .cache import AudioCacheManager


class ShotArtifact(BaseModel):
    shot_id: str
    character: str
    display_name: str
    text: str
    emotion: str
    pause_after: float
    audio_path: str
    cache_key: str
    cached: bool
    duration_sec: float
    visual_mode: VisualMode
    image_path: str | None = None
    motion_prompt: str | None = None
    use_upscale: bool = False
    visual_cache_key: str | None = None
    video_clip: str | None = None

    # V2 竖屏漫才舞台增量导出字段
    mouth_envelope_fps: int = 30
    mouth_envelope: list[float] = Field(default_factory=list)
    subtitle_chunks: list[dict[str, Any]] = Field(default_factory=list)
    background: str | None = None
    theater_bg: str | None = None
    stage: StageLayout | None = None
    props: list[PropItem] = Field(default_factory=list)
    sfx: list[SfxCue] = Field(default_factory=list)
    director: list[DirectorCue] = Field(default_factory=list)
    timeline_start_sec: float = 0.0
    timeline_end_sec: float = 0.0
    overlap_sec: float = 0.0
    dead_air_sec: float = 0.0


class RunSummary(BaseModel):
    project_id: str
    title: str
    provider: str
    aspect_ratio: str = "16:9"
    template: str = "split_stage_9x16"
    bgm: str | None = None
    default_bg: str | None = None
    total_shots: int
    generated: int
    cached: int
    total_audio_sec: float
    pending_visual_count: int
    manifest_path: str
    shots: list[ShotArtifact]


def create_tts_provider(provider_name: str, settings: SettingsBundle) -> TTSProvider:
    if provider_name == "mock":
        return MockTTSProvider()
    if provider_name == "fish_audio":
        return FishAudioProvider(
            max_concurrency=settings.pipeline.tts_concurrency,
            max_retries=settings.pipeline.tts_max_retries,
            timeout_sec=settings.pipeline.tts_timeout_sec,
        )
    if provider_name == "gpt_sovits":
        return GPTSoVITSProvider(
            max_concurrency=1,
            max_retries=min(2, settings.pipeline.tts_max_retries),
            timeout_sec=max(60.0, settings.pipeline.tts_timeout_sec),
        )
    raise ValueError(
        f"Unsupported TTS provider: '{provider_name}' (supported: mock, fish_audio, gpt_sovits)"
    )


class PipelineRunner:
    """主流程编排器：解析 -> 角色校验 -> 缓存/配音 -> 口型与字幕包络 -> 输出 manifest.json。"""

    def __init__(
        self,
        settings: SettingsBundle,
        characters: CharactersRegistry,
        provider: TTSProvider,
        base_dir: str | Path = ".",
    ) -> None:
        self.settings = settings
        self.characters = characters
        self.provider = provider
        self.base_dir = Path(base_dir)
        self.cache = AudioCacheManager(self._resolve_path(settings.pipeline.audio_cache_dir))

    def _resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.base_dir / p)

    async def _process_shot(self, shot_idx: int, script: ScriptDocument) -> tuple[int, ShotArtifact]:
        shot = script.shots[shot_idx]
        char_cfg = self.characters.get_character(shot.character)
        audio_format = str(char_cfg.extra_params.get("format", "wav"))

        tts_text = shot.text.replace("/", "")
        req = TTSRequest(
            shot_id=shot.shot_id,
            character=shot.character,
            voice_id=char_cfg.voice_id,
            text=tts_text,
            emotion=shot.emotion,
            lang=shot.lang,
            speed=shot.speed or char_cfg.default_speed,
            audio_format=audio_format,
            extra_params=char_cfg.extra_params,
        )

        hit = self.cache.get(self.provider.name, req)
        if hit is not None:
            apath, meta = hit
            cache_key = meta["cache_key"]
            duration_sec = float(meta.get("duration_sec", 0.0))
            cached = True
        else:
            result = await self.provider.synthesize(req)
            cache_key, apath, meta = self.cache.put(self.provider.name, req, result)
            duration_sec = float(meta.get("duration_sec", 0.0))
            cached = False

        mouth_envelope = compute_mouth_envelope(apath, fps=30)
        subtitle_chunks = split_subtitle_chunks(shot.text, duration_sec)

        resolved_image = shot.image or char_cfg.default_image
        visual_cache_key: str | None = None
        if shot.visual_mode in (VisualMode.COMFY_I2V, VisualMode.COMFY_T2I, VisualMode.COMFY_LIPSYNC):
            vreq = VisualRequest(
                shot_id=shot.shot_id,
                visual_mode=shot.visual_mode.value,
                image_path=resolved_image,
                last_image_path=shot.last_image,
                motion_prompt=shot.motion_prompt,
                duration_sec=max(1.0, duration_sec + shot.pause_after),
                seed=shot.seed,
                use_upscale=shot.use_upscale,
            )
            visual_cache_key = build_visual_cache_key(vreq)

        artifact = ShotArtifact(
            shot_id=shot.shot_id,
            character=shot.character,
            display_name=char_cfg.display_name,
            text=shot.text,
            emotion=shot.emotion,
            pause_after=shot.pause_after,
            audio_path=str(apath),
            cache_key=cache_key,
            cached=cached,
            duration_sec=duration_sec,
            visual_mode=shot.visual_mode,
            image_path=resolved_image,
            motion_prompt=shot.motion_prompt,
            use_upscale=shot.use_upscale,
            visual_cache_key=visual_cache_key,
            video_clip=shot.video_clip,
            mouth_envelope_fps=30,
            mouth_envelope=mouth_envelope,
            subtitle_chunks=subtitle_chunks,
            background=shot.background or script.default_bg,
            theater_bg=shot.theater_bg,
            stage=shot.stage,
            props=shot.props,
            sfx=shot.sfx,
            director=shot.director,
        )
        return shot_idx, artifact

    async def run_document(self, script: ScriptDocument) -> RunSummary:
        # 提前校验所有主角色及 stage 同框角色配置
        for s in script.shots:
            self.characters.get_character(s.character)
            if s.stage:
                for slot in (s.stage.left, s.stage.right, s.stage.center):
                    if slot is not None:
                        self.characters.get_character(slot.character)

        tasks = [self._process_shot(i, script) for i in range(len(script.shots))]
        results = await asyncio.gather(*tasks)
        results.sort(key=lambda item: item[0])
        artifacts = [art for _, art in results]

        # 计算确定性时间轴（支持 overlap 抢话提前切入与 dead_air 冷场留白）
        cursor = 0.0
        prev_duration = 0.0
        for idx, art in enumerate(artifacts):
            overlap_sec = 0.0
            dead_air_sec = 0.0
            for cue in art.director:
                if cue.type == "overlap" and idx > 0:
                    req_ov = cue.sec if cue.sec > 0 else 0.25
                    overlap_sec = max(overlap_sec, min(req_ov, prev_duration * 0.6))
                elif cue.type == "dead_air":
                    dead_air_sec += cue.sec if cue.sec > 0 else 0.8
            start_sec = max(0.0, cursor - overlap_sec)
            end_sec = start_sec + art.duration_sec
            art.overlap_sec = round(overlap_sec, 3)
            art.dead_air_sec = round(dead_air_sec, 3)
            art.timeline_start_sec = round(start_sec, 3)
            art.timeline_end_sec = round(end_sec, 3)
            cursor = end_sec + art.pause_after + dead_air_sec
            prev_duration = art.duration_sec

        cached_count = sum(1 for a in artifacts if a.cached)
        generated_count = len(artifacts) - cached_count
        total_audio_sec = round(sum(a.duration_sec for a in artifacts), 3)
        pending_visual = [
            {
                "shot_id": a.shot_id,
                "visual_mode": a.visual_mode.value,
                "image_path": a.image_path,
                "motion_prompt": a.motion_prompt,
                "target_duration_sec": round(a.duration_sec + a.pause_after, 3),
                "use_upscale": a.use_upscale,
                "visual_cache_key": a.visual_cache_key,
            }
            for a in artifacts
            if a.visual_mode in (VisualMode.COMFY_I2V, VisualMode.COMFY_T2I, VisualMode.COMFY_LIPSYNC)
        ]

        has_stage_2d = any(a.visual_mode == VisualMode.STAGE_2D for a in artifacts)
        if script.template == "galgame_16x9":
            aspect_ratio = "16:9"
        else:
            aspect_ratio = "9:16" if (has_stage_2d and script.aspect_ratio == "16:9") else script.aspect_ratio

        proj_out = self._resolve_path(self.settings.pipeline.output_dir) / script.project_id
        proj_out.mkdir(parents=True, exist_ok=True)
        manifest_path = proj_out / "manifest.json"

        summary = RunSummary(
            project_id=script.project_id,
            title=script.title,
            provider=self.provider.name,
            aspect_ratio=aspect_ratio,
            template=script.template,
            bgm=script.bgm,
            default_bg=script.default_bg,
            total_shots=len(artifacts),
            generated=generated_count,
            cached=cached_count,
            total_audio_sec=total_audio_sec,
            pending_visual_count=len(pending_visual),
            manifest_path=str(manifest_path),
            shots=artifacts,
        )

        manifest_payload: dict[str, Any] = summary.model_dump(mode="json")
        manifest_payload["pending_visual_jobs"] = pending_visual
        manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary


def run_pipeline_sync(
    script_path: str | Path,
    characters_path: str | Path,
    settings_path: str | Path,
    provider_override: str | None = None,
    base_dir: str | Path = ".",
    output_dir_override: str | Path | None = None,
) -> RunSummary:
    settings = load_settings(settings_path)
    if output_dir_override is not None:
        settings.pipeline.output_dir = str(output_dir_override)
    characters = load_characters(characters_path)
    script = load_script(script_path)
    provider_name = provider_override or settings.pipeline.default_tts_provider
    provider = create_tts_provider(provider_name, settings)
    runner = PipelineRunner(settings=settings, characters=characters, provider=provider, base_dir=base_dir)
    return asyncio.run(runner.run_document(script))
