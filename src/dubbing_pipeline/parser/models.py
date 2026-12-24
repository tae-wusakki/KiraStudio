from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class VisualMode(str, Enum):
    """镜头视觉渲染模式（用于与本机 ComfyUI / Remotion 舞台分层对接）。"""

    STATIC = "static"
    COMFY_I2V = "comfy_i2v"
    COMFY_T2I = "comfy_t2i"
    COMFY_LIPSYNC = "comfy_lipsync"
    STAGE_2D = "stage_2d"


class MidCue(BaseModel):
    """V2.6 句中微表演切换点（表情/动作）。"""

    at_sec: float = Field(..., ge=0.0)
    emotion: str | None = Field(default=None)
    motion: str | None = Field(default=None)


class StageSlot(BaseModel):
    """V2 2D 舞台单个站位配置。"""

    character: str = Field(..., min_length=1)
    emotion: str = Field(default="neutral")
    speaking: bool = Field(default=False)
    image: str | None = Field(default=None)
    motion: str | None = Field(default=None)
    action: str | None = Field(default=None)
    action_at_sec: float | None = Field(default=None, ge=0.0)
    scale: float = Field(default=1.0, gt=0.2, le=3.0)
    offset_x: float = Field(default=0.0, ge=-1000.0, le=1000.0)
    offset_y: float = Field(default=0.0, ge=-1000.0, le=1000.0)
    mid_cues: list[MidCue] = Field(default_factory=list)


class StageLayout(BaseModel):
    """V2 2D 舞台多人同框站位布局。"""

    left: StageSlot | None = None
    right: StageSlot | None = None
    center: StageSlot | None = None


class PropItem(BaseModel):
    """V2 下半屏贴纸道具动效项。"""

    id: str = Field(..., min_length=1)
    image: str | None = None
    prop_prompt: str | None = None
    source_query: str | None = None
    slot: str | None = Field(default=None)
    style: str | None = Field(default=None)
    caption: str | None = Field(default=None)
    show_caption: bool = Field(default=False)
    anim: str = Field(default="pop_in")
    physics: str | None = Field(default=None)
    count: int = Field(default=1, ge=1, le=20)
    pos: list[float] = Field(default_factory=lambda: [0.5, 0.72])
    scale: float = Field(default=1.0, gt=0.05, le=5.0)
    at_sec: float = Field(default=0.0, ge=0.0)


CameraFraming = Literal["wide", "medium", "close_up", "extreme_closeup", "hard_cut_closeup"]
CameraMove = Literal["none", "slow_push", "shift_return", "slow_pan", "dutch_left", "dutch_right"]
CameraTarget = Literal["auto", "left", "right", "center"]

_CAMERA_FRAMINGS = frozenset({"wide", "medium", "close_up", "extreme_closeup", "hard_cut_closeup"})
_CAMERA_MOVES = frozenset({"none", "slow_push", "shift_return", "slow_pan", "dutch_left", "dutch_right"})


class CameraSpec(BaseModel):
    """Director DSL 相机规格：景别 + 运镜预设（支持字符串简写与对象形式）。"""

    framing: CameraFraming = Field(default="wide", description="景别预设")
    move: CameraMove = Field(default="none", description="运镜预设")
    target: CameraTarget = Field(default="auto", description="聚焦目标（auto 自动跟随说话人）")
    intensity: float = Field(default=1.0, ge=0.2, le=2.0, description="运镜/景别强度系数")
    transition_frames: int = Field(default=8, ge=0, le=60, description="景别过渡帧数（hard_cut_closeup 强制为 0）")

    @model_validator(mode="after")
    def _enforce_hard_cut(self) -> CameraSpec:
        if self.framing == "hard_cut_closeup":
            self.transition_frames = 0
        return self


class DirectorCue(BaseModel):
    """Director DSL 首批导演原语：推近特写 / 抢话叠入 / 冷场留白。"""

    type: Literal["close_up", "overlap", "dead_air"]
    target: str | None = Field(default=None, description="left / right / center / auto")
    zoom: float = Field(default=1.22, ge=1.0, le=2.0, description="close_up 放大倍率")
    sec: float = Field(default=0.0, ge=0.0, le=5.0, description="overlap 提前秒数或 dead_air 留白秒数")
    effect: str | None = Field(default=None, description="可选氛围效果，如 sweat_drop / crow")


class SfxCue(BaseModel):
    """V2 综艺音效踩点。"""

    name: str = Field(..., min_length=1)
    at_sec: float = Field(default=0.0, ge=0.0)
    volume: float = Field(default=1.0, ge=0.0, le=2.0)


class Shot(BaseModel):
    """单个镜头的结构化定义。"""

    shot_id: str = Field(..., min_length=1, description="镜头编号，如 S01")
    character: str = Field(..., min_length=1, description="角色 key，需对应 characters.yaml")
    text: str = Field(..., min_length=1, description="台词正文")
    emotion: str = Field(default="neutral", description="情绪标签，如 happy/frustrated/sigh")
    lang: str | None = Field(default=None, description="可选单句语种覆盖：zh / ja / auto")
    tts_text: str | None = Field(default=None, description="可选送给 TTS 的实际朗读文本（字幕含原声口头禅、TTS 只念后半句中文时使用）")
    audio_override: str | None = Field(default=None, description="可选本地原声 WAV 覆盖路径（跳过 TTS，直接采用原声并计算口型）")
    prefix_audio: str | None = Field(default=None, description="可选句首原声口头禅 WAV 路径（自动重采样无缝拼在 TTS 音频前）")
    prefix_gap_sec: float = Field(default=0.05, ge=0.0, le=2.0, description="prefix_audio 与正文 TTS 之间的静音间隔秒数")
    image: str | None = Field(default=None, description="立绘/卡面/首帧路径，留空则回退角色默认图")
    last_image: str | None = Field(default=None, description="可选末帧路径（用于 H3 首尾帧转场）")
    pause_after: float = Field(default=0.35, ge=0.0, le=10.0, description="本句结束后停顿秒数")
    speed: float | None = Field(default=None, gt=0.25, le=2.5, description="可选语速覆盖")

    # 预留的 ComfyUI / Flow 视觉渲染字段
    visual_mode: VisualMode = Field(default=VisualMode.STATIC, description="画面渲染模式")
    motion_prompt: str | None = Field(default=None, description="动态镜头提示词（comfy_i2v / comfy_t2i）")
    seed: int | None = Field(default=None, ge=0, description="可选随机种子，便于锁定抽卡结果")
    use_upscale: bool = Field(default=False, description="是否开启 ComfyUI 2x 动漫超分")
    video_clip: str | None = Field(default=None, description="可选外部直贴视频切片路径（如 Google Flow / H3 成片）")

    # V2 竖屏漫才 2D 舞台扩展字段
    background: str | None = Field(default=None, description="可选单镜背景覆盖")
    theater_bg: str | None = Field(default=None, description="V2.3 下半屏小剧场背景预设")
    stage: StageLayout | None = Field(default=None, description="双人/多人同框站位配置")
    props: list[PropItem] = Field(default_factory=list, description="下半屏贴纸道具列表")
    sfx: list[SfxCue] = Field(default_factory=list, description="音效踩点列表")
    director: list[DirectorCue] = Field(default_factory=list, description="Director DSL 导演原语列表")
    camera: CameraSpec | None = Field(default=None, description="Director DSL 相机规格（景别 + 运镜预设）")

    @field_validator("camera", mode="before")
    @classmethod
    def _normalize_camera(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, str):
            key = v.strip().lower()
            if not key:
                return None
            if key in _CAMERA_FRAMINGS:
                return {"framing": key}
            if key in _CAMERA_MOVES:
                return {"move": key}
            raise ValueError(
                f"Unsupported camera shorthand: '{v}' (allowed framings: {sorted(_CAMERA_FRAMINGS)}, moves: {sorted(_CAMERA_MOVES)})"
            )
        if isinstance(v, (dict, CameraSpec)):
            return v
        raise ValueError(f"Unsupported camera specification type: {type(v).__name__}")

    def resolve_effective_camera(self) -> CameraSpec | None:
        """返回生效相机规格；若未显式写 camera 但存在旧版 director close_up，则自动兼容转换。"""
        if self.camera is not None:
            return self.camera
        for cue in self.director:
            if cue.type == "close_up":
                raw_target = (cue.target or "auto").strip().lower()
                safe_target: CameraTarget = (
                    raw_target if raw_target in {"auto", "left", "right", "center"} else "auto"  # type: ignore[assignment]
                )
                return CameraSpec(framing="close_up", move="none", target=safe_target)
        return None

    @field_validator("director", mode="before")
    @classmethod
    def _normalize_director(cls, v: Any) -> Any:
        if not v:
            return []
        defaults = {
            "close_up": {"type": "close_up", "zoom": 1.22},
            "overlap": {"type": "overlap", "sec": 0.25},
            "dead_air": {"type": "dead_air", "sec": 0.8},
        }
        out = []
        for item in v:
            if isinstance(item, str):
                key = item.strip().lower()
                if key not in defaults:
                    raise ValueError(f"Unsupported director cue shorthand: '{item}'")
                out.append(dict(defaults[key]))
            else:
                out.append(item)
        return out

    @field_validator("shot_id", "character", "text", mode="before")
    @classmethod
    def _strip_required_str(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("lang", mode="before")
    @classmethod
    def _validate_lang(cls, v: Any) -> str | None:
        if v is None:
            return None
        val = str(v).strip().lower()
        if not val:
            return None
        if val not in {"zh", "ja", "auto"}:
            raise ValueError(f"Unsupported shot lang '{v}' (allowed: zh, ja, auto)")
        return val


class ScriptDocument(BaseModel):
    """完整剧本文件模型。"""

    title: str = Field(..., min_length=1)
    project_id: str = Field(..., min_length=1, pattern=r"^[A-Za-z0-9_\-]+$")
    default_pause_after: float = Field(default=0.35, ge=0.0, le=10.0)
    aspect_ratio: str = Field(default="16:9")
    template: str = Field(default="split_stage_9x16", description="舞台模板 ID")
    bgm: str | None = Field(default=None)
    default_bg: str | None = Field(default=None)
    shots: list[Shot] = Field(..., min_length=1)

    @field_validator("template", mode="before")
    @classmethod
    def _validate_template(cls, v: Any) -> str:
        val = str(v or "split_stage_9x16").strip()
        allowed = {"split_stage_9x16", "galgame_16x9", "chat_group_9x16", "hybrid_i2v"}
        if val not in allowed:
            raise ValueError(f"Unsupported template '{val}' (allowed: {sorted(allowed)})")
        return val

    @field_validator("shots")
    @classmethod
    def _ensure_unique_shot_ids(cls, shots: list[Shot]) -> list[Shot]:
        seen: set[str] = set()
        for s in shots:
            if s.shot_id in seen:
                raise ValueError(f"Duplicate shot_id found in script: {s.shot_id}")
            seen.add(s.shot_id)
        return shots


class CharacterConfig(BaseModel):
    """单个角色的配音与默认立绘配置。"""

    display_name: str
    provider: str = "fish_audio"
    voice_id: str
    default_image: str | None = None
    default_speed: float = Field(default=1.0, gt=0.25, le=2.5)
    extra_params: dict[str, Any] = Field(default_factory=dict)


class CharactersRegistry(BaseModel):
    characters: dict[str, CharacterConfig] = Field(default_factory=dict)

    def get_character(self, key: str) -> CharacterConfig:
        if key not in self.characters:
            available = ", ".join(sorted(self.characters.keys()))
            raise KeyError(f"Character '{key}' not found in characters.yaml (available: {available})")
        return self.characters[key]


class PipelineSettings(BaseModel):
    default_tts_provider: str = "gpt_sovits"
    output_dir: str = "output"
    audio_cache_dir: str = "output/audio_cache"
    visual_cache_dir: str = "output/visual_cache"
    tts_concurrency: int = Field(default=3, ge=1, le=32)
    tts_max_retries: int = Field(default=3, ge=0, le=10)
    tts_timeout_sec: float = Field(default=45.0, gt=1.0)


class AudioSettings(BaseModel):
    target_lufs: float = -16.0
    trim_silence: bool = True
    default_pause_after_sec: float = 0.35


class ComfyUISettings(BaseModel):
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8188"
    concurrency: int = Field(default=1, ge=1, le=2)
    default_upscale_in_draft: bool = False
    workflows: dict[str, str] = Field(default_factory=dict)


class SettingsBundle(BaseModel):
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    comfyui: ComfyUISettings = Field(default_factory=ComfyUISettings)
