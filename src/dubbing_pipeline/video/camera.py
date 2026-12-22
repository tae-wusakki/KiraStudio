from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from dubbing_pipeline.parser.models import CameraSpec

FRAMING_PRESETS: dict[str, tuple[float, float]] = {
    "wide": (1.00, 0.00),
    "medium": (1.12, 0.02),
    "close_up": (1.24, 0.05),
    "extreme_closeup": (1.42, 0.08),
    "hard_cut_closeup": (1.36, 0.07),
}

FOCUS_X_FACTORS: dict[str, float] = {
    "left": 0.72,
    "right": -0.72,
    "center": 0.0,
}

CAMERA_FRAMINGS: tuple[str, ...] = tuple(FRAMING_PRESETS.keys())
CAMERA_MOVES: tuple[str, ...] = (
    "none",
    "slow_push",
    "shift_return",
    "slow_pan",
    "dutch_left",
    "dutch_right",
)


@dataclass(frozen=True)
class CameraFrameState:
    scale: float
    tx: float
    ty: float
    rotate_deg: float
    safe_zoom_floor: float
    resolved_target: str


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _ease_out_cubic(t: float) -> float:
    c = _clamp(t, 0.0, 1.0)
    return 1.0 - math.pow(1.0 - c, 3)


def _ease_in_out_sine(t: float) -> float:
    c = _clamp(t, 0.0, 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * c)


def _round6(v: float) -> float:
    return round(v, 6)


def _ceil6(v: float) -> float:
    return math.ceil(v * 1_000_000.0 - 1e-12) / 1_000_000.0


def compute_safe_zoom_floor(
    width: float,
    height: float,
    tx: float,
    ty: float,
    rotate_deg: float,
) -> float:
    """计算在中心旋转+平移后保证画布四角零黑边的精确最小安全缩放倍率。"""
    if width <= 0 or height <= 0:
        return 1.0
    rad = math.radians(rotate_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    abs_cos = abs(cos_a)
    abs_sin = abs(sin_a)
    sx_min = (width * abs_cos + height * abs_sin + 2.0 * abs(tx * cos_a + ty * sin_a)) / width
    sy_min = (width * abs_sin + height * abs_cos + 2.0 * abs(-tx * sin_a + ty * cos_a)) / height
    return max(1.0, sx_min, sy_min)


def check_corners_covered(
    width: float,
    height: float,
    scale: float,
    tx: float,
    ty: float,
    rotate_deg: float,
    eps: float = 1e-4,
) -> bool:
    """几何验证：画布四个角反向变换回原图局部坐标系后是否全部落在缩放图像内。"""
    rad = math.radians(rotate_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    half_w = width * 0.5
    half_h = height * 0.5
    limit_x = scale * half_w + eps
    limit_y = scale * half_h + eps
    for px in (-half_w, half_w):
        for py in (-half_h, half_h):
            dx = px - tx
            dy = py - ty
            lx = dx * cos_a + dy * sin_a
            ly = -dx * sin_a + dy * cos_a
            if abs(lx) > limit_x or abs(ly) > limit_y:
                return False
    return True


def normalize_camera_spec(
    camera: CameraSpec | Mapping[str, Any] | str | None,
    director: list[Any] | None = None,
) -> CameraSpec:
    """把 CameraSpec / dict / 简写 / 旧版 director close_up 统一规范化为 CameraSpec。"""
    if isinstance(camera, CameraSpec):
        return camera
    if isinstance(camera, str):
        key = camera.strip().lower()
        if key in FRAMING_PRESETS:
            return CameraSpec(framing=key)  # type: ignore[arg-type]
        if key in CAMERA_MOVES:
            return CameraSpec(move=key)  # type: ignore[arg-type]
        return CameraSpec()
    if isinstance(camera, Mapping):
        return CameraSpec.model_validate(dict(camera))
    if director:
        for cue in director:
            cue_type = cue.get("type") if isinstance(cue, Mapping) else getattr(cue, "type", None)
            if cue_type == "close_up":
                raw_target = (
                    cue.get("target") if isinstance(cue, Mapping) else getattr(cue, "target", None)
                )
                t = str(raw_target or "auto").strip().lower()
                safe_t = t if t in {"auto", "left", "right", "center"} else "auto"
                return CameraSpec(framing="close_up", move="none", target=safe_t)  # type: ignore[arg-type]
    return CameraSpec()


def evaluate_camera_frame(
    camera: CameraSpec | Mapping[str, Any] | str | None,
    frame: int,
    duration_frames: int,
    width: float,
    height: float,
    active_speaker_side: str = "center",
) -> CameraFrameState:
    """与 stage-renderer/src/camera/evaluateCamera.ts 严格同源的逐帧相机求值函数。"""
    spec = normalize_camera_spec(camera)
    framing = spec.framing if spec.framing in FRAMING_PRESETS else "wide"
    move = spec.move if spec.move in CAMERA_MOVES else "none"
    intensity = _clamp(float(spec.intensity), 0.2, 2.0)
    trans_frames = 0 if framing == "hard_cut_closeup" else max(0, int(spec.transition_frames))

    speaker = (active_speaker_side or "center").strip().lower()
    if speaker not in FOCUS_X_FACTORS:
        speaker = "center"
    resolved_target = speaker if spec.target == "auto" else spec.target
    if resolved_target not in FOCUS_X_FACTORS:
        resolved_target = "center"

    preset_zoom, focus_y_norm = FRAMING_PRESETS[framing]
    focus_x_factor = FOCUS_X_FACTORS[resolved_target]

    target_zoom = 1.0 + (preset_zoom - 1.0) * intensity
    target_tx = focus_x_factor * (width * (target_zoom - 1.0) * 0.5)
    target_ty = focus_y_norm * (height * (target_zoom - 1.0) * 0.5)

    safe_frame = max(0, int(frame))
    safe_dur = max(1, int(duration_frames))
    if trans_frames > 0 and safe_frame < trans_frames:
        tr = _ease_out_cubic((safe_frame + 1) / float(trans_frames))
        cur_zoom = 1.0 + (target_zoom - 1.0) * tr
        cur_tx = target_tx * tr
        cur_ty = target_ty * tr
    else:
        cur_zoom = target_zoom
        cur_tx = target_tx
        cur_ty = target_ty

    u = 1.0 if safe_dur <= 1 else _clamp(safe_frame / float(safe_dur - 1), 0.0, 1.0)
    d_scale = 0.0
    d_tx = 0.0
    d_ty = 0.0
    rot = 0.0

    if move == "slow_push":
        d_scale = 0.08 * intensity * _ease_in_out_sine(u)
    elif move == "shift_return":
        env = math.sin(math.pi * u)
        direction = 1.0 if resolved_target == "left" else -1.0
        d_tx = direction * (width * 0.032 * intensity) * env
        d_scale = 0.04 * intensity * env
    elif move == "slow_pan":
        direction = -1.0 if resolved_target == "left" else 1.0
        d_tx = direction * (width * 0.045 * intensity) * (_ease_in_out_sine(u) - 0.5)
    elif move == "dutch_left":
        r_prog = 1.0 if safe_dur <= 1 else min(1.0, u / 0.20)
        rot = -4.2 * intensity * _ease_out_cubic(r_prog)
    elif move == "dutch_right":
        r_prog = 1.0 if safe_dur <= 1 else min(1.0, u / 0.20)
        rot = 4.2 * intensity * _ease_out_cubic(r_prog)

    raw_scale = cur_zoom + d_scale
    tx = cur_tx + d_tx
    ty = cur_ty + d_ty
    raw_floor = compute_safe_zoom_floor(width, height, tx, ty, rot)
    safe_floor = _ceil6(raw_floor)
    scale = max(_round6(raw_scale), safe_floor)

    return CameraFrameState(
        scale=scale,
        tx=_round6(tx),
        ty=_round6(ty),
        rotate_deg=_round6(rot),
        safe_zoom_floor=safe_floor,
        resolved_target=resolved_target,
    )
