import type {
  CameraFraming,
  CameraMove,
  CameraSpec,
  CameraTarget,
  DirectorCue,
} from "../types";

export interface CameraFrameState {
  scale: number;
  tx: number;
  ty: number;
  rotateDeg: number;
  safeZoomFloor: number;
  resolvedTarget: "left" | "right" | "center";
}

export const FRAMING_PRESETS: Record<CameraFraming, { zoom: number; focusYNorm: number }> = {
  wide: { zoom: 1.0, focusYNorm: 0.0 },
  medium: { zoom: 1.12, focusYNorm: 0.02 },
  close_up: { zoom: 1.24, focusYNorm: 0.05 },
  extreme_closeup: { zoom: 1.42, focusYNorm: 0.08 },
  hard_cut_closeup: { zoom: 1.36, focusYNorm: 0.07 },
};

const FOCUS_X_FACTORS: Record<"left" | "right" | "center", number> = {
  left: 0.72,
  right: -0.72,
  center: 0.0,
};

const MOVE_SET = new Set<CameraMove>([
  "none",
  "slow_push",
  "shift_return",
  "slow_pan",
  "dutch_left",
  "dutch_right",
]);

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function easeOutCubic(t: number): number {
  const c = clamp(t, 0.0, 1.0);
  return 1.0 - Math.pow(1.0 - c, 3);
}

function easeInOutSine(t: number): number {
  const c = clamp(t, 0.0, 1.0);
  return 0.5 - 0.5 * Math.cos(Math.PI * c);
}

function round6(v: number): number {
  return Math.round(v * 1_000_000) / 1_000_000;
}

function ceil6(v: number): number {
  return Math.ceil(v * 1_000_000 - 1e-12) / 1_000_000;
}

export function computeSafeZoomFloor(
  width: number,
  height: number,
  tx: number,
  ty: number,
  rotateDeg: number
): number {
  if (width <= 0 || height <= 0) return 1.0;
  const rad = (rotateDeg * Math.PI) / 180.0;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);
  const absCos = Math.abs(cosA);
  const absSin = Math.abs(sinA);
  const sxMin = (width * absCos + height * absSin + 2.0 * Math.abs(tx * cosA + ty * sinA)) / width;
  const syMin = (width * absSin + height * absCos + 2.0 * Math.abs(-tx * sinA + ty * cosA)) / height;
  return Math.max(1.0, sxMin, syMin);
}

export function resolveCameraSpec(
  camera?: CameraSpec | string | null,
  director?: DirectorCue[]
): Required<CameraSpec> {
  const defaults: Required<CameraSpec> = {
    framing: "wide",
    move: "none",
    target: "auto",
    intensity: 1.0,
    transition_frames: 8,
  };
  if (typeof camera === "string") {
    const key = camera.trim().toLowerCase();
    if (key in FRAMING_PRESETS) {
      const f = key as CameraFraming;
      return { ...defaults, framing: f, transition_frames: f === "hard_cut_closeup" ? 0 : 8 };
    }
    if (MOVE_SET.has(key as CameraMove)) {
      return { ...defaults, move: key as CameraMove };
    }
    return defaults;
  }
  if (camera && typeof camera === "object") {
    const framing: CameraFraming =
      camera.framing && camera.framing in FRAMING_PRESETS ? camera.framing : "wide";
    const move: CameraMove = camera.move && MOVE_SET.has(camera.move) ? camera.move : "none";
    const rawTarget = (camera.target || "auto").toLowerCase();
    const target: CameraTarget =
      rawTarget === "left" || rawTarget === "right" || rawTarget === "center" || rawTarget === "auto"
        ? rawTarget
        : "auto";
    const intensity = clamp(
      typeof camera.intensity === "number" ? camera.intensity : 1.0,
      0.2,
      2.0
    );
    const transFrames =
      framing === "hard_cut_closeup"
        ? 0
        : Math.max(
            0,
            Math.round(typeof camera.transition_frames === "number" ? camera.transition_frames : 8)
          );
    return { framing, move, target, intensity, transition_frames: transFrames };
  }
  if (Array.isArray(director)) {
    const closeCue = director.find((c) => c && c.type === "close_up");
    if (closeCue) {
      const rawT = (closeCue.target || "auto").toLowerCase();
      const target: CameraTarget =
        rawT === "left" || rawT === "right" || rawT === "center" || rawT === "auto" ? rawT : "auto";
      return { ...defaults, framing: "close_up", target };
    }
  }
  return defaults;
}

export function evaluateCameraFrame(
  camera: CameraSpec | string | null | undefined,
  frame: number,
  durationFrames: number,
  width: number,
  height: number,
  activeSpeakerSide: "left" | "right" | "center" = "center",
  director?: DirectorCue[]
): CameraFrameState {
  const spec = resolveCameraSpec(camera, director);
  const framing = spec.framing in FRAMING_PRESETS ? spec.framing : "wide";
  const move = MOVE_SET.has(spec.move) ? spec.move : "none";
  const intensity = clamp(spec.intensity, 0.2, 2.0);
  const transFrames = framing === "hard_cut_closeup" ? 0 : Math.max(0, Math.round(spec.transition_frames));

  const speaker =
    activeSpeakerSide === "left" || activeSpeakerSide === "right" ? activeSpeakerSide : "center";
  const resolvedTarget: "left" | "right" | "center" =
    spec.target === "auto" ? speaker : spec.target;

  const preset = FRAMING_PRESETS[framing];
  const focusXFactor = FOCUS_X_FACTORS[resolvedTarget];

  const targetZoom = 1.0 + (preset.zoom - 1.0) * intensity;
  const targetTx = focusXFactor * (width * (targetZoom - 1.0) * 0.5);
  const targetTy = preset.focusYNorm * (height * (targetZoom - 1.0) * 0.5);

  const safeFrame = Math.max(0, Math.floor(frame));
  const safeDur = Math.max(1, Math.floor(durationFrames));

  let curZoom = targetZoom;
  let curTx = targetTx;
  let curTy = targetTy;
  if (transFrames > 0 && safeFrame < transFrames) {
    const tr = easeOutCubic((safeFrame + 1) / transFrames);
    curZoom = 1.0 + (targetZoom - 1.0) * tr;
    curTx = targetTx * tr;
    curTy = targetTy * tr;
  }

  const u = safeDur <= 1 ? 1.0 : clamp(safeFrame / (safeDur - 1), 0.0, 1.0);
  let dScale = 0.0;
  let dTx = 0.0;
  const dTy = 0.0;
  let rot = 0.0;

  if (move === "slow_push") {
    dScale = 0.08 * intensity * easeInOutSine(u);
  } else if (move === "shift_return") {
    const env = Math.sin(Math.PI * u);
    const direction = resolvedTarget === "left" ? 1.0 : -1.0;
    dTx = direction * (width * 0.032 * intensity) * env;
    dScale = 0.04 * intensity * env;
  } else if (move === "slow_pan") {
    const direction = resolvedTarget === "left" ? -1.0 : 1.0;
    dTx = direction * (width * 0.045 * intensity) * (easeInOutSine(u) - 0.5);
  } else if (move === "dutch_left") {
    const rProg = safeDur <= 1 ? 1.0 : Math.min(1.0, u / 0.2);
    rot = -4.2 * intensity * easeOutCubic(rProg);
  } else if (move === "dutch_right") {
    const rProg = safeDur <= 1 ? 1.0 : Math.min(1.0, u / 0.2);
    rot = 4.2 * intensity * easeOutCubic(rProg);
  }

  const rawScale = curZoom + dScale;
  const tx = curTx + dTx;
  const ty = curTy + dTy;
  const rawFloor = computeSafeZoomFloor(width, height, tx, ty, rot);
  const safeZoomFloor = ceil6(rawFloor);
  const scale = Math.max(round6(rawScale), safeZoomFloor);

  return {
    scale,
    tx: round6(tx),
    ty: round6(ty),
    rotateDeg: round6(rot),
    safeZoomFloor,
    resolvedTarget,
  };
}

export function cameraStateToCssTransform(cam: CameraFrameState): string {
  return `translate(${cam.tx}px, ${cam.ty}px) rotate(${cam.rotateDeg}deg) scale(${cam.scale})`;
}
