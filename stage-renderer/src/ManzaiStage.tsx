import React from "react";
import {
  AbsoluteFill,
  Audio,
  Img,
  OffthreadVideo,
  Sequence,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { ManifestData, PropItem, ShotArtifact, StageSlot } from "./types";
import {
  simulateStagePhysics,
  type CharPhysicsPose,
  type PropPhysicsPose,
} from "./physics/simulateStagePhysics";
import {
  simulateSplitStage,
  type SplitPropPose,
} from "./physics/simulateSplitStage";
import {
  cameraStateToCssTransform,
  evaluateCameraFrame,
} from "./camera/evaluateCamera";

const FPS = 30;
const SPLIT_Y = 980;

function toPublicPath(p?: string | null): string | null {
  if (!p) return null;
  const normalized = p.replace(/\\/g, "/");
  if (normalized.startsWith("job/") || normalized.startsWith("assets/")) {
    return staticFile(normalized);
  }
  return staticFile(normalized.replace(/^\/+/, ""));
}

const BAKED_SPRITE_CHARS = new Set<string>();
const VALID_EMOTIONS = new Set(["neutral", "happy", "surprised", "frustrated", "shy", "sigh"]);

function getCharacterSprite(character: string, emotion: string, rms: number, speaking: boolean): string {
  if (BAKED_SPRITE_CHARS.has(character)) {
    const safeEmotion = VALID_EMOTIONS.has(emotion) ? emotion : "neutral";
    const mouth = !speaking || rms < 0.16 ? "closed" : rms < 0.45 ? "mid" : "open";
    return toPublicPath(`assets/sprites/${character}/${safeEmotion}_${mouth}.png`)!;
  }
  if (!speaking || rms < 0.16) {
    return toPublicPath(`assets/chars/${character}_closed.png`)!;
  }
  if (rms < 0.45) {
    return toPublicPath(`assets/chars/${character}_half.png`)!;
  }
  return toPublicPath(`assets/chars/${character}_open.png`)!;
}

const EMOTION_BADGE: Record<string, string> = {
  frustrated: "💢",
  surprised: "❗",
  sigh: "💧",
  shy: "💭",
  happy: "✨",
};

interface ActivePropState extends PropItem {
  enteredAtFrame: number;
  lastUpdatedAtFrame: number;
  exited: boolean;
}

export interface TimelineShot {
  shot: ShotArtifact;
  startFrame: number;
  durationFrames: number;
  audioFrames: number;
}

export function buildTimeline(shots: ShotArtifact[]): {
  items: TimelineShot[];
  totalFrames: number;
} {
  let cursor = 0;
  const items: TimelineShot[] = shots.map((shot) => {
    const audioFrames = Math.max(1, Math.round(shot.duration_sec * FPS));
    const pauseFrames = Math.max(0, Math.round(shot.pause_after * FPS));
    const durationFrames = Math.max(15, audioFrames + pauseFrames);
    const item: TimelineShot = {
      shot,
      startFrame: cursor,
      durationFrames,
      audioFrames,
    };
    cursor += durationFrames;
    return item;
  });
  return { items, totalFrames: Math.max(30, cursor) };
}

function easeOutCubic(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return 1 - Math.pow(1 - c, 3);
}

interface CharTransition {
  enterProgress: number; // 0 -> 1 on appear / character swap
  focusProgress: number; // 0 (listening) -> 1 (speaking), smoothly interpolated
  isExiting?: boolean;
  exitProgress?: number; // 0 -> 1 on exit
}

const CharacterView: React.FC<{
  slot: StageSlot;
  side: "left" | "right" | "center";
  rms: number;
  localFrame: number;
  dynamicSrc?: string | null;
  dynamicVideoSrc?: string | null;
  physicsPose?: CharPhysicsPose;
  splitMode?: boolean;
  transition?: CharTransition;
}> = ({
  slot,
  side,
  rms,
  localFrame,
  dynamicSrc,
  dynamicVideoSrc,
  physicsPose,
  splitMode,
  transition,
}) => {
  const bobY = slot.speaking && !dynamicSrc && !dynamicVideoSrc ? -Math.round(rms * 14) : 0;
  const focusT = transition ? transition.focusProgress : slot.speaking ? 1 : 0;
  const enterT = transition ? transition.enterProgress : 1;
  const exitT = transition?.isExiting ? transition.exitProgress ?? 0 : 0;
  const sideDir = side === "left" ? -1 : side === "right" ? 1 : 0;

  // Smooth speaker-focus scale & gentle lift instead of 1-frame snap
  const focusScale = 0.975 + focusT * 0.035;
  const focusLiftY = -focusT * 6;
  const enterSlideX = sideDir * (1 - enterT) * 48;
  const exitSlideX = transition?.isExiting ? sideDir * exitT * 36 : 0;
  const enterScale = 0.95 + enterT * 0.05;
  const opacity = transition?.isExiting ? Math.max(0, 1 - exitT) : enterT;

  const scaleBounce = focusScale * enterScale * (slot.speaking ? 1 + rms * 0.02 : 1);
  const isDynamic = Boolean(dynamicSrc || dynamicVideoSrc);
  const isBaked = !isDynamic && BAKED_SPRITE_CHARS.has(slot.character) && !slot.image;

  const xPos = splitMode
    ? side === "left"
      ? "-7%"
      : side === "right"
      ? "40%"
      : "17%"
    : isDynamic
    ? side === "left"
      ? "-2%"
      : side === "right"
      ? "49%"
      : "24%"
    : side === "left"
    ? isBaked
      ? "3%"
      : "6%"
    : side === "right"
    ? isBaked
      ? "48%"
      : "50%"
    : "26%";

  const boxW = splitMode ? 720 : isDynamic ? 565 : isBaked ? 530 : 470;
  const boxH = splitMode ? 1100 : isDynamic ? 790 : isBaked ? 760 : 740;
  const topPx = (isDynamic ? 24 : isBaked ? 30 : 150) + bobY;
  const src =
    dynamicSrc ||
    (slot.image
      ? toPublicPath(slot.image)!
      : getCharacterSprite(slot.character, slot.emotion, rms, slot.speaking));
  const badge = !splitMode && !slot.speaking ? EMOTION_BADGE[slot.emotion] : undefined;

  const dx = (physicsPose?.dx ?? 0) + enterSlideX + exitSlideX;
  const dy = (physicsPose?.dy ?? 0) + focusLiftY;
  const angleDeg = physicsPose?.angleDeg ?? 0;
  const sx = (physicsPose?.scaleX ?? 1) * scaleBounce;
  const sy = (physicsPose?.scaleY ?? 1) * scaleBounce;

  const brightness = 0.88 + focusT * 0.12;
  const shadowAlpha = (0.19 + focusT * 0.10).toFixed(2);
  const shadowBlur = Math.round(16 + focusT * 8);

  const posStyle: React.CSSProperties = splitMode
    ? { left: xPos, bottom: -68 + bobY }
    : { left: xPos, top: topPx };

  return (
    <div
      style={{
        position: "absolute",
        ...posStyle,
        width: boxW,
        height: boxH,
        opacity,
        transform: `translate(${dx}px, ${dy}px) rotate(${angleDeg}deg) scale(${sx}, ${sy})`,
        transformOrigin: "bottom center",
        display: "flex",
        justifyContent: "center",
        alignItems: "flex-end",
        filter: `brightness(${brightness.toFixed(3)}) drop-shadow(0 10px ${shadowBlur}px rgba(0,0,0,${shadowAlpha}))`,
      }}
    >
      {dynamicVideoSrc ? (
        <OffthreadVideo
          src={dynamicVideoSrc}
          transparent
          style={{
            maxWidth: "100%",
            maxHeight: "100%",
            objectFit: "contain",
          }}
        />
      ) : (
        <Img
          src={src}
          style={{
            maxWidth: "100%",
            maxHeight: "100%",
            objectFit: "contain",
          }}
        />
      )}
      {badge && (
        <div
          style={{
            position: "absolute",
            top: (splitMode ? 120 : 40) + Math.sin(localFrame * 0.25) * 6,
            right: side === "left" ? 45 : 35,
            fontSize: 56,
            textShadow: "0 4px 10px rgba(0,0,0,0.35)",
          }}
        >
          {badge}
        </div>
      )}
    </div>
  );
};

const PropView: React.FC<{ prop: ActivePropState; frame: number; fps: number }> = ({
  prop,
  frame,
  fps,
}) => {
  if (prop.exited || !prop.image) return null;
  const age = Math.max(0, frame - prop.lastUpdatedAtFrame);
  const spr = spring({ frame: age, fps, config: { damping: 12, stiffness: 180 } });

  let tx = 0;
  let ty = 0;
  let sc = prop.scale;
  let rot = 0;

  if (prop.anim === "pop_in") {
    sc *= interpolate(spr, [0, 1], [0.25, 1]);
  } else if (prop.anim === "fly_left") {
    tx = interpolate(spr, [0, 1], [-520, 0]);
  } else if (prop.anim === "fly_right") {
    tx = interpolate(spr, [0, 1], [520, 0]);
  } else if (prop.anim === "swap") {
    sc *= interpolate(spr, [0, 1], [1.28, 1]);
    rot = age < 14 ? Math.sin(age * 1.4) * 7 : 0;
  } else if (prop.anim === "shake") {
    tx = age < 18 ? Math.sin(age * 1.8) * 14 : 0;
  }

  const [nx, ny] = prop.pos;
  const leftPx = Math.round(nx * 1080);
  const topPx = Math.round(ny * 1920);

  return (
    <div
      style={{
        position: "absolute",
        left: leftPx,
        top: topPx,
        transform: `translate(-50%, -50%) translate(${tx}px, ${ty}px) scale(${sc}) rotate(${rot}deg)`,
        pointerEvents: "none",
        filter: "drop-shadow(0 10px 18px rgba(0,0,0,0.28))",
      }}
    >
      <Img
        src={toPublicPath(prop.image)!}
        style={{ maxWidth: 680, maxHeight: 420, objectFit: "contain" }}
      />
    </div>
  );
};

const PhysicsPropView: React.FC<{ prop: PropPhysicsPose }> = ({ prop }) => {
  if (prop.opacity <= 0.01) return null;

  return (
    <div
      style={{
        position: "absolute",
        left: prop.x,
        top: prop.y,
        opacity: prop.opacity,
        transform: `translate(-50%, -50%) scale(${prop.scale}) rotate(${prop.angleDeg}deg)`,
        pointerEvents: "none",
        filter: "drop-shadow(0 10px 18px rgba(0,0,0,0.28))",
      }}
    >
      <Img
        src={toPublicPath(prop.image)!}
        style={{ maxWidth: 460, maxHeight: 360, objectFit: "contain" }}
      />
    </div>
  );
};

const TheaterBackground: React.FC<{ preset?: string | null }> = ({ preset }) => {
  const mode = preset || "notebook";

  if (mode === "street_alley" || mode === "sunny_street" || mode === "studio_corridor") {
    return (
      <div style={{ position: "absolute", inset: 0, overflow: "hidden", backgroundColor: "#F5EFE6" }}>
        <Img
          src={staticFile(`assets/bg/${mode}.png`)}
          style={{ width: "100%", height: "100%", objectFit: "cover" }}
        />
      </div>
    );
  }

  if (mode === "chuni_purple") {
    const rays = Array.from({ length: 36 }, (_, i) => i * 10);
    return (
      <div
        style={{
          position: "absolute",
          inset: 0,
          background:
            "radial-gradient(circle at 50% 42%, #4B1D63 0%, #2B103E 52%, #150722 100%)",
          overflow: "hidden",
        }}
      >
        <svg
          width="1080"
          height="940"
          viewBox="0 0 1080 940"
          style={{ position: "absolute", inset: 0, opacity: 0.42 }}
        >
          <g transform="translate(540, 340)">
            {rays.map((deg) => (
              <polygon
                key={deg}
                points="0,0 -22,-800 22,-800"
                fill={deg % 20 === 0 ? "#E4B5FF" : "#9E4CE0"}
                opacity={deg % 20 === 0 ? 0.35 : 0.22}
                transform={`rotate(${deg})`}
              />
            ))}
          </g>
        </svg>
        <div
          style={{
            position: "absolute",
            inset: 0,
            boxShadow: "inset 0 0 120px rgba(8, 2, 16, 0.85)",
          }}
        />
      </div>
    );
  }

  if (mode === "warm_sun") {
    return (
      <div
        style={{
          position: "absolute",
          inset: 0,
          background:
            "linear-gradient(145deg, #FFFDF4 0%, #FFF2D0 50%, #FBE0A8 100%)",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            position: "absolute",
            top: -120,
            left: -80,
            width: 340,
            height: 1200,
            background: "linear-gradient(90deg, rgba(255,255,255,0), rgba(255,250,220,0.48), rgba(255,255,255,0))",
            transform: "rotate(-28deg)",
          }}
        />
        <div
          style={{
            position: "absolute",
            top: -80,
            left: 360,
            width: 260,
            height: 1200,
            background: "linear-gradient(90deg, rgba(255,255,255,0), rgba(255,246,204,0.36), rgba(255,255,255,0))",
            transform: "rotate(-28deg)",
          }}
        />
        <div
          style={{
            position: "absolute",
            right: 110,
            top: 90,
            width: 190,
            height: 190,
            borderRadius: "50%",
            background: "radial-gradient(circle, rgba(255,255,255,0.55) 0%, rgba(255,255,255,0) 70%)",
          }}
        />
        <div
          style={{
            position: "absolute",
            left: 90,
            top: 260,
            width: 130,
            height: 130,
            borderRadius: "50%",
            background: "radial-gradient(circle, rgba(255,244,196,0.6) 0%, rgba(255,244,196,0) 70%)",
          }}
        />
      </div>
    );
  }

  // Default: warm ivory notebook grid paper
  return (
    <div
      style={{
        position: "absolute",
        inset: 0,
        backgroundColor: "#FAF6EE",
        backgroundImage:
          "linear-gradient(to right, rgba(168, 149, 124, 0.16) 1px, transparent 1px), " +
          "linear-gradient(to bottom, rgba(168, 149, 124, 0.16) 1px, transparent 1px)",
        backgroundSize: "34px 34px",
        boxShadow: "inset 0 18px 40px rgba(72, 54, 38, 0.08), inset 0 0 110px rgba(120, 96, 68, 0.08)",
      }}
    />
  );
};

const SplitPropView: React.FC<{ prop: SplitPropPose }> = ({ prop }) => {
  if (prop.opacity <= 0.01) return null;
  const localY = prop.y - SPLIT_Y;
  const transform = `translate(-50%, -50%) scale(${prop.scale * prop.scaleX}, ${prop.scale * prop.scaleY}) rotate(${prop.angleDeg}deg)`;
  const src = toPublicPath(prop.image)!;

  if (prop.style === "polaroid") {
    const isCenter = prop.slot === "center";
    const cardW = isCenter ? 410 : 250;
    const imgH = isCenter ? 280 : 178;
    const padSide = isCenter ? 16 : 12;
    const padBottom = prop.show_caption && prop.caption ? (isCenter ? 54 : 42) : (isCenter ? 28 : 20);
    const tapeColors = ["#F4B6C2", "#B5D8EB", "#E8D2A6", "#C9B6E4"];
    const tapeColor = tapeColors[Math.abs(prop.id.length) % tapeColors.length];

    return (
      <div
        style={{
          position: "absolute",
          left: prop.x,
          top: localY,
          zIndex: prop.zIndex,
          opacity: prop.opacity,
          transform,
          pointerEvents: "none",
        }}
      >
        <div
          style={{
            position: "relative",
            width: cardW,
            padding: `${padSide}px ${padSide}px ${padBottom}px ${padSide}px`,
            backgroundColor: "#FFFDF8",
            borderRadius: 6,
            boxShadow: "0 14px 28px rgba(42, 30, 20, 0.24), 0 2px 6px rgba(42, 30, 20, 0.14)",
            border: "1px solid rgba(180, 165, 145, 0.35)",
          }}
        >
          {/* Translucent Washi Tape at top center */}
          <div
            style={{
              position: "absolute",
              top: -15,
              left: "50%",
              width: isCenter ? 116 : 82,
              height: isCenter ? 30 : 24,
              transform: "translateX(-50%) rotate(-2deg)",
              backgroundColor: tapeColor,
              opacity: 0.78,
              borderRadius: 2,
              boxShadow: "0 2px 4px rgba(0,0,0,0.12)",
            }}
          />
          <div
            style={{
              width: "100%",
              height: imgH,
              overflow: "hidden",
              borderRadius: 3,
              backgroundColor: "#EFEAE0",
              display: "flex",
              justifyContent: "center",
              alignItems: "center",
            }}
          >
            <Img
              src={src}
              style={{
                width: "100%",
                height: "100%",
                objectFit: "cover",
                transform: "scale(1.16)",
              }}
            />
          </div>
          {prop.show_caption && prop.caption && (
            <div
              style={{
                position: "absolute",
                left: 8,
                right: 8,
                bottom: isCenter ? 13 : 10,
                textAlign: "center",
                fontFamily: '"Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif',
                fontSize: isCenter ? 24 : 18,
                fontWeight: 700,
                color: "#4A403A",
                letterSpacing: 1,
                whiteSpace: "nowrap",
                overflow: "hidden",
                textOverflow: "ellipsis",
              }}
            >
              {prop.caption}
            </div>
          )}
        </div>
      </div>
    );
  }

  if (prop.style === "chibi") {
    return (
      <div
        style={{
          position: "absolute",
          left: prop.x,
          top: localY,
          zIndex: prop.zIndex,
          opacity: prop.opacity,
          transform,
          pointerEvents: "none",
          filter: "drop-shadow(0 12px 20px rgba(26, 18, 28, 0.30))",
        }}
      >
        <Img
          src={src}
          style={{ width: 290, height: 290, objectFit: "contain" }}
        />
      </div>
    );
  }

  if (prop.style === "stamp") {
    return (
      <div
        style={{
          position: "absolute",
          left: prop.x,
          top: localY,
          zIndex: prop.zIndex,
          opacity: prop.opacity,
          transform,
          pointerEvents: "none",
          filter: "drop-shadow(0 12px 20px rgba(30, 18, 28, 0.30))",
        }}
      >
        <Img
          src={src}
          style={{ width: 268, height: 268, objectFit: "contain" }}
        />
      </div>
    );
  }

  if (prop.style === "phone_card") {
    return (
      <div
        style={{
          position: "absolute",
          left: prop.x,
          top: localY,
          zIndex: prop.zIndex,
          opacity: prop.opacity,
          transform,
          pointerEvents: "none",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          filter: "drop-shadow(0 14px 24px rgba(28, 22, 36, 0.30))",
        }}
      >
        <Img
          src={src}
          style={{ maxWidth: 360, maxHeight: 400, objectFit: "contain" }}
        />
        {prop.show_caption && prop.caption && (
          <div
            style={{
              marginTop: -6,
              padding: "4px 16px",
              borderRadius: 999,
              backgroundColor: "rgba(38, 32, 48, 0.85)",
              color: "#FFFDF8",
              fontFamily: '"Microsoft YaHei", "PingFang SC", sans-serif',
              fontSize: 20,
              fontWeight: 700,
              letterSpacing: 1,
            }}
          >
            {prop.caption}
          </div>
        )}
      </div>
    );
  }

  // Standard sticker
  return (
    <div
      style={{
        position: "absolute",
        left: prop.x,
        top: localY,
        zIndex: prop.zIndex,
        opacity: prop.opacity,
        transform,
        pointerEvents: "none",
        filter: "drop-shadow(0 10px 18px rgba(36, 28, 20, 0.24))",
      }}
    >
      <Img
        src={src}
        style={{ maxWidth: prop.maxW, maxHeight: prop.maxH, objectFit: "contain" }}
      />
    </div>
  );
};

export const ManzaiStage: React.FC<{ manifest: ManifestData }> = ({ manifest }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const { items, totalFrames } = React.useMemo(() => buildTimeline(manifest.shots), [manifest.shots]);
  const hasDynamicClips = Boolean(manifest.dynamic_clips);
  const isSplitStage = React.useMemo(
    () =>
      manifest.shots.some(
        (s) => Boolean(s.theater_bg) || (s.props || []).some((p) => Boolean(p.slot || p.style))
      ),
    [manifest.shots]
  );

  const physicsTimeline = React.useMemo(
    () => (!isSplitStage && hasDynamicClips ? simulateStagePhysics(items, totalFrames) : null),
    [isSplitStage, hasDynamicClips, items, totalFrames]
  );

  const splitTimeline = React.useMemo(
    () => (isSplitStage ? simulateSplitStage(items, totalFrames) : null),
    [isSplitStage, items, totalFrames]
  );

  // 定位当前帧所属镜头与上一镜头（用于计算人物进退场和说话焦点缓动）
  const activeIdx = Math.max(
    0,
    items.findIndex((it) => frame >= it.startFrame && frame < it.startFrame + it.durationFrames)
  );
  const activeItem = items[activeIdx] || items[items.length - 1];
  const prevItem = activeIdx > 0 ? items[activeIdx - 1] : null;

  const shot = activeItem.shot;
  const localFrame = Math.max(0, frame - activeItem.startFrame);
  const localSec = localFrame / fps;

  const computeTransition = (side: "left" | "right" | "center"): {
    curr?: CharTransition;
    exitingSlot?: StageSlot;
    exitTransition?: CharTransition;
  } => {
    const currSlot = shot.stage?.[side];
    const prevSlot = prevItem?.shot.stage?.[side];
    const ENTER_FRAMES = 10;
    const EXIT_FRAMES = 8;
    const FOCUS_FRAMES = 8;

    let curr: CharTransition | undefined;
    if (currSlot) {
      const hasExplicitSlide =
        currSlot.action === "slide_in_left" || currSlot.action === "slide_in_right";
      const isEntering = !prevSlot || prevSlot.character !== currSlot.character;
      const enterProgress =
        isEntering && !hasExplicitSlide ? easeOutCubic(localFrame / ENTER_FRAMES) : 1;

      const currSpk = Boolean(currSlot.speaking);
      const prevSpk =
        prevSlot && prevSlot.character === currSlot.character ? Boolean(prevSlot.speaking) : false;
      const focusProgress =
        currSpk === prevSpk
          ? currSpk
            ? 1
            : 0
          : currSpk
          ? easeOutCubic(localFrame / FOCUS_FRAMES)
          : 1 - easeOutCubic(localFrame / FOCUS_FRAMES);
      curr = { enterProgress, focusProgress };
    }

    let exitingSlot: StageSlot | undefined;
    let exitTransition: CharTransition | undefined;
    if (!currSlot && prevSlot && localFrame < EXIT_FRAMES) {
      exitingSlot = { ...prevSlot, speaking: false };
      exitTransition = {
        enterProgress: 1,
        focusProgress: 0,
        isExiting: true,
        exitProgress: easeOutCubic(localFrame / EXIT_FRAMES),
      };
    }

    return { curr, exitingSlot, exitTransition };
  };

  const leftTrans = computeTransition("left");
  const rightTrans = computeTransition("right");
  const centerTrans = computeTransition("center");

  // 旧版跨镜头持久化 Props 状态机（仅 !isSplitStage 且无 dynamicClips 时使用）
  const activeProps = React.useMemo(() => {
    if (isSplitStage) return [];
    const map = new Map<string, ActivePropState>();
    for (const it of items) {
      if (it.startFrame > frame) break;
      for (const p of it.shot.props || []) {
        const triggerFrame = it.startFrame + Math.round((p.at_sec || 0) * fps);
        if (frame >= triggerFrame) {
          if (p.anim === "exit") {
            const prev = map.get(p.id);
            if (prev) map.set(p.id, { ...prev, exited: true, lastUpdatedAtFrame: triggerFrame });
          } else {
            const prev = map.get(p.id);
            map.set(p.id, {
              ...p,
              enteredAtFrame: prev ? prev.enteredAtFrame : triggerFrame,
              lastUpdatedAtFrame: triggerFrame,
              exited: false,
            });
          }
        }
      }
    }
    return Array.from(map.values());
  }, [isSplitStage, items, frame, fps]);

  // 计算当前帧嘴型振幅
  const envIdx = Math.min(
    Math.max(0, shot.mouth_envelope.length - 1),
    Math.floor(localSec * (shot.mouth_envelope_fps || 30))
  );
  const rms = localFrame < activeItem.audioFrames ? shot.mouth_envelope[envIdx] ?? 0 : 0;

  // 当前花字短句
  const activeSub =
    shot.subtitle_chunks.find((c) => localSec >= c.start_sec && localSec < c.end_sec) ||
    (localSec < shot.duration_sec ? shot.subtitle_chunks[shot.subtitle_chunks.length - 1] : null);

  // 判断当前帧是否正在播放人声，用于 BGM 自动 Ducking
  const isSpeakingNow = localFrame < activeItem.audioFrames;
  const bgmVolume = isSpeakingNow ? 0.14 : 0.38;

  const bgSrc = toPublicPath(shot.background || manifest.default_bg || "assets/bg/circle_room.png");
  const isComfyClip = shot.visual_mode === "comfy_i2v" || shot.visual_mode === "comfy_lipsync";
  const videoClipSrc = shot.video_clip ? toPublicPath(shot.video_clip) : null;
  const activeSpeakerSide: "left" | "right" | "center" = shot.stage?.left?.speaking
    ? "left"
    : shot.stage?.right?.speaking
    ? "right"
    : "center";
  const cameraState = evaluateCameraFrame(
    shot.camera,
    localFrame,
    activeItem.durationFrames,
    1080,
    SPLIT_Y,
    activeSpeakerSide,
    shot.director
  );
  const cameraTransform = cameraStateToCssTransform(cameraState);

  const getDynamicClipSrc = (side: "left" | "right"): string | null => {
    if (manifest.dynamic_video_tracks) return null;
    const dc = manifest.dynamic_clips;
    if (!dc) return null;
    const key = `${shot.shot_id}_${side}`;
    const info = dc.clips[key];
    if (!info || info.frames <= 0) return null;
    const idx = Math.min(info.frames - 1, Math.max(0, Math.floor(localSec * dc.fps)));
    const clipProj = dc.source_project_id || manifest.project_id;
    return staticFile(`assets/clips/${clipProj}/${key}/f_${String(idx).padStart(3, "0")}.png`);
  };
  const leftVideoTrack = manifest.dynamic_video_tracks?.left ? staticFile(manifest.dynamic_video_tracks.left) : null;
  const rightVideoTrack = manifest.dynamic_video_tracks?.right ? staticFile(manifest.dynamic_video_tracks.right) : null;

  const framePhysics = physicsTimeline ? physicsTimeline[Math.min(frame, physicsTimeline.length - 1)] : null;
  const frameSplit = splitTimeline ? splitTimeline[Math.min(frame, splitTimeline.length - 1)] : null;

  return (
    <AbsoluteFill style={{ backgroundColor: "#1a1718", overflow: "hidden" }}>
      {/* BGM 轨（带人声自动闪避） */}
      {manifest.bgm && toPublicPath(manifest.bgm) && (
        <Audio src={toPublicPath(manifest.bgm)!} loop volume={bgmVolume} />
      )}

      {/* 人声与 SFX 轨 */}
      {items.map((it) => (
        <React.Fragment key={it.shot.shot_id}>
          <Sequence from={it.startFrame} durationInFrames={it.audioFrames}>
            <Audio src={toPublicPath(it.shot.audio_path)!} volume={1.0} />
          </Sequence>
          {(it.shot.sfx || []).map((cue, idx) => {
            const sfxStart = it.startFrame + Math.round((cue.at_sec || 0) * fps);
            return (
              <Sequence key={`${it.shot.shot_id}-sfx-${idx}`} from={sfxStart} durationInFrames={45}>
                <Audio
                  src={staticFile(`assets/sfx/${cue.name}.wav`)}
                  volume={cue.volume ?? 0.85}
                />
              </Sequence>
            );
          })}
        </React.Fragment>
      ))}

      {isComfyClip ? (
        <AbsoluteFill
          style={{
            justifyContent: "center",
            alignItems: "center",
            backgroundColor: "rgba(20, 16, 22, 0.72)",
          }}
        >
          {videoClipSrc ? (
            <OffthreadVideo
              src={videoClipSrc}
              style={{ width: 920, height: 920, objectFit: "contain", borderRadius: 28 }}
            />
          ) : (
            <Img
              src={toPublicPath(shot.image_path || "assets/chars/sora_closed.png")!}
              style={{
                width: 720,
                height: 720,
                objectFit: "contain",
                transform: `scale(${1 + Math.sin(localFrame * 0.15) * 0.03})`,
                filter: "drop-shadow(0 16px 32px rgba(0,0,0,0.45))",
              }}
            />
          )}
        </AbsoluteFill>
      ) : isSplitStage ? (
        <>
          {/* 上半屏：角色演出区 (y = 0 ~ 980px，立绘底边严格藏于分界线后) */}
          <div
            style={{
              position: "absolute",
              top: 0,
              left: 0,
              width: 1080,
              height: SPLIT_Y,
              overflow: "hidden",
              backgroundColor: "#242024",
            }}
          >
            <div
              data-camera-rig="true"
              style={{
                position: "absolute",
                inset: 0,
                width: 1080,
                height: SPLIT_Y,
                transform: cameraTransform,
                transformOrigin: "center center",
                willChange: "transform",
              }}
            >
            {bgSrc && (
              <Img
                src={bgSrc}
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                  objectFit: "cover",
                  filter: "brightness(0.95) saturate(0.92)",
                }}
              />
            )}
            <div
              style={{
                position: "absolute",
                inset: 0,
                background:
                  "linear-gradient(180deg, rgba(20,16,24,0.08) 0%, rgba(20,16,24,0.0) 65%, rgba(20,16,24,0.18) 100%)",
              }}
            />

            {shot.stage?.left && (
              <CharacterView
                slot={shot.stage.left}
                side="left"
                rms={shot.stage.left.speaking ? rms : 0}
                localFrame={localFrame}
                dynamicSrc={getDynamicClipSrc("left")}
                dynamicVideoSrc={leftVideoTrack}
                physicsPose={frameSplit?.left}
                transition={leftTrans.curr}
                splitMode
              />
            )}
            {leftTrans.exitingSlot && (
              <CharacterView
                slot={leftTrans.exitingSlot}
                side="left"
                rms={0}
                localFrame={localFrame}
                dynamicVideoSrc={leftVideoTrack}
                transition={leftTrans.exitTransition}
                splitMode
              />
            )}
            {shot.stage?.right && (
              <CharacterView
                slot={shot.stage.right}
                side="right"
                rms={shot.stage.right.speaking ? rms : 0}
                localFrame={localFrame}
                dynamicSrc={getDynamicClipSrc("right")}
                dynamicVideoSrc={rightVideoTrack}
                physicsPose={frameSplit?.right}
                transition={rightTrans.curr}
                splitMode
              />
            )}
            {rightTrans.exitingSlot && (
              <CharacterView
                slot={rightTrans.exitingSlot}
                side="right"
                rms={0}
                localFrame={localFrame}
                dynamicVideoSrc={rightVideoTrack}
                transition={rightTrans.exitTransition}
                splitMode
              />
            )}
            {shot.stage?.center && (
              <CharacterView
                slot={shot.stage.center}
                side="center"
                rms={shot.stage.center.speaking ? rms : 0}
                localFrame={localFrame}
                transition={centerTrans.curr}
                splitMode
              />
            )}
            {centerTrans.exitingSlot && (
              <CharacterView
                slot={centerTrans.exitingSlot}
                side="center"
                rms={0}
                localFrame={localFrame}
                transition={centerTrans.exitTransition}
                splitMode
              />
            )}
            </div>
          </div>

          {/* 下半屏：独立小剧场区 (y = 980 ~ 1920px) */}
          <div
            style={{
              position: "absolute",
              top: SPLIT_Y,
              left: 0,
              width: 1080,
              height: 1920 - SPLIT_Y,
              overflow: "hidden",
            }}
          >
            <TheaterBackground preset={shot.theater_bg} />
            {frameSplit?.props.map((prop) => (
              <SplitPropView key={prop.key} prop={prop} />
            ))}
          </div>

          {/* 中部分界装饰条 */}
          <div
            style={{
              position: "absolute",
              top: SPLIT_Y - 4,
              left: 0,
              width: 1080,
              height: 8,
              background: "linear-gradient(90deg, #FFFDF9 0%, #F7DCE6 50%, #FFFDF9 100%)",
              boxShadow: "0 4px 14px rgba(32, 22, 28, 0.28)",
              zIndex: 45,
            }}
          />
        </>
      ) : (
        <>
          {/* 旧版 V2.1 / V2.2 单区布局 */}
          {bgSrc && (
            <Img
              src={bgSrc}
              style={{
                position: "absolute",
                width: "100%",
                height: "100%",
                objectFit: "cover",
              }}
            />
          )}

          {shot.stage?.left && (
            <CharacterView
              slot={shot.stage.left}
              side="left"
              rms={shot.stage.left.speaking ? rms : 0}
              localFrame={localFrame}
              dynamicSrc={getDynamicClipSrc("left")}
              physicsPose={framePhysics?.left}
            />
          )}
          {shot.stage?.right && (
            <CharacterView
              slot={shot.stage.right}
              side="right"
              rms={shot.stage.right.speaking ? rms : 0}
              localFrame={localFrame}
              dynamicSrc={getDynamicClipSrc("right")}
              physicsPose={framePhysics?.right}
            />
          )}
          {shot.stage?.center && (
            <CharacterView
              slot={shot.stage.center}
              side="center"
              rms={shot.stage.center.speaking ? rms : 0}
              localFrame={localFrame}
            />
          )}

          {framePhysics
            ? framePhysics.props.map((prop) => <PhysicsPropView key={prop.key} prop={prop} />)
            : activeProps.map((prop) => (
                <PropView key={prop.id} prop={prop} frame={frame} fps={fps} />
              ))}
        </>
      )}

      {/* L4: 底部综艺短句花字 (安全区 y ≈ 1630 ~ 1860px) */}
      {activeSub && (() => {
        const subLen = activeSub.text.length;
        const subFontSize = subLen <= 14 ? 52 : subLen <= 16 ? 48 : 44;
        return (
          <div
            style={{
              position: "absolute",
              left: 36,
              right: 36,
              bottom: 120,
              display: "flex",
              justifyContent: "center",
              alignItems: "center",
              textAlign: "center",
              zIndex: 80,
            }}
          >
            <span
              style={{
                fontFamily: '"Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif',
                fontSize: subFontSize,
                fontWeight: 900,
                lineHeight: 1.25,
                color: "#FFFFFF",
                WebkitTextStroke: "11px #E65D8C",
                paintOrder: "stroke fill",
                filter: "drop-shadow(0 6px 10px rgba(0,0,0,0.45))",
                letterSpacing: 1,
                whiteSpace: subLen <= 18 ? "nowrap" : "normal",
              }}
            >
              {activeSub.text}
            </span>
          </div>
        );
      })()}
    </AbsoluteFill>
  );
};
