import React from "react";
import {
  AbsoluteFill,
  Audio,
  Img,
  OffthreadVideo,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { DirectorCue, ManifestData, ShotArtifact, StageSlot } from "./types";
import {
  cameraStateToCssTransform,
  evaluateCameraFrame,
  resolveCameraSpec,
} from "./camera/evaluateCamera";

const FPS = 30;

export interface GalgameTimelineItem {
  shot: ShotArtifact;
  startFrame: number;
  durationFrames: number;
}

export function buildGalgameTimeline(shots: ShotArtifact[]): {
  items: GalgameTimelineItem[];
  totalFrames: number;
} {
  const items: GalgameTimelineItem[] = [];
  let cursorSec = 0;

  for (let i = 0; i < shots.length; i += 1) {
    const shot = shots[i];
    const startSec =
      typeof shot.timeline_start_sec === "number"
        ? shot.timeline_start_sec
        : Math.max(0, cursorSec - (shot.overlap_sec || 0));
    const totalShotSec = Math.max(
      0.5,
      shot.duration_sec + shot.pause_after + (shot.dead_air_sec || 0)
    );
    const startFrame = Math.round(startSec * FPS);
    const durationFrames = Math.max(15, Math.round(totalShotSec * FPS));
    items.push({ shot, startFrame, durationFrames });
    cursorSec = Math.max(cursorSec, startSec + totalShotSec);
  }

  return {
    items,
    totalFrames: Math.max(30, Math.round(cursorSec * FPS)),
  };
}

function toPublicPath(p?: string | null): string | null {
  if (!p) return null;
  if (p.startsWith("http://") || p.startsWith("https://")) return p;
  return staticFile(p.replace(/^\/+/, ""));
}

function pickMouth(rms: number, speaking: boolean): "closed" | "mid" | "open" {
  if (!speaking || rms < 0.08) return "closed";
  if (rms < 0.32) return "mid";
  return "open";
}

function findCue(cues: DirectorCue[] | undefined, type: DirectorCue["type"]): DirectorCue | undefined {
  return cues?.find((c) => c.type === type);
}

const GalgameCharacter: React.FC<{
  slot: StageSlot;
  side: "left" | "right" | "center";
  rms: number;
}> = ({ slot, side, rms }) => {
  const frame = useCurrentFrame();
  const fadeIn = interpolate(frame, [0, 8], [0, 1], { extrapolateRight: "clamp" });
  const mouth = pickMouth(rms, slot.speaking);
  const imgPath =
    toPublicPath(slot.image) ||
    toPublicPath(`assets/chars/${slot.character}_${mouth}.png`);

  const zoom = slot.speaking ? 1.04 : 0.96;
  const brightness = slot.speaking ? 1.0 : 0.78;

  const positionStyle: React.CSSProperties =
    side === "left"
      ? { left: "14%" }
      : side === "right"
        ? { right: "14%" }
        : { left: "50%", transform: `translateX(-50%) scale(${zoom})` };

  if (!imgPath) return null;

  return (
    <Img
      src={imgPath}
      style={{
        position: "absolute",
        bottom: 140,
        height: 760,
        objectFit: "contain",
        opacity: fadeIn,
        filter: `brightness(${brightness}) drop-shadow(0 12px 28px rgba(0,0,0,0.35))`,
        transform:
          side === "center"
            ? `translateX(-50%) scale(${zoom})`
            : `scale(${zoom})`,
        transformOrigin: "bottom center",
        transition: "transform 120ms ease-out",
        ...positionStyle,
      }}
    />
  );
};

const GalgameShotView: React.FC<{
  shot: ShotArtifact;
  durationFrames: number;
  defaultBg?: string | null;
}> = ({ shot, durationFrames, defaultBg }) => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();
  const sec = frame / fps;
  const envIdx = Math.min(
    Math.max(0, Math.floor(sec * (shot.mouth_envelope_fps || 30))),
    Math.max(0, shot.mouth_envelope.length - 1)
  );
  const rms = shot.mouth_envelope[envIdx] ?? 0;

  const bgSrc = toPublicPath(shot.background || defaultBg || "assets/bg/bg_studio.png");
  const closeUpCue = findCue(shot.director, "close_up");
  const deadAirCue = findCue(shot.director, "dead_air");
  const resolvedCam = resolveCameraSpec(shot.camera, shot.director);
  const activeSpeakerSide: "left" | "right" | "center" = shot.stage?.left?.speaking
    ? "left"
    : shot.stage?.right?.speaking
    ? "right"
    : "center";
  const cameraState = evaluateCameraFrame(
    shot.camera,
    frame,
    durationFrames,
    width || 1920,
    height || 1080,
    activeSpeakerSide,
    shot.director
  );
  const cameraTransform = cameraStateToCssTransform(cameraState);
  const isTightFraming = resolvedCam.framing !== "wide" || Boolean(closeUpCue);
  const activeChunk =
    shot.subtitle_chunks.find((c) => sec >= c.start_sec && sec <= c.end_sec) ||
    shot.subtitle_chunks[shot.subtitle_chunks.length - 1];
  const displayText = activeChunk ? activeChunk.text : shot.text;
  const isDeadAir = Boolean(deadAirCue && sec >= shot.duration_sec);

  return (
    <AbsoluteFill style={{ backgroundColor: "#141824", overflow: "hidden" }}>
      {/* Camera Rig: wraps backdrop + character sprites only; dialog box & badges stay static */}
      <div
        data-camera-rig="true"
        style={{
          position: "absolute",
          inset: 0,
          transform: cameraTransform,
          transformOrigin: "center center",
          willChange: "transform",
        }}
      >
        {/* Full-screen backdrop or ComfyUI I2V climax clip */}
        {shot.video_clip ? (
          <OffthreadVideo
            src={toPublicPath(shot.video_clip)!}
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
        ) : bgSrc ? (
          <Img
            src={bgSrc}
            style={{
              width: "100%",
              height: "100%",
              objectFit: "cover",
              filter: isTightFraming ? "blur(3px) brightness(0.92)" : "none",
            }}
          />
        ) : null}

        {/* Characters */}
        {shot.stage?.left && (
          <GalgameCharacter slot={shot.stage.left} side="left" rms={rms} />
        )}
        {shot.stage?.right && (
          <GalgameCharacter slot={shot.stage.right} side="right" rms={rms} />
        )}
        {shot.stage?.center && (
          <GalgameCharacter slot={shot.stage.center} side="center" rms={rms} />
        )}
      </div>

      {/* Dead-air subtle badge */}
      {isDeadAir && (
        <div
          style={{
            position: "absolute",
            top: 48,
            right: 64,
            padding: "10px 22px",
            borderRadius: 999,
            background: "rgba(20, 24, 34, 0.78)",
            color: "#ffd166",
            fontSize: 28,
            fontWeight: 700,
          }}
        >
          {deadAirCue?.effect === "sweat_drop" ? "……（冷场）" : "……"}
        </div>
      )}

      {/* Translucent Galgame dialogue box */}
      <div
        style={{
          position: "absolute",
          left: 84,
          right: 84,
          bottom: 42,
          minHeight: 210,
          padding: "30px 44px 28px",
          borderRadius: 20,
          background: "linear-gradient(180deg, rgba(16, 22, 36, 0.80), rgba(12, 16, 28, 0.90))",
          border: "2px solid rgba(255, 255, 255, 0.24)",
          boxShadow: "0 18px 48px rgba(0, 0, 0, 0.45)",
          backdropFilter: "blur(10px)",
          color: "#f4f7fb",
          fontFamily: '"Microsoft YaHei", "PingFang SC", sans-serif',
        }}
      >
        <div
          style={{
            position: "absolute",
            top: -26,
            left: 36,
            padding: "6px 26px",
            borderRadius: 12,
            background: "linear-gradient(135deg, #6c8cff, #4cc9a6)",
            color: "#ffffff",
            fontSize: 28,
            fontWeight: 800,
            letterSpacing: 1,
          }}
        >
          {shot.display_name}
        </div>
        <div style={{ fontSize: 42, lineHeight: 1.5, fontWeight: 600, marginTop: 10 }}>
          {displayText}
        </div>
      </div>

      <Audio src={toPublicPath(shot.audio_path) || ""} />
    </AbsoluteFill>
  );
};

export const GalgameStage: React.FC<{ manifest: ManifestData }> = ({ manifest }) => {
  const { items } = buildGalgameTimeline(manifest.shots);

  return (
    <AbsoluteFill>
      {items.map(({ shot, startFrame, durationFrames }) => (
        <Sequence key={shot.shot_id} from={startFrame} durationInFrames={durationFrames}>
          <GalgameShotView shot={shot} durationFrames={durationFrames} defaultBg={manifest.default_bg} />
        </Sequence>
      ))}
    </AbsoluteFill>
  );
};
