import type { PropItem, ShotArtifact } from "../types";

const FPS = 30;

export interface SplitCharPose {
  dx: number;
  dy: number;
  angleDeg: number;
  scaleX: number;
  scaleY: number;
  visible: boolean;
}

export interface SplitPropPose {
  key: string;
  id: string;
  image: string;
  slot: string;
  style: "sticker" | "polaroid" | "stamp" | "phone_card" | "chibi";
  caption?: string | null;
  show_caption?: boolean;
  x: number;
  y: number;
  maxW: number;
  maxH: number;
  zIndex: number;
  angleDeg: number;
  scale: number;
  scaleX: number;
  scaleY: number;
  opacity: number;
}

export interface SplitFrameState {
  left: SplitCharPose;
  right: SplitCharPose;
  props: SplitPropPose[];
}

export interface SplitTimelineItemRef {
  shot: ShotArtifact;
  startFrame: number;
  durationFrames: number;
}

interface SlotSpec {
  x: number;
  y: number;
  maxW: number;
  maxH: number;
  zIndex: number;
}

export const SLOT_SPECS: Record<string, SlotSpec> = {
  center: { x: 540, y: 1305, maxW: 460, maxH: 390, zIndex: 20 },
  left: { x: 225, y: 1320, maxW: 270, maxH: 270, zIndex: 15 },
  right: { x: 855, y: 1320, maxW: 270, maxH: 270, zIndex: 15 },
  badge_tl: { x: 235, y: 1135, maxW: 270, maxH: 270, zIndex: 35 },
  badge_tr: { x: 845, y: 1135, maxW: 270, maxH: 270, zIndex: 35 },
  badge_br: { x: 845, y: 1475, maxW: 270, maxH: 270, zIndex: 35 },
};

function deterministicHash(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 4294967295;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function resolveSlot(prop: PropItem): { name: string; spec: SlotSpec } {
  const s = prop.slot || "";
  if (s && SLOT_SPECS[s]) {
    return { name: s, spec: SLOT_SPECS[s] };
  }
  const [nx, ny] = prop.pos || [0.5, 0.72];
  return {
    name: "custom",
    spec: {
      x: Math.round(nx * 1080),
      y: clamp(Math.round(ny * 1920), 1080, 1520),
      maxW: 360,
      maxH: 300,
      zIndex: 18,
    },
  };
}

function resolveStyle(prop: PropItem): "sticker" | "polaroid" | "stamp" | "phone_card" | "chibi" {
  const st = prop.style;
  if (st === "polaroid" || st === "stamp" || st === "phone_card" || st === "sticker" || st === "chibi") {
    return st;
  }
  return "sticker";
}

function resolvePhysics(prop: PropItem): string {
  const phys = prop.physics || "";
  if (
    phys === "spring_pop" ||
    phys === "drop_settle" ||
    phys === "knock_out" ||
    phys === "burst_ephemeral" ||
    phys === "float_gentle"
  ) {
    return phys;
  }
  if (phys === "drop") return "drop_settle";
  if (phys === "burst") return "burst_ephemeral";
  if (phys === "float_sway") return "float_gentle";
  if (prop.anim === "swap") return "knock_out";
  return "spring_pop";
}

/**
 * Deterministic 30fps V2.3 split-stage simulator:
 *  - L2 Character: 1D horizontal spring-collision (dx + subtle rotate; dy locked near divider so bottom cut edge is never exposed).
 *  - L3 Props: 6-slot zero-jitter spring / drop_settle / knock_out / burst_ephemeral (strict 1.4s TTL + cleared on shot change).
 */
export function simulateSplitStage(
  items: SplitTimelineItemRef[],
  totalFrames: number
): SplitFrameState[] {
  // --- L2 1D Character State ---
  let lDx = 0;
  let lVx = 0;
  let lAng = 0;
  let lTargetDx = 0;
  let lHopAge = -1;

  let rDx = 0;
  let rVx = 0;
  let rAng = 0;
  let rTargetDx = 0;
  let rHopAge = -1;

  const charTriggers = new Map<
    number,
    Array<{ side: "left" | "right"; action: string; prep?: boolean }>
  >();

  interface LiveProp {
    key: string;
    id: string;
    image: string;
    slotName: string;
    spec: SlotSpec;
    style: "sticker" | "polaroid" | "stamp" | "phone_card" | "chibi";
    caption?: string | null;
    showCaption: boolean;
    baseScale: number;
    baseTiltDeg: number;
    physics: string;
    bornFrame: number;
    variantIdx: number;
    totalVariants: number;
    seed: number;
    isEphemeral: boolean;
    dyingSinceFrame: number | null;
    dyingOriginX: number;
    dyingOriginY: number;
    dyingBaseAngle: number;
  }

  const activeProps = new Map<string, LiveProp>();
  const dyingProps: LiveProp[] = [];
  const propEvents = new Map<number, Array<{ shotId: string; prop: PropItem }>>();
  const shotStartFrames = new Set<number>();

  for (const it of items) {
    shotStartFrames.add(it.startFrame);
    for (const side of ["left", "right"] as const) {
      const slot = it.shot.stage?.[side];
      if (!slot?.action || slot.action === "idle") continue;
      if (slot.action === "slide_in_right" || slot.action === "slide_in_left") {
        const startList = charTriggers.get(it.startFrame) || [];
        startList.push({ side, action: slot.action, prep: true });
        charTriggers.set(it.startFrame, startList);
      }
      const actFrame = it.startFrame + Math.round((slot.action_at_sec ?? 0.2) * FPS);
      const list = charTriggers.get(actFrame) || [];
      list.push({ side, action: slot.action });
      charTriggers.set(actFrame, list);
    }
    for (const p of it.shot.props || []) {
      const trigFrame = it.startFrame + Math.round((p.at_sec || 0) * FPS);
      const list = propEvents.get(trigFrame) || [];
      list.push({ shotId: it.shot.shot_id, prop: p });
      propEvents.set(trigFrame, list);
    }
  }

  const timeline: SplitFrameState[] = [];

  for (let frame = 0; frame < totalFrames; frame++) {
    // Shot boundary: reset lean targets & force-clear any remaining ephemeral burst fragments
    if (shotStartFrames.has(frame)) {
      const starting = items.find((it) => it.startFrame === frame);
      if (starting) {
        lTargetDx = starting.shot.stage?.left?.action === "lean_in" ? 26 : 0;
        rTargetDx = starting.shot.stage?.right?.action === "lean_in" ? -26 : 0;
      }
      for (const [k, lp] of Array.from(activeProps.entries())) {
        if (lp.isEphemeral) {
          activeProps.delete(k);
        }
      }
    }

    // 1. Apply L2 Character Triggers
    for (const trig of charTriggers.get(frame) || []) {
      const isLeft = trig.side === "left";
      if (trig.prep) {
        if (trig.action === "slide_in_right" && !isLeft) {
          rDx = 420;
          rVx = 0;
          rAng = -5;
        } else if (trig.action === "slide_in_left" && isLeft) {
          lDx = -420;
          lVx = 0;
          lAng = 5;
        }
        continue;
      }
      if (trig.action === "slide_in_right" && !isLeft) {
        rVx = -52;
        rAng = -4.5;
      } else if (trig.action === "slide_in_left" && isLeft) {
        lVx = 52;
        lAng = 4.5;
      } else if (trig.action === "lunge_left") {
        if (!isLeft) {
          rVx = -34;
          rAng = -3.8;
        } else {
          lVx = -24;
          lAng = -3.2;
        }
      } else if (trig.action === "lunge_right") {
        if (isLeft) {
          lVx = 34;
          lAng = 3.8;
        } else {
          rVx = 24;
          rAng = 3.2;
        }
      } else if (trig.action === "recoil_back") {
        if (isLeft) {
          lVx = -26;
          lAng = -3.5;
        } else {
          rVx = 26;
          rAng = 3.5;
        }
      } else if (trig.action === "hop_excited") {
        if (isLeft) lHopAge = 0;
        else rHopAge = 0;
      } else if (trig.action === "lean_in") {
        if (isLeft) {
          lTargetDx = 26;
          lVx += 8;
        } else {
          rTargetDx = -26;
          rVx -= 8;
        }
      }
    }

    // Damped spring physics (1D horizontal)
    const kSpring = 0.085;
    const damping = 0.78;
    lVx = (lVx + (lTargetDx - lDx) * kSpring) * damping;
    rVx = (rVx + (rTargetDx - rDx) * kSpring) * damping;
    lDx += lVx;
    rDx += rVx;

    // 1D elastic collision when characters push close together
    // Home centers are roughly left=270, right=810 -> distance=540; threshold=430 -> lDx - rDx > 110
    const overlap = lDx - rDx - 110;
    if (overlap > 0) {
      const push = overlap * 0.5;
      lDx -= push;
      rDx += push;
      const avgV = (lVx + rVx) * 0.5;
      const relV = lVx - rVx;
      if (relV > 0) {
        lVx = avgV - relV * 0.55;
        rVx = avgV + relV * 0.55;
        lAng -= 2.2;
        rAng += 2.2;
      }
    }

    // Clamp extreme bounds
    lDx = clamp(lDx, -140, 220);
    rDx = clamp(rDx, -220, 440);

    // Smooth angle coupled to horizontal velocity & snap dead-still when settled
    lAng = lAng * 0.76 + lVx * 0.085;
    rAng = rAng * 0.76 + rVx * 0.085;

    if (Math.abs(lDx - lTargetDx) < 0.25 && Math.abs(lVx) < 0.15) {
      lDx = lTargetDx;
      lVx = 0;
    }
    if (Math.abs(lAng) < 0.08 && lVx === 0) lAng = 0;

    if (Math.abs(rDx - rTargetDx) < 0.25 && Math.abs(rVx) < 0.15) {
      rDx = rTargetDx;
      rVx = 0;
    }
    if (Math.abs(rAng) < 0.08 && rVx === 0) rAng = 0;

    // Hop stays strictly upward (<= 0) so bottom edge stays behind y=980 divider
    let lDy = 0;
    let lSx = 1;
    let lSy = 1;
    if (lHopAge >= 0) {
      const t = lHopAge / 14;
      if (t <= 1) {
        lDy = -Math.sin(t * Math.PI) * 28;
        const sq = t < 0.15 ? 0.035 : 0;
        lSx = 1 + sq;
        lSy = 1 - sq;
        lHopAge++;
      } else {
        lHopAge = -1;
      }
    }
    let rDy = 0;
    let rSx = 1;
    let rSy = 1;
    if (rHopAge >= 0) {
      const t = rHopAge / 14;
      if (t <= 1) {
        rDy = -Math.sin(t * Math.PI) * 28;
        const sq = t < 0.15 ? 0.035 : 0;
        rSx = 1 + sq;
        rSy = 1 - sq;
        rHopAge++;
      } else {
        rHopAge = -1;
      }
    }

    // 2. Apply L3 Prop Events
    for (const ev of propEvents.get(frame) || []) {
      const p = ev.prop;
      if (p.anim === "exit") {
        for (const [k, lp] of Array.from(activeProps.entries())) {
          if (lp.id === p.id) activeProps.delete(k);
        }
        continue;
      }
      if (!p.image) continue;

      const phys = resolvePhysics(p);
      const { name: slotName, spec } = resolveSlot(p);
      const style = resolveStyle(p);

      // Handle knock_out / swap: launch existing prop with same id off-screen on a parabola
      if ((p.anim === "swap" || phys === "knock_out") && activeProps.has(p.id)) {
        const old = activeProps.get(p.id)!;
        old.dyingSinceFrame = frame;
        old.dyingOriginX = old.spec.x;
        old.dyingOriginY = old.spec.y;
        old.dyingBaseAngle = old.baseTiltDeg;
        dyingProps.push(old);
        activeProps.delete(p.id);
      } else {
        for (const [k, lp] of Array.from(activeProps.entries())) {
          if (lp.id === p.id) activeProps.delete(k);
        }
      }

      const count = phys === "burst_ephemeral" ? Math.max(1, p.count || 3) : 1;
      const isEphemeral = phys === "burst_ephemeral";

      for (let c = 0; c < count; c++) {
        const key = count > 1 ? `${ev.shotId}:${p.id}#${c}` : p.id;
        const seed = deterministicHash(`${ev.shotId}:${p.id}:${c}`);
        // Subtle deterministic tilt for polaroid / stamp cards
        const baseTiltDeg =
          style === "polaroid"
            ? (seed - 0.5) * 6.0
            : style === "stamp" || style === "chibi"
            ? (slotName === "badge_tl" ? -5 : 4)
            : 0;

        activeProps.set(key, {
          key,
          id: p.id,
          image: p.image,
          slotName,
          spec,
          style,
          caption: p.caption,
          showCaption: Boolean(p.show_caption),
          baseScale: p.scale || 1.0,
          baseTiltDeg: Math.round(baseTiltDeg * 10) / 10,
          physics: phys,
          bornFrame: frame,
          variantIdx: c,
          totalVariants: count,
          seed,
          isEphemeral,
          dyingSinceFrame: null,
          dyingOriginX: spec.x,
          dyingOriginY: spec.y,
          dyingBaseAngle: baseTiltDeg,
        });
      }
    }

    // Remove expired ephemeral fragments (strict 1.4s = 42 frames)
    for (const [k, lp] of Array.from(activeProps.entries())) {
      if (lp.isEphemeral && frame - lp.bornFrame >= 42) {
        activeProps.delete(k);
      }
    }

    // Remove finished dying knock-out props (20 frames)
    for (let i = dyingProps.length - 1; i >= 0; i--) {
      const dp = dyingProps[i];
      if (dp.dyingSinceFrame !== null && frame - dp.dyingSinceFrame >= 20) {
        dyingProps.splice(i, 1);
      }
    }

    // 3. Evaluate exact zero-jitter frame poses
    const frameProps: SplitPropPose[] = [];

    for (const lp of activeProps.values()) {
      const age = Math.max(0, frame - lp.bornFrame);
      let x = lp.spec.x;
      let y = lp.spec.y;
      let angleDeg = lp.baseTiltDeg;
      let scale = lp.baseScale;
      let scaleX = 1;
      let scaleY = 1;
      let opacity = 1;

      if (lp.physics === "spring_pop") {
        if (age < 22) {
          const t = age / 22;
          // Under-damped spring curve converging cleanly to 1 at t=1
          const settle = 1 - Math.exp(-6.2 * t) * Math.cos(10.2 * t);
          scale = lp.baseScale * (0.38 + 0.62 * settle);
          const squash = Math.exp(-7.0 * t) * Math.sin(13.0 * t) * 0.1;
          scaleX = 1 + squash;
          scaleY = 1 - squash;
          y = lp.spec.y + (1 - settle) * 18;
          opacity = Math.min(1, age / 4);
        }
      } else if (lp.physics === "drop_settle") {
        if (age < 22) {
          if (age < 8) {
            const p = age / 8;
            y = lp.spec.y - 230 * (1 - p * p);
            opacity = Math.min(1, age / 3);
          } else if (age < 15) {
            const p = (age - 8) / 7;
            y = lp.spec.y - Math.sin(p * Math.PI) * 38;
            const sq = p < 0.25 ? (1 - p / 0.25) * 0.11 : 0;
            scaleX = 1 + sq;
            scaleY = 1 - sq;
          } else {
            const p = (age - 15) / 7;
            y = lp.spec.y - Math.sin(p * Math.PI) * 11;
          }
        }
      } else if (lp.physics === "knock_out") {
        if (age < 18) {
          const t = age / 18;
          const ease = 1 - Math.pow(1 - t, 3);
          x = lp.spec.x + (1 - ease) * 360;
          angleDeg = lp.baseTiltDeg + (1 - ease) * 10;
          scale = lp.baseScale * (0.85 + 0.15 * ease);
          opacity = Math.min(1, age / 3);
        }
      } else if (lp.physics === "burst_ephemeral") {
        const t = age / 42;
        const spread = lp.variantIdx - (lp.totalVariants - 1) / 2;
        const vx = spread * 78 + (lp.seed - 0.5) * 36;
        const vy = -115 - (lp.variantIdx % 2) * 48;
        const g = 340;
        x = lp.spec.x + vx * Math.min(t, 0.85);
        y = clamp(lp.spec.y - 20 + vy * t + g * t * t, 1040, 1560);
        angleDeg = (spread === 0 ? 1 : Math.sign(spread)) * age * 4.2 + (lp.seed - 0.5) * 20;
        scale = lp.baseScale * (0.85 + 0.15 * Math.min(1, age / 6));
        opacity = age < 28 ? 1 : clamp(1 - (age - 28) / 14, 0, 1);
      } else if (lp.physics === "float_gentle") {
        y = lp.spec.y + Math.sin(age * 0.08) * 8;
        angleDeg = lp.baseTiltDeg + Math.sin(age * 0.06) * 1.8;
      }

      frameProps.push({
        key: lp.key,
        id: lp.id,
        image: lp.image,
        slot: lp.slotName,
        style: lp.style,
        caption: lp.caption,
        show_caption: lp.showCaption,
        x: Math.round(x * 10) / 10,
        y: Math.round(y * 10) / 10,
        maxW: lp.spec.maxW,
        maxH: lp.spec.maxH,
        zIndex: lp.spec.zIndex,
        angleDeg: Math.round(angleDeg * 10) / 10,
        scale: Math.round(scale * 1000) / 1000,
        scaleX: Math.round(scaleX * 1000) / 1000,
        scaleY: Math.round(scaleY * 1000) / 1000,
        opacity: Math.round(opacity * 1000) / 1000,
      });
    }

    // Dying knock_out props launched out to the left on a crisp parabola
    for (const dp of dyingProps) {
      if (dp.dyingSinceFrame === null) continue;
      const t = frame - dp.dyingSinceFrame;
      const x = dp.dyingOriginX - 36 * t;
      const y = dp.dyingOriginY - 18 * t + 1.45 * t * t;
      const angleDeg = dp.dyingBaseAngle - 13 * t;
      const opacity = clamp(1 - Math.max(0, t - 10) / 10, 0, 1);
      frameProps.push({
        key: `${dp.key}__ko_${dp.dyingSinceFrame}`,
        id: dp.id,
        image: dp.image,
        slot: dp.slotName,
        style: dp.style,
        caption: dp.caption,
        show_caption: dp.showCaption,
        x: Math.round(x * 10) / 10,
        y: Math.round(y * 10) / 10,
        maxW: dp.spec.maxW,
        maxH: dp.spec.maxH,
        zIndex: dp.spec.zIndex + 5,
        angleDeg: Math.round(angleDeg * 10) / 10,
        scale: dp.baseScale,
        scaleX: 1,
        scaleY: 1,
        opacity: Math.round(opacity * 1000) / 1000,
      });
    }

    frameProps.sort((a, b) => a.zIndex - b.zIndex);

    timeline.push({
      left: {
        dx: Math.round(lDx * 10) / 10,
        dy: Math.round(lDy * 10) / 10,
        angleDeg: Math.round(lAng * 10) / 10,
        scaleX: Math.round(lSx * 1000) / 1000,
        scaleY: Math.round(lSy * 1000) / 1000,
        visible: true,
      },
      right: {
        dx: Math.round(rDx * 10) / 10,
        dy: Math.round(rDy * 10) / 10,
        angleDeg: Math.round(rAng * 10) / 10,
        scaleX: Math.round(rSx * 1000) / 1000,
        scaleY: Math.round(rSy * 1000) / 1000,
        visible: true,
      },
      props: frameProps,
    });
  }

  return timeline;
}
