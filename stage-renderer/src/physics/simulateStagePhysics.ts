import Matter from "matter-js";
import type { PropItem, ShotArtifact } from "../types";

const FPS = 30;
const FIXED_DT = 1000 / FPS;

export interface CharPhysicsPose {
  dx: number;
  dy: number;
  angleDeg: number;
  scaleX: number;
  scaleY: number;
  visible: boolean;
}

export interface PropPhysicsPose {
  key: string;
  id: string;
  image: string;
  x: number;
  y: number;
  angleDeg: number;
  scale: number;
  opacity: number;
}

export interface FramePhysicsState {
  left: CharPhysicsPose;
  right: CharPhysicsPose;
  props: PropPhysicsPose[];
}

export interface TimelineItemRef {
  shot: ShotArtifact;
  startFrame: number;
  durationFrames: number;
}

function deterministicHash(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 4294967295;
}

const DEFAULT_CHAR_POSE: CharPhysicsPose = {
  dx: 0,
  dy: 0,
  angleDeg: 0,
  scaleX: 1,
  scaleY: 1,
  visible: true,
};

/**
 * Deterministic offline Matter.js simulation for both:
 *  - L2 Character rigid-body interactions (calm during idle, real momentum collision on action triggers)
 *  - L3 Lower-half prop sandbox (drop, launch_left/right knock-away, pop_bounce, burst, float_sway)
 */
export function simulateStagePhysics(
  items: TimelineItemRef[],
  totalFrames: number
): FramePhysicsState[] {
  // --- World 1: Character Interaction Sandbox (L2) ---
  const charEngine = Matter.Engine.create({ gravity: { x: 0, y: 1.4, scale: 0.001 } });
  const LEFT_HOME = { x: 280, y: 430 };
  const RIGHT_HOME = { x: 800, y: 430 };

  const charFloor = Matter.Bodies.rectangle(540, 620, 1400, 60, { isStatic: true, restitution: 0.45 });

  const leftBody = Matter.Bodies.rectangle(LEFT_HOME.x, LEFT_HOME.y, 260, 320, {
    restitution: 0.58,
    frictionAir: 0.14,
    density: 0.004,
  });
  const rightBody = Matter.Bodies.rectangle(RIGHT_HOME.x, RIGHT_HOME.y, 260, 320, {
    restitution: 0.58,
    frictionAir: 0.14,
    density: 0.004,
  });
  Matter.World.add(charEngine.world, [charFloor, leftBody, rightBody]);

  // --- World 2: Lower-half Props Sandbox (L3) ---
  const propEngine = Matter.Engine.create({ gravity: { x: 0, y: 1.65, scale: 0.001 } });
  // Safe floor strictly above bottom subtitles (subtitles sit at bottom: 135 -> y ~ 1700)
  const propFloor = Matter.Bodies.rectangle(540, 1615, 1120, 70, {
    isStatic: true,
    restitution: 0.45,
    friction: 0.4,
  });
  const propLeftWall = Matter.Bodies.rectangle(45, 1300, 50, 720, { isStatic: true, restitution: 0.5 });
  const propRightWall = Matter.Bodies.rectangle(1035, 1300, 50, 720, { isStatic: true, restitution: 0.5 });
  Matter.World.add(propEngine.world, [propFloor, propLeftWall, propRightWall]);

  interface LiveProp {
    key: string;
    id: string;
    image: string;
    body: Matter.Body;
    scale: number;
    physics: string;
    targetX: number;
    targetY: number;
    bornFrame: number;
    exitAtFrame: number | null;
  }
  const activeProps = new Map<string, LiveProp>();
  const dyingProps: LiveProp[] = [];

  // Index triggers per frame
  const charTriggers = new Map<
    number,
    Array<{ side: "left" | "right"; action: string; isShotStart?: boolean }>
  >();
  const propEvents = new Map<number, Array<{ shotId: string; prop: PropItem }>>();

  for (const it of items) {
    for (const side of ["left", "right"] as const) {
      const slot = it.shot.stage?.[side];
      if (!slot?.action || slot.action === "idle") continue;
      if (slot.action === "slide_in_right" || slot.action === "slide_in_left") {
        const listStart = charTriggers.get(it.startFrame) || [];
        listStart.push({ side, action: `${slot.action}_prep`, isShotStart: true });
        charTriggers.set(it.startFrame, listStart);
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

  const timeline: FramePhysicsState[] = [];
  let leanLeftTarget = 0;
  let leanRightTarget = 0;

  for (let frame = 0; frame < totalFrames; frame++) {
    // Reset lean target at shot start
    const startingItem = items.find((it) => it.startFrame === frame);
    if (startingItem) {
      leanLeftTarget = startingItem.shot.stage?.left?.action === "lean_in" ? 1 : 0;
      leanRightTarget = startingItem.shot.stage?.right?.action === "lean_in" ? 1 : 0;
    }

    // 1. Trigger Character Actions
    for (const trig of charTriggers.get(frame) || []) {
      const body = trig.side === "left" ? leftBody : rightBody;
      const home = trig.side === "left" ? LEFT_HOME : RIGHT_HOME;
      if (trig.action === "slide_in_right_prep") {
        Matter.Body.setPosition(body, { x: 1120, y: home.y - 20 });
        Matter.Body.setVelocity(body, { x: 0, y: 0 });
      } else if (trig.action === "slide_in_left_prep") {
        Matter.Body.setPosition(body, { x: -40, y: home.y - 20 });
        Matter.Body.setVelocity(body, { x: 0, y: 0 });
      } else if (trig.action === "slide_in_right") {
        Matter.Body.setVelocity(body, { x: -52, y: -5 });
        Matter.Body.setAngularVelocity(body, -0.045);
      } else if (trig.action === "slide_in_left") {
        Matter.Body.setVelocity(body, { x: 52, y: -5 });
        Matter.Body.setAngularVelocity(body, 0.045);
      } else if (trig.action === "lunge_left") {
        Matter.Body.setVelocity(body, { x: -34, y: -4 });
        Matter.Body.setAngularVelocity(body, -0.035);
      } else if (trig.action === "lunge_right") {
        Matter.Body.setVelocity(body, { x: 34, y: -4 });
        Matter.Body.setAngularVelocity(body, 0.035);
      } else if (trig.action === "recoil_back") {
        const dir = trig.side === "left" ? -1 : 1;
        Matter.Body.setVelocity(body, { x: dir * 28, y: -6 });
        Matter.Body.setAngularVelocity(body, dir * 0.04);
      } else if (trig.action === "hop_excited") {
        Matter.Body.setVelocity(body, { x: 0, y: -24 });
      } else if (trig.action === "lean_in") {
        const dir = trig.side === "left" ? 1 : -1;
        Matter.Body.setVelocity(body, { x: dir * 10, y: 0 });
      }
    }

    // Damped spring forces pulling characters smoothly back to home & upright
    const applyHomeSpring = (body: Matter.Body, home: { x: number; y: number }, leanDir: number) => {
      const targetX = home.x + leanDir * 38;
      const targetAngle = leanDir * 0.075;
      const fx = (targetX - body.position.x) * 0.042;
      const fy = (home.y - body.position.y) * 0.065;
      Matter.Body.applyForce(body, body.position, { x: fx, y: fy });
      // Gentle angular restoration
      const angDiff = targetAngle - body.angle;
      Matter.Body.setAngularVelocity(body, body.angularVelocity * 0.82 + angDiff * 0.14);
    };
    applyHomeSpring(leftBody, LEFT_HOME, leanLeftTarget);
    applyHomeSpring(rightBody, RIGHT_HOME, -leanRightTarget);

    Matter.Engine.update(charEngine, FIXED_DT);

    // 2. Trigger Prop Events
    for (const ev of propEvents.get(frame) || []) {
      const p = ev.prop;
      if (p.anim === "exit") {
        const prev = activeProps.get(p.id);
        if (prev) {
          Matter.World.remove(propEngine.world, prev.body);
          activeProps.delete(p.id);
        }
        continue;
      }

      // If swapping an existing prop (e.g. sleeping_calico knocks away ako_dark_beast), launch old prop off-screen!
      if (p.anim === "swap" && activeProps.has(p.id)) {
        const old = activeProps.get(p.id)!;
        old.exitAtFrame = frame + 22;
        Matter.Body.setVelocity(old.body, { x: -34, y: -14 });
        Matter.Body.setAngularVelocity(old.body, -0.16);
        dyingProps.push(old);
        activeProps.delete(p.id);
      } else if (activeProps.has(p.id)) {
        // Remove previous same-id instances cleanly
        const old = activeProps.get(p.id)!;
        Matter.World.remove(propEngine.world, old.body);
        activeProps.delete(p.id);
      }

      if (!p.image) continue;
      const phys = p.physics || (p.anim === "fly_left" ? "launch_left" : p.anim === "fly_right" ? "launch_right" : "pop_bounce");
      const count = phys === "burst" ? Math.max(1, p.count || 3) : 1;
      const targetX = Math.round(p.pos[0] * 1080);
      const targetY = Math.min(1480, Math.round(p.pos[1] * 1920));

      for (let c = 0; c < count; c++) {
        const key = count > 1 ? `${p.id}#${c}` : p.id;
        const seed = deterministicHash(`${ev.shotId}:${key}`);
        const radius = Math.round(78 * (p.scale || 1.0));
        let spawnX = targetX;
        let spawnY = targetY;
        let vx = 0;
        let vy = 0;
        let angVel = 0;
        let isSensor = false;

        if (phys === "drop") {
          spawnY = Math.max(960, targetY - 260);
          vx = (seed - 0.5) * 4;
          vy = 6;
          angVel = (seed - 0.5) * 0.04;
        } else if (phys === "launch_left") {
          spawnX = 980;
          spawnY = targetY - 50;
          vx = -26;
          vy = -7;
          angVel = -0.05;
        } else if (phys === "launch_right") {
          spawnX = 100;
          spawnY = targetY - 50;
          vx = 26;
          vy = -7;
          angVel = 0.05;
        } else if (phys === "pop_bounce") {
          spawnY = targetY + 60;
          vx = (seed - 0.5) * 5;
          vy = -17;
        } else if (phys === "burst") {
          const spread = (c - (count - 1) / 2) * 11;
          spawnX = targetX + (c - (count - 1) / 2) * 28;
          spawnY = targetY - 40;
          vx = spread;
          vy = -14 - (c % 2) * 5;
          angVel = (c % 2 === 0 ? 1 : -1) * 0.08;
        } else if (phys === "float_sway") {
          spawnX = targetX;
          spawnY = targetY;
          isSensor = true;
        }

        const body = Matter.Bodies.circle(spawnX, spawnY, radius, {
          restitution: phys === "burst" ? 0.65 : 0.48,
          friction: 0.35,
          frictionAir: phys === "float_sway" ? 0.12 : 0.045,
          isStatic: phys === "float_sway",
          isSensor,
        });
        if (!body.isStatic) {
          Matter.Body.setVelocity(body, { x: vx, y: vy });
          Matter.Body.setAngularVelocity(body, angVel);
        }
        Matter.World.add(propEngine.world, body);
        activeProps.set(key, {
          key,
          id: p.id,
          image: p.image,
          body,
          scale: p.scale || 1.0,
          physics: phys,
          targetX,
          targetY,
          bornFrame: frame,
          exitAtFrame: null,
        });
      }
    }

    // Also match single exit by base id (e.g. burst items with id#0, id#1, id#2)
    for (const ev of propEvents.get(frame) || []) {
      if (ev.prop.anim === "exit") {
        for (const [k, lp] of Array.from(activeProps.entries())) {
          if (lp.id === ev.prop.id) {
            Matter.World.remove(propEngine.world, lp.body);
            activeProps.delete(k);
          }
        }
      }
    }

    // Gentle horizontal target attraction for active grounded props so they settle near intended stage zone
    for (const lp of activeProps.values()) {
      if (lp.physics === "float_sway") {
        const age = frame - lp.bornFrame;
        Matter.Body.setPosition(lp.body, {
          x: lp.targetX + Math.sin(age * 0.09) * 18,
          y: lp.targetY + Math.cos(age * 0.07) * 12,
        });
        Matter.Body.setAngle(lp.body, Math.sin(age * 0.08) * 0.08);
      } else {
        const fx = (lp.targetX - lp.body.position.x) * 0.0012;
        Matter.Body.applyForce(lp.body, lp.body.position, { x: fx, y: 0 });
        // Clamp angle so stickers stay readable
        const clampedAngle = Math.max(-0.42, Math.min(0.42, lp.body.angle));
        if (clampedAngle !== lp.body.angle) {
          Matter.Body.setAngle(lp.body, clampedAngle);
        }
      }
    }

    Matter.Engine.update(propEngine, FIXED_DT);

    // Prune expired dying props
    for (let i = dyingProps.length - 1; i >= 0; i--) {
      if ((dyingProps[i].exitAtFrame ?? 0) <= frame) {
        Matter.World.remove(propEngine.world, dyingProps[i].body);
        dyingProps.splice(i, 1);
      }
    }

    const toCharPose = (body: Matter.Body, home: { x: number; y: number }): CharPhysicsPose => {
      const dx = body.position.x - home.x;
      const dy = body.position.y - home.y;
      const speedY = Math.abs(body.velocity.y);
      const squash = dy > 3 ? Math.min(0.06, speedY * 0.004) : 0;
      return {
        dx: Math.round(dx * 10) / 10,
        dy: Math.round(dy * 10) / 10,
        angleDeg: Math.round(((body.angle * 180) / Math.PI) * 10) / 10,
        scaleX: 1 + squash,
        scaleY: 1 - squash,
        visible: true,
      };
    };

    const frameProps: PropPhysicsPose[] = [];
    for (const lp of [...activeProps.values(), ...dyingProps]) {
      let opacity = 1;
      if (lp.exitAtFrame !== null) {
        const rem = Math.max(0, lp.exitAtFrame - frame);
        opacity = Math.min(1, rem / 12);
      }
      frameProps.push({
        key: lp.key,
        id: lp.id,
        image: lp.image,
        x: Math.round(lp.body.position.x * 10) / 10,
        y: Math.min(1530, Math.round(lp.body.position.y * 10) / 10),
        angleDeg: Math.round(((lp.body.angle * 180) / Math.PI) * 10) / 10,
        scale: lp.scale,
        opacity,
      });
    }

    timeline.push({
      left: toCharPose(leftBody, LEFT_HOME) || DEFAULT_CHAR_POSE,
      right: toCharPose(rightBody, RIGHT_HOME) || DEFAULT_CHAR_POSE,
      props: frameProps,
    });
  }

  return timeline;
}
