import http from "node:http";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { evaluateCameraFrame, resolveCameraSpec } from "./camera_math.mjs";

const PROJECT_ROOT = path.resolve(import.meta.dirname, "..");
const REPO_ROOT = path.resolve(PROJECT_ROOT, "..");
const MODELS_ROOT = process.env.KIRA_LIVE2D_DIR || path.join(REPO_ROOT, "assets", "live2d");
const RESOLVED_MODELS_ROOT = path.resolve(MODELS_ROOT);
const CHROME_EXE = process.env.KIRA_CHROME_EXE || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";

const args = process.argv.slice(2);
function getArg(name, fallback = null) {
  const idx = args.indexOf(name);
  return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : fallback;
}

const MANIFEST_PATH = getArg(
  "--manifest",
  process.env.KIRA_MANIFEST_PATH || path.join(REPO_ROOT, "output", "demo_sample", "manifest.json")
);
const OUT_DIR = getArg(
  "--out-dir",
  process.env.KIRA_ALPHA_OUT_DIR || path.join(REPO_ROOT, "output", "demo_sample", "edit_bundle", "02_characters_30fps_alpha")
);
const CACHE_DIR = path.resolve(
  getArg(
    "--cache-dir",
    process.env.KIRA_VIDEO_CACHE_DIR || path.join(REPO_ROOT, "output", ".video_cache", "live2d_30fps")
  )
);
const NO_CACHE = args.includes("--no-cache");
const QUICK_S01_OUT = getArg("--quick-s01", null);
const QUICK_MOUTH_OUT = getArg("--quick-mouth", null);

const CACHE_SCHEMA_VERSION = "v1";

const STAGE_W = 1080;
const STAGE_SPLIT_Y = 980;
const CHAR_CENTER_LAYOUT = {
  left: { centerX: 284.4, centerY: 544.0 },
  right: { centerX: 792.0, centerY: 544.0 },
};

const CANVAS_W = 720;
const CANVAS_H = 1008;
const CLIP_FPS = 30;
const DT_MS = 1000 / CLIP_FPS;
const OUTLINE_PX = 8;

// Default abstract emotion -> fallback expression name (overridden by <char>/meta.json or raw expression passthrough)
const DEFAULT_EMOTION_FALLBACKS = {
  neutral: "default",
  happy: "smile01",
  surprised: "surprised",
  frustrated: "angry01",
  shy: "worry",
  sigh: "sad01",
};

function resolveExpressionName(charMetaEntry, rawEmotion) {
  if (!rawEmotion) return null;
  const exps = Array.isArray(charMetaEntry?.expressions) ? charMetaEntry.expressions : [];
  const expNames = new Set(exps.map((e) => (typeof e === "string" ? e : e?.name)).filter(Boolean));
  if (expNames.has(rawEmotion)) return rawEmotion;
  const customMap = charMetaEntry?.emotion_exp_map || {};
  if (customMap[rawEmotion]) return customMap[rawEmotion];
  const fb = DEFAULT_EMOTION_FALLBACKS[rawEmotion];
  if (fb && expNames.has(fb)) return fb;
  if (expNames.size > 0) {
    const partial = [...expNames].find((n) => n.toLowerCase().includes(String(rawEmotion).toLowerCase()));
    if (partial) return partial;
  }
  return fb || rawEmotion;
}

function loadCharacterMeta(charKey) {
  const metaPath = path.join(RESOLVED_MODELS_ROOT, charKey, "meta.json");
  let meta = {};
  if (fs.existsSync(metaPath)) {
    meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
  }
  const modelJsonPath = path.join(RESOLVED_MODELS_ROOT, charKey, "model.json");
  if (!Array.isArray(meta.expressions) && fs.existsSync(modelJsonPath)) {
    try {
      const mj = JSON.parse(fs.readFileSync(modelJsonPath, "utf-8"));
      if (Array.isArray(mj.expressions)) {
        meta.expressions = mj.expressions.map((e) => e?.name).filter(Boolean);
      }
    } catch (_err) {
      // ignore malformed optional model.json expression list
    }
  }
  return meta;
}

const MIME_MAP = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".moc": "application/octet-stream",
  ".mtn": "text/plain; charset=utf-8",
};

const BAKER_HTML = `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <style>html, body { margin: 0; padding: 0; background: transparent; overflow: hidden; }</style>
</head>
<body>
  <canvas id="gl" width="${CANVAS_W}" height="${CANVAS_H}"></canvas>
  <canvas id="mask" width="${CANVAS_W}" height="${CANVAS_H}"></canvas>
  <canvas id="out" width="${CANVAS_W}" height="${CANVAS_H}"></canvas>
  <script>
    window.__virtualClockMs = 100000;
    const __origPerfNow = performance.now.bind(performance);
    const __origDateNow = Date.now.bind(Date);
    window.__useVirtualClock = true;
    performance.now = () => (window.__useVirtualClock ? window.__virtualClockMs : __origPerfNow());
    Date.now = () => (window.__useVirtualClock ? Math.round(window.__virtualClockMs) : __origDateNow());
  </script>
  <script src="/vendor/live2d.min.js"></script>
  <script src="/vendor/pixi.min.js"></script>
  <script src="/vendor/cubism2.min.js"></script>
  <script>
    if (window.UtSystem && typeof window.UtSystem.getUserTimeMSec === "function") {
      window.UtSystem.getUserTimeMSec = () => Math.round(window.__virtualClockMs);
    }

    window.__models = {};
    window.__charIdleGroup = {};
    window.__charMouthGuard = {};
    window.__frameOverride = {};
    window.__lastApplied = {};
    window.__activeChar = null;
    window.__breathClockSec = 0;

    const OFFSETS = [];
    for (let i = 0; i < 12; i++) {
      const a = (Math.PI * 2 * i) / 12;
      OFFSETS.push([Math.round(Math.cos(a) * ${OUTLINE_PX}), Math.round(Math.sin(a) * ${OUTLINE_PX})]);
    }

    window.__initBaker = function() {
      const glCanvas = document.getElementById("gl");
      const gl = glCanvas.getContext("webgl2", { alpha: true, preserveDrawingBuffer: true })
        || glCanvas.getContext("webgl", { alpha: true, preserveDrawingBuffer: true });
      if (!gl) throw new Error("WebGL context unavailable");
      window.__app = new PIXI.Application({
        view: glCanvas,
        width: ${CANVAS_W},
        height: ${CANVAS_H},
        backgroundAlpha: 0,
        preserveDrawingBuffer: true,
        antialias: true,
        autoStart: false,
      });
      window.__glCanvas = glCanvas;
      window.__maskCanvas = document.getElementById("mask");
      window.__maskCtx = window.__maskCanvas.getContext("2d");
      window.__outCanvas = document.getElementById("out");
      window.__outCtx = window.__outCanvas.getContext("2d");
      return { ok: true, hasUtSystem: Boolean(window.UtSystem) };
    };

    function advanceVirtualFrame(model, dtMs) {
      window.__virtualClockMs += dtMs;
      window.__breathClockSec += dtMs / 1000;
      model.elapsedTime = window.__virtualClockMs;
      model.deltaTime = dtMs;
      model.update(dtMs);
    }

    function compressFadeIn(model, ms = 220) {
      const mm = model.internalModel && model.internalModel.motionManager;
      if (mm && mm.motionQueueManager && mm.motionQueueManager._motions) {
        for (const m of mm.motionQueueManager._motions) {
          if (m && typeof m.setFadeIn === "function") m.setFadeIn(ms);
        }
      }
    }

    window.__ensureCharacter = async function(charKey, modelUrl, idleGroup, neutralMouthGuard) {
      const app = window.__app;
      const isSwitch = window.__activeChar !== charKey;
      if (isSwitch && window.__activeChar && window.__models[window.__activeChar]) {
        window.__models[window.__activeChar].visible = false;
      }
      let isNew = false;
      if (!window.__models[charKey]) {
        isNew = true;
        const model = await PIXI.live2d.Live2DModel.from(modelUrl, {
          autoInteract: false,
          autoUpdate: false,
        });
        const natH = model.height || 2500;
        const scale = (${CANVAS_H} * 0.92) / natH;
        model.scale.set(scale);
        model.anchor.set(0.5, 0.0);
        model.x = ${CANVAS_W} / 2;
        model.y = ${CANVAS_H} * 0.035;
        if (model.internalModel && model.internalModel.eyeBlink) {
          model.internalModel.eyeBlink = null;
        }
        const mm = model.internalModel && model.internalModel.motionManager;
        if (mm && mm.groups && idleGroup) {
          mm.groups.idle = idleGroup;
        }
        // Register beforeModelUpdate hook so overrides execute AFTER motion/expression/physics
        // and BEFORE coreModel.update() commits vertex deformations (prevents .exp.json zeroing mouth!).
        if (model.internalModel && typeof model.internalModel.on === "function") {
          model.internalModel.on("beforeModelUpdate", () => {
            const ov = window.__frameOverride[charKey];
            if (!ov) return;
            const core = model.internalModel && model.internalModel.coreModel;
            if (!core) return;

            if (!ov.allowClosedEyes) {
              if (ov.forceOpenEyes) {
                core.setParamFloat("PARAM_EYE_L_OPEN", 1.0);
                core.setParamFloat("PARAM_EYE_R_OPEN", 1.0);
                core.setParamFloat("PARAM_EYE_L_SMILE", 0.0);
                core.setParamFloat("PARAM_EYE_R_SMILE", 0.0);
              } else if (ov.blinkEyeVal !== null) {
                const curL = core.getParamFloat("PARAM_EYE_L_OPEN");
                const curR = core.getParamFloat("PARAM_EYE_R_OPEN");
                core.setParamFloat("PARAM_EYE_L_OPEN", Math.min(curL, ov.blinkEyeVal));
                core.setParamFloat("PARAM_EYE_R_OPEN", Math.min(curR, ov.blinkEyeVal));
              } else {
                if (core.getParamFloat("PARAM_EYE_L_OPEN") < 0.92) core.setParamFloat("PARAM_EYE_L_OPEN", 1.0);
                if (core.getParamFloat("PARAM_EYE_R_OPEN") < 0.92) core.setParamFloat("PARAM_EYE_R_OPEN", 1.0);
              }
            }

            if (ov.breath !== null && Number.isFinite(ov.breath)) {
              core.setParamFloat("PARAM_BREATH", ov.breath);
            }

            // Optional data-driven neutral mouth form guard loaded from <char>/meta.json
            const mouthGuard = window.__charMouthGuard[charKey];
            if (ov.emotion === "neutral" && mouthGuard && typeof mouthGuard === "object") {
              if (Number.isFinite(mouthGuard.form1)) {
                core.setParamFloat("PARAM_MOUTH_FORM_01", mouthGuard.form1);
              } else if (Number.isFinite(mouthGuard.min_form1)) {
                const mf1 = core.getParamFloat("PARAM_MOUTH_FORM_01");
                if (!Number.isFinite(mf1) || mf1 < mouthGuard.min_form1) {
                  core.setParamFloat("PARAM_MOUTH_FORM_01", mouthGuard.min_form1);
                }
              }
              if (Number.isFinite(mouthGuard.min_form2)) {
                const mf2 = core.getParamFloat("PARAM_MOUTH_FORM_02");
                if (!Number.isFinite(mf2) || mf2 < mouthGuard.min_form2) {
                  core.setParamFloat("PARAM_MOUTH_FORM_02", mouthGuard.min_form2);
                }
              }
            }

            if (ov.mouthOpen !== null && Number.isFinite(ov.mouthOpen)) {
              core.setParamFloat("PARAM_MOUTH_OPEN_Y", ov.mouthOpen);
            }

            window.__lastApplied[charKey] = {
              mouthOpen: core.getParamFloat("PARAM_MOUTH_OPEN_Y"),
              mouthForm1: core.getParamFloat("PARAM_MOUTH_FORM_01"),
              mouthForm2: core.getParamFloat("PARAM_MOUTH_FORM_02"),
              eyeL: core.getParamFloat("PARAM_EYE_L_OPEN"),
            };
          });
        }
        app.stage.addChild(model);
        window.__models[charKey] = model;
        window.__charIdleGroup[charKey] = idleGroup || "idle01";
        window.__charMouthGuard[charKey] = neutralMouthGuard || null;
      }
      const model = window.__models[charKey];
      model.visible = true;
      window.__activeChar = charKey;
      model.update(16);
      app.renderer.render(app.stage);

      if (isNew || isSwitch) {
        const idle = window.__charIdleGroup[charKey];
        if (idle) {
          try { await model.motion(idle, 0, PIXI.live2d.MotionPriority.NORMAL); } catch (e) {}
        }
        for (let w = 0; w < 36; w++) {
          advanceVirtualFrame(model, ${DT_MS});
          const core = model.internalModel && model.internalModel.coreModel;
          if (core) {
            core.setParamFloat("PARAM_EYE_L_OPEN", 1.0);
            core.setParamFloat("PARAM_EYE_R_OPEN", 1.0);
            core.setParamFloat("PARAM_BREATH", 0.5 + 0.5 * Math.sin(window.__breathClockSec * 2.1));
            core.update();
          }
        }
        app.renderer.render(app.stage);
      }
      return { ok: true, prewarmed: isNew || isSwitch, hasPhysics: Boolean(model.internalModel && model.internalModel.physics) };
    };

    window.__triggerExpMotion = async function({ charKey, expName, motionGroup }) {
      const model = window.__models[charKey];
      if (!model) return;
      if (expName) {
        try { await model.expression(expName); } catch (e) {}
      }
      if (motionGroup) {
        try {
          await model.motion(motionGroup, 0, PIXI.live2d.MotionPriority.FORCE);
          compressFadeIn(model, 220);
        } catch (e) {}
      }
    };

    window.__startShotMotion = async function({ charKey, expName, motionGroup, allowClosedEyes, warmupFrames, emotion }) {
      const app = window.__app;
      const model = window.__models[charKey];
      if (!model) throw new Error("Missing char " + charKey);
      window.__breathClockSec = 0;
      if (expName) {
        try { await model.expression(expName); } catch (e) {}
      }
      if (motionGroup) {
        try {
          await model.motion(motionGroup, 0, PIXI.live2d.MotionPriority.FORCE);
          compressFadeIn(model, 120);
        } catch (e) {}
      }
      const nWarm = Number.isFinite(warmupFrames) ? warmupFrames : 12;
      for (let k = 0; k < nWarm; k++) {
        advanceVirtualFrame(model, ${DT_MS});
        window.__frameOverride[charKey] = {
          allowClosedEyes: Boolean(allowClosedEyes),
          forceOpenEyes: !allowClosedEyes,
          blinkEyeVal: null,
          breath: 0.5 + 0.5 * Math.sin(window.__breathClockSec * 2.1),
          mouthOpen: 0.0,
          emotion: emotion || "neutral",
        };
        app.renderer.render(app.stage);
      }
      const core = model.internalModel && model.internalModel.coreModel;
      return {
        ok: true,
        warmed: nWarm,
        eyeL: core ? core.getParamFloat("PARAM_EYE_L_OPEN") : null,
        armL: core ? core.getParamFloat("PARAM_ARM_L_A") : null,
        mouthOpen: core ? core.getParamFloat("PARAM_MOUTH_OPEN_Y") : null,
        mouthForm1: core ? core.getParamFloat("PARAM_MOUTH_FORM_01") : null,
        mouthForm2: core ? core.getParamFloat("PARAM_MOUTH_FORM_02") : null,
      };
    };

    function isNonIdentityCam(cam) {
      return Boolean(
        cam && (
          Math.abs((cam.scale || 1) - 1) > 1e-6 ||
          Math.abs(cam.tx || 0) > 1e-6 ||
          Math.abs(cam.ty || 0) > 1e-6 ||
          Math.abs(cam.rotateDeg || 0) > 1e-6
        )
      );
    }

    function compositeWithOutline(fx, cam, reuseMask = false) {
      const glC = window.__glCanvas;
      const mC = window.__maskCanvas;
      const mCtx = window.__maskCtx;
      const oCtx = window.__outCtx;
      const alpha = (fx && typeof fx.alpha === "number") ? Math.max(0, Math.min(1, fx.alpha)) : 1;
      const offsetX = (fx && typeof fx.offsetX === "number") ? fx.offsetX : 0;
      const scale = (fx && typeof fx.scale === "number") ? fx.scale : 1;
      const brightness = (fx && typeof fx.brightness === "number") ? fx.brightness : 1;

      if (!reuseMask) {
        mCtx.clearRect(0, 0, ${CANVAS_W}, ${CANVAS_H});
        mCtx.globalCompositeOperation = "source-over";
        mCtx.drawImage(glC, 0, 0);
        mCtx.globalCompositeOperation = "source-in";
        mCtx.fillStyle = "#FFFFFF";
        mCtx.fillRect(0, 0, ${CANVAS_W}, ${CANVAS_H});
        mCtx.globalCompositeOperation = "source-over";
      }

      oCtx.clearRect(0, 0, ${CANVAS_W}, ${CANVAS_H});
      if (alpha <= 0.001) {
        return window.__outCanvas.toDataURL("image/png");
      }
      oCtx.save();
      if (isNonIdentityCam(cam)) {
        const px = cam.pivotX;
        const py = cam.pivotY;
        oCtx.translate(px + (cam.tx || 0), py + (cam.ty || 0));
        oCtx.rotate(((cam.rotateDeg || 0) * Math.PI) / 180.0);
        oCtx.scale(cam.scale || 1, cam.scale || 1);
        oCtx.translate(-px, -py);
      }
      oCtx.globalAlpha = alpha;
      oCtx.filter = brightness !== 1 ? "brightness(" + brightness.toFixed(3) + ")" : "none";
      const anchorX = ${CANVAS_W} * 0.5;
      const anchorY = ${CANVAS_H};
      oCtx.translate(anchorX + offsetX, anchorY);
      oCtx.scale(scale, scale);
      oCtx.translate(-anchorX, -anchorY);
      for (let i = 0; i < OFFSETS.length; i++) {
        oCtx.drawImage(mC, OFFSETS[i][0], OFFSETS[i][1]);
      }
      oCtx.drawImage(glC, 0, 0);
      oCtx.restore();
      return window.__outCanvas.toDataURL("image/png");
    }

    window.__makeTransparentFrame = function() {
      const oCtx = window.__outCtx;
      oCtx.clearRect(0, 0, ${CANVAS_W}, ${CANVAS_H});
      return window.__outCanvas.toDataURL("image/png");
    };

    window.__renderBatch = async function({ charKey, allowClosedEyes, mouthSamples, startIdx, midCuesByFrame, emotion, transitionCfg, cameraSamples, wantRawFrames }) {
      const app = window.__app;
      const model = window.__models[charKey];
      const mm = model.internalModel && model.internalModel.motionManager;
      const idle = window.__charIdleGroup[charKey];
      let idleRestarts = 0;
      let cueHits = 0;
      let activeEmotion = emotion || "neutral";
      const hairStats = {
        frontMin: 999, frontMax: -999,
        sideMin: 999, sideMax: -999,
        backMin: 999, backMax: -999,
      };
      const mouthReadback = [];
      const out = [];
      const rawOut = wantRawFrames ? [] : null;

      for (let j = 0; j < mouthSamples.length; j++) {
        const i = startIdx + j;
        if (midCuesByFrame && midCuesByFrame[i]) {
          const cue = midCuesByFrame[i];
          if (cue.emotion) activeEmotion = cue.emotion;
          await window.__triggerExpMotion({ charKey, expName: cue.expName, motionGroup: cue.motionGroup });
          cueHits++;
        }

        advanceVirtualFrame(model, ${DT_MS});

        if (mm && typeof mm.isFinished === "function" && mm.isFinished() && idle) {
          try {
            model.motion(idle, 0, PIXI.live2d.MotionPriority.IDLE);
            idleRestarts++;
          } catch (e) {}
        }

        const phase = Math.floor(window.__breathClockSec * 30) % 96;
        const isBlink = !allowClosedEyes && i >= 10 && phase >= 88 && phase <= 91;
        const eyeVal = phase === 88 ? 0.45 : phase === 89 ? 0.08 : phase === 90 ? 0.12 : phase === 91 ? 0.55 : null;

        window.__frameOverride[charKey] = {
          allowClosedEyes: Boolean(allowClosedEyes),
          forceOpenEyes: !allowClosedEyes && i < 10,
          blinkEyeVal: isBlink ? eyeVal : null,
          breath: 0.5 + 0.5 * Math.sin(window.__breathClockSec * 2.2),
          mouthOpen: mouthSamples[j],
          emotion: activeEmotion,
        };

        app.renderer.render(app.stage);

        // Read back actual parameters committed to coreModel.update() inside beforeModelUpdate
        const applied = window.__lastApplied[charKey];
        const core = model.internalModel && model.internalModel.coreModel;
        if (applied) {
          mouthReadback.push(Number.isFinite(applied.mouthOpen) ? applied.mouthOpen : -1);
        } else if (core) {
          const mOpen = core.getParamFloat("PARAM_MOUTH_OPEN_Y");
          mouthReadback.push(Number.isFinite(mOpen) ? mOpen : -1);
        }
        if (core) {
          const hf = core.getParamFloat("PARAM_HAIR_FRONT");
          const hs = core.getParamFloat("PARAM_HAIR_SIDE");
          const hb = core.getParamFloat("PARAM_HAIR_BACK");
          if (Number.isFinite(hf)) { hairStats.frontMin = Math.min(hairStats.frontMin, hf); hairStats.frontMax = Math.max(hairStats.frontMax, hf); }
          if (Number.isFinite(hs)) { hairStats.sideMin = Math.min(hairStats.sideMin, hs); hairStats.sideMax = Math.max(hairStats.sideMax, hs); }
          if (Number.isFinite(hb)) { hairStats.backMin = Math.min(hairStats.backMin, hb); hairStats.backMax = Math.max(hairStats.backMax, hb); }
        }
        let fx = null;
        if (transitionCfg) {
          const { side, nFrames, enter, exit, prevSpeaking, speaking } = transitionCfg;
          let alpha = 1.0;
          let offsetX = 0.0;
          const targetBri = speaking ? 1.0 : 0.89;
          const targetScale = speaking ? 1.02 : 0.985;
          let brightness = targetBri;
          let scale = targetScale;

          if (enter && i < 10) {
            const p = (i + 1) / 10;
            const ease = 1 - Math.pow(1 - p, 3);
            alpha = ease;
            offsetX = (side === "left" ? -84 : 84) * (1 - ease);
          }
          const rem = nFrames - 1 - i;
          if (exit && rem < 8) {
            const outP = (8 - rem) / 8;
            alpha *= Math.max(0, 1 - outP);
            offsetX += (side === "left" ? -56 : 56) * outP;
          }
          if (!enter && Boolean(prevSpeaking) !== Boolean(speaking) && i < 8) {
            const t = (i + 1) / 8;
            const fromBri = prevSpeaking ? 1.0 : 0.89;
            const fromScale = prevSpeaking ? 1.02 : 0.985;
            brightness = fromBri + (targetBri - fromBri) * t;
            scale = fromScale + (targetScale - fromScale) * t;
          }
          fx = { alpha, offsetX, scale, brightness };
        }
        const frameCam = cameraSamples ? cameraSamples[j] : null;
        out.push(compositeWithOutline(fx, frameCam, false));
        if (rawOut) {
          rawOut.push(isNonIdentityCam(frameCam) ? compositeWithOutline(fx, null, true) : null);
        }
      }
      return { frames: out, rawFrames: rawOut, idleRestarts, cueHits, hairStats, mouthReadback };
    };
  </script>
</body>
</html>`;

function startServer() {
  const envVendorDir = process.env.KIRA_LIVE2D_VENDOR_DIR ? path.resolve(process.env.KIRA_LIVE2D_VENDOR_DIR) : null;
  const pickVendor = (fname, fallback) => {
    if (envVendorDir) {
      const cand = path.join(envVendorDir, fname);
      if (fs.existsSync(cand)) return cand;
    }
    return fallback;
  };
  const vendorFiles = {
    "/vendor/live2d.min.js": pickVendor("live2d.min.js", path.join(PROJECT_ROOT, "vendor", "live2d.min.js")),
    "/vendor/pixi.min.js": pickVendor("pixi.min.js", path.join(PROJECT_ROOT, "node_modules", "pixi.js", "dist", "browser", "pixi.min.js")),
    "/vendor/cubism2.min.js": pickVendor("cubism2.min.js", path.join(PROJECT_ROOT, "node_modules", "pixi-live2d-display", "dist", "cubism2.min.js")),
  };
  const server = http.createServer((req, res) => {
    let reqPath;
    try {
      reqPath = decodeURIComponent((req.url || "/").split("?")[0]);
    } catch (_err) {
      res.writeHead(400);
      res.end("Bad Request");
      return;
    }
    if (reqPath === "/baker.html") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(BAKER_HTML);
      return;
    }
    if (vendorFiles[reqPath]) {
      if (!fs.existsSync(vendorFiles[reqPath])) {
        res.writeHead(404);
        res.end(`Vendor file missing: ${reqPath}`);
        return;
      }
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      fs.createReadStream(vendorFiles[reqPath]).pipe(res);
      return;
    }
    if (reqPath.startsWith("/models/")) {
      const target = path.resolve(RESOLVED_MODELS_ROOT, reqPath.slice("/models/".length));
      if (!target.startsWith(RESOLVED_MODELS_ROOT + path.sep) || !fs.existsSync(target) || fs.statSync(target).isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(target).toLowerCase();
      res.writeHead(200, { "Content-Type": MIME_MAP[ext] || "application/octet-stream" });
      fs.createReadStream(target).pipe(res);
      return;
    }
    res.writeHead(404);
    res.end("Not found");
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => resolve({ server, port: server.address().port }));
  });
}

function spawnFfmpegWriter(argsList) {
  const proc = spawn("ffmpeg", argsList, { stdio: ["pipe", "inherit", "pipe"] });
  proc.setMaxListeners(50);
  let errBuf = "";
  proc.stderr.on("data", (d) => { errBuf += d.toString("utf8"); });
  return {
    writePng: (buf) =>
      new Promise((resolve) => {
        if (!proc.stdin.write(buf)) proc.stdin.once("drain", resolve);
        else resolve();
      }),
    close: () =>
      new Promise((resolve, reject) => {
        proc.stdin.end();
        proc.once("close", (code) => {
          if (code === 0) resolve();
          else reject(new Error(`ffmpeg exited ${code}: ${errBuf}`));
        });
      }),
  };
}

function makeProresWriter(outMovPath) {
  return spawnFfmpegWriter([
    "-y", "-loglevel", "error",
    "-f", "image2pipe", "-vcodec", "png", "-framerate", String(CLIP_FPS), "-i", "pipe:0",
    "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-alpha_bits", "16",
    "-an", outMovPath,
  ]);
}

function makeWebmAlphaWriter(outWebmPath) {
  return spawnFfmpegWriter([
    "-y", "-loglevel", "error",
    "-f", "image2pipe", "-vcodec", "png", "-framerate", String(CLIP_FPS), "-i", "pipe:0",
    "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    "-crf", "24", "-b:v", "0",
    "-deadline", "realtime", "-cpu-used", "6", "-auto-alt-ref", "0",
    "-an", outWebmPath,
  ]);
}

function sampleMouthAt30fps(shot, speaking, nFrames, isMockProvider) {
  const env = shot.mouth_envelope || [];
  const envFps = shot.mouth_envelope_fps || 30;
  const speakFrames = Math.max(1, Math.floor(shot.duration_sec * envFps));
  const speakSlice = env.slice(0, speakFrames);
  const satRatio = speakSlice.length ? speakSlice.filter((v) => v >= 0.85).length / speakSlice.length : 0;
  const useSynthetic = speaking && isMockProvider && satRatio >= 0.72;

  const raw = [];
  for (let i = 0; i < nFrames; i++) {
    const t = i / CLIP_FPS;
    if (!speaking || t >= shot.duration_sec) {
      raw.push(0.0);
    } else if (useSynthetic) {
      const chunk = (shot.subtitle_chunks || []).find((c) => t >= c.start_sec && t < c.end_sec);
      if (chunk && chunk.end_sec - t < 0.08) {
        raw.push(0.06);
      } else {
        const wave = 0.5 + 0.5 * Math.sin(t * Math.PI * 2 * 4.35);
        const accent = 0.75 + 0.25 * Math.sin(t * Math.PI * 2 * 1.4);
        raw.push(Math.min(1.0, wave * accent * 1.05));
      }
    } else {
      const idx = Math.min(env.length - 1, Math.max(0, Math.floor(t * envFps)));
      const rms = env[idx] || 0;
      raw.push(rms < 0.12 ? 0.0 : Math.min(1.0, 0.22 + rms * 0.85));
    }
  }
  // Smooth attack/release envelope for natural lip motion
  const out = [];
  let prev = 0.0;
  for (let i = 0; i < raw.length; i++) {
    const target = raw[i];
    const coeff = target > prev ? 0.55 : 0.35;
    prev = prev + (target - prev) * coeff;
    if (target === 0 && prev < 0.015) prev = 0.0;
    out.push(Math.round(prev * 1000) / 1000);
  }
  return { samples: out, synthetic: useSynthetic };
}

export function getAssetFingerprint(charKey, modelsRoot = RESOLVED_MODELS_ROOT) {
  if (!charKey || charKey === "__empty__") return null;
  const charDir = path.join(path.resolve(modelsRoot), charKey);
  const statOne = (fname) => {
    const fp = path.join(charDir, fname);
    if (!fs.existsSync(fp)) return null;
    const st = fs.statSync(fp);
    return { size: st.size, mtimeMs: Math.round(st.mtimeMs) };
  };
  return {
    model_json: statOne("model.json"),
    meta_json: statOne("meta.json"),
  };
}

export function computeShotCacheKey(params) {
  const mouthQuantized = Array.isArray(params.mouthSamples)
    ? params.mouthSamples.map((v) => Math.round(Number(v || 0) * 1000) / 1000)
    : [];
  const rawCues = params.midCuesByFrame || {};
  const sortedCueKeys = Object.keys(rawCues).sort((a, b) => Number(a) - Number(b));
  const midCuesCanonical = {};
  for (const k of sortedCueKeys) {
    const c = rawCues[k] || {};
    midCuesCanonical[String(k)] = {
      expName: c.expName ?? null,
      motionGroup: c.motionGroup ?? null,
      emotion: c.emotion ?? null,
    };
  }
  const cam = params.camera || null;
  const cameraCanonical = cam
    ? {
        framing: cam.framing ?? "wide",
        move: cam.move ?? "none",
        target: cam.target ?? "auto",
        intensity: Math.round(Number(cam.intensity ?? 1.0) * 1000) / 1000,
        transition_frames: Number(cam.transition_frames ?? 8),
        activeSpeakerSide: cam.activeSpeakerSide ?? "center",
      }
    : null;
  const canonical = {
    schema_version: CACHE_SCHEMA_VERSION,
    side: params.side,
    character: params.character || "__empty__",
    nFrames: Number(params.nFrames),
    expName: params.expName ?? null,
    emotion: params.emotion ?? null,
    motionGroup: params.motionGroup ?? null,
    allowClosedEyes: Boolean(params.allowClosedEyes),
    speaking: Boolean(params.speaking),
    enter: Boolean(params.enter),
    exit: Boolean(params.exit),
    prevSpeaking: Boolean(params.prevSpeaking),
    mouthSamples: mouthQuantized,
    midCuesByFrame: midCuesCanonical,
    camera: cameraCanonical,
    assetFingerprint: params.assetFingerprint ?? null,
  };
  return crypto.createHash("sha256").update(JSON.stringify(canonical), "utf8").digest("hex").slice(0, 20);
}

function escapeConcatPath(filePath) {
  return path.resolve(filePath).replace(/\\/g, "/").replace(/'/g, "'\\''");
}

function probeReadFrames(mediaPath) {
  const proc = spawnSync(
    "ffprobe",
    [
      "-v", "error",
      "-select_streams", "v:0",
      "-count_frames",
      "-show_entries", "stream=nb_read_frames",
      "-of", "csv=p=0",
      mediaPath,
    ],
    { encoding: "utf8" }
  );
  if (proc.status !== 0) {
    throw new Error(`ffprobe failed on ${mediaPath} (exit=${proc.status}): ${proc.stderr || proc.stdout}`);
  }
  const parsed = Number(String(proc.stdout || "").trim().split(/\r?\n/)[0]);
  if (!Number.isFinite(parsed)) {
    throw new Error(`ffprobe returned invalid frame count for ${mediaPath}: '${proc.stdout}'`);
  }
  return parsed;
}

function concatClips(clipPaths, outPath, expectedFrames, kind) {
  const listPath = `${outPath}.concat.${process.pid}.txt`;
  const listBody = clipPaths.map((cp) => `file '${escapeConcatPath(cp)}'`).join("\n") + "\n";
  fs.writeFileSync(listPath, listBody, { encoding: "utf8" });
  const tStart = Date.now();
  try {
    const copyProc = spawnSync(
      "ffmpeg",
      ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listPath, "-c", "copy", outPath],
      { encoding: "utf8" }
    );
    if (copyProc.status === 0) {
      const actual = probeReadFrames(outPath);
      if (actual === expectedFrames) {
        return { method: "copy", frames: actual, ms: Date.now() - tStart };
      }
      if (kind !== "webm") {
        throw new Error(`CONCAT FRAME ASSERT FAIL (${kind}): expected=${expectedFrames} actual=${actual} out=${outPath}`);
      }
      console.log(`[30fps-cache] webm copy frame drift (${actual} != ${expectedFrames}), falling back to re-encode concat`);
    } else if (kind !== "webm") {
      throw new Error(`ffmpeg concat -c copy failed (${kind}): ${copyProc.stderr}`);
    }

    // Fallback re-encode concat for VP9 WebM when stream copy drifts frame count
    const reencProc = spawnSync(
      "ffmpeg",
      [
        "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", listPath,
        "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-crf", "24", "-b:v", "0",
        "-deadline", "realtime", "-cpu-used", "6", "-auto-alt-ref", "0",
        "-an", outPath,
      ],
      { encoding: "utf8" }
    );
    if (reencProc.status !== 0) {
      throw new Error(`ffmpeg fallback re-encode concat failed (${kind}): ${reencProc.stderr}`);
    }
    const actualRe = probeReadFrames(outPath);
    if (actualRe !== expectedFrames) {
      throw new Error(`CONCAT RE-ENCODE FRAME ASSERT FAIL (${kind}): expected=${expectedFrames} actual=${actualRe} out=${outPath}`);
    }
    return { method: "reencode", frames: actualRe, ms: Date.now() - tStart };
  } finally {
    fs.rmSync(listPath, { force: true });
  }
}

function isValidCachedFile(filePath) {
  try {
    return fs.existsSync(filePath) && fs.statSync(filePath).size > 0;
  } catch (_err) {
    return false;
  }
}

async function main() {
  const t0 = Date.now();
  const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf-8"));
  const isMock = manifest.provider === "mock";
  const webmOutDir = path.join(PROJECT_ROOT, "public", "assets", "clips_30fps", manifest.project_id);
  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.mkdirSync(webmOutDir, { recursive: true });
  if (!QUICK_S01_OUT && !QUICK_MOUTH_OUT) {
    fs.mkdirSync(CACHE_DIR, { recursive: true });
  }

  const charKeys = new Set();
  for (const shot of manifest.shots || []) {
    for (const side of ["left", "right"]) {
      const ck = shot?.stage?.[side]?.character;
      if (ck) charKeys.add(ck);
    }
  }
  const charMeta = {};
  const charFingerprints = {};
  for (const ck of charKeys) {
    charMeta[ck] = loadCharacterMeta(ck);
    charFingerprints[ck] = getAssetFingerprint(ck, RESOLVED_MODELS_ROOT);
  }

  const leftMov = path.join(OUT_DIR, "left_character_30fps_alpha.mov");
  const rightMov = path.join(OUT_DIR, "right_character_30fps_alpha.mov");
  const leftWebm = path.join(webmOutDir, "left_30fps_alpha.webm");
  const rightWebm = path.join(webmOutDir, "right_30fps_alpha.webm");

  // Plan per-shot cache entries BEFORE launching Chromium (100% hit skips browser completely!)
  const shotPlans = { left: [], right: [] };
  let totalMisses = 0;
  if (!QUICK_S01_OUT && !QUICK_MOUTH_OUT) {
    for (const side of ["left", "right"]) {
      let prevChar = null;
      let prevSpeaking = false;
      for (let sIdx = 0; sIdx < manifest.shots.length; sIdx++) {
        const shot = manifest.shots[sIdx];
        const audioFrames = Math.max(1, Math.round(shot.duration_sec * CLIP_FPS));
        const pauseFrames = Math.max(0, Math.round((shot.pause_after || 0) * CLIP_FPS));
        const nFrames = Math.max(15, audioFrames + pauseFrames);
        const slot = shot.stage?.[side];
        const nextSlot = sIdx + 1 < manifest.shots.length ? manifest.shots[sIdx + 1].stage?.[side] : null;
        const nextChar = nextSlot ? nextSlot.character : null;
        const activeSpeakerSide = shot.stage?.left?.speaking
          ? "left"
          : shot.stage?.right?.speaking
          ? "right"
          : "center";

        if (!slot) {
          const cacheKey = computeShotCacheKey({
            side,
            character: "__empty__",
            nFrames,
            expName: null,
            emotion: null,
            motionGroup: null,
            allowClosedEyes: false,
            speaking: false,
            enter: false,
            exit: false,
            prevSpeaking: false,
            mouthSamples: [],
            midCuesByFrame: {},
            camera: null,
            assetFingerprint: null,
          });
          const proresCache = path.join(CACHE_DIR, `${cacheKey}_prores.mov`);
          const webmCache = path.join(CACHE_DIR, `${cacheKey}_webm.webm`);
          const hit = !NO_CACHE && isValidCachedFile(proresCache) && isValidCachedFile(webmCache);
          if (!hit) totalMisses++;
          shotPlans[side].push({
            sIdx, shot, slot: null, nFrames, cacheKey, proresCache, webmCache, hit,
          });
          prevChar = null;
          prevSpeaking = false;
          continue;
        }

        const ck = slot.character;
        const isEnter = prevChar !== ck;
        const isExit = nextChar !== ck;
        const metaEntry = charMeta[ck] || {};
        const semMap = metaEntry.semantic_motions || {};
        const idleGroup = semMap.idle || "idle01";
        const expName = resolveExpressionName(metaEntry, slot.emotion);
        const motionGroup = semMap[slot.motion || "idle"] || idleGroup;
        const allowClosedEyes = slot.emotion === "sigh";
        const { samples: allMouth, synthetic } = sampleMouthAt30fps(shot, Boolean(slot.speaking), nFrames, isMock);

        const midCuesByFrame = {};
        for (const cue of slot.mid_cues || []) {
          const cf = Math.max(1, Math.min(nFrames - 1, Math.round((cue.at_sec || 0) * CLIP_FPS)));
          midCuesByFrame[cf] = {
            expName: cue.emotion ? resolveExpressionName(metaEntry, cue.emotion) : null,
            motionGroup: cue.motion ? (semMap[cue.motion] || cue.motion) : null,
            emotion: cue.emotion || null,
          };
        }

        const resolvedCam = resolveCameraSpec(shot.camera, shot.director);
        const camForKey = { ...resolvedCam, activeSpeakerSide };
        const cacheKey = computeShotCacheKey({
          side,
          character: ck,
          nFrames,
          expName,
          emotion: slot.emotion,
          motionGroup,
          allowClosedEyes,
          speaking: Boolean(slot.speaking),
          enter: isEnter,
          exit: isExit,
          prevSpeaking,
          mouthSamples: allMouth,
          midCuesByFrame,
          camera: camForKey,
          assetFingerprint: charFingerprints[ck] || null,
        });
        const proresCache = path.join(CACHE_DIR, `${cacheKey}_prores.mov`);
        const webmCache = path.join(CACHE_DIR, `${cacheKey}_webm.webm`);
        const hit = !NO_CACHE && isValidCachedFile(proresCache) && isValidCachedFile(webmCache);
        if (!hit) totalMisses++;
        shotPlans[side].push({
          sIdx, shot, slot, ck, nFrames, isEnter, isExit, prevSpeaking,
          idleGroup, expName, motionGroup, allowClosedEyes,
          allMouth, synthetic, midCuesByFrame, activeSpeakerSide,
          cacheKey, proresCache, webmCache, hit,
        });
        prevChar = ck;
        prevSpeaking = Boolean(slot.speaking);
      }
    }
  }

  const needBrowser = Boolean(QUICK_S01_OUT || QUICK_MOUTH_OUT || totalMisses > 0);
  let totalFramesRendered = 0;
  let server = null;
  let browser = null;

  try {
    let page = null;
    if (needBrowser) {
      const { chromium } = await import("playwright-core");
      const started = await startServer();
      server = started.server;
      const baseUrl = `http://127.0.0.1:${started.port}`;
      const launchOpts = {
        headless: true,
        args: ["--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=swiftshader"],
      };
      if (CHROME_EXE && fs.existsSync(CHROME_EXE)) {
        launchOpts.executablePath = CHROME_EXE;
      }
      browser = await chromium.launch(launchOpts);
      page = await browser.newPage({ viewport: { width: CANVAS_W, height: CANVAS_H }, deviceScaleFactor: 1 });
      await page.goto(`${baseUrl}/baker.html`, { waitUntil: "networkidle" });
      const initInfo = await page.evaluate(() => window.__initBaker());
      console.log(`[30fps-v28] Ready (UtSystem=${initInfo.hasUtSystem}, dt=${DT_MS.toFixed(3)}ms, beforeModelUpdate=ON, misses=${totalMisses})`);
    } else {
      console.log(`[30fps-cache] 100% cache HIT — skipping Chromium launch!`);
    }

    if (QUICK_MOUTH_OUT) {
      const firstChars = [...charKeys].slice(0, 3);
      const cases = [];
      for (const ck of firstChars) {
        cases.push({ label: `${ck}_idle (neutral)`, ck, emotion: "neutral", mouth: 0.0 });
        cases.push({ label: `${ck}_speak (0.85)`, ck, emotion: "neutral", mouth: 0.85 });
      }
      const shotsOut = [];
      for (const cs of cases) {
        const metaEntry = charMeta[cs.ck] || {};
        const semMap = metaEntry.semantic_motions || {};
        const idleGroup = semMap.idle || "idle01";
        await page.evaluate(
          ({ c, u, idle, guard }) => window.__ensureCharacter(c, u, idle, guard),
          { c: cs.ck, u: `/models/${cs.ck}/model.json`, idle: idleGroup, guard: metaEntry.neutral_mouth_guard || null }
        );
        const expName = resolveExpressionName(metaEntry, cs.emotion);
        const warmInfo = await page.evaluate((a) => window.__startShotMotion(a), {
          charKey: cs.ck, expName, motionGroup: idleGroup, allowClosedEyes: false, warmupFrames: 18, emotion: cs.emotion,
        });
        const res = await page.evaluate((a) => window.__renderBatch(a), {
          charKey: cs.ck, allowClosedEyes: false, mouthSamples: [cs.mouth], startIdx: 0, midCuesByFrame: {}, emotion: cs.emotion,
        });
        const readMouth = res.mouthReadback[0];
        console.log(`[QUICK_MOUTH] ${cs.label}: req=${cs.mouth} readback_mouth=${readMouth.toFixed(3)} mf1=${warmInfo.mouthForm1} mf2=${warmInfo.mouthForm2} eyeL=${warmInfo.eyeL}`);
        if (cs.mouth > 0.5 && readMouth < 0.45) {
          throw new Error(`ASSERT FAIL: ${cs.label} mouthReadback=${readMouth} < 0.45`);
        }
        shotsOut.push({ label: `${cs.label} m=${readMouth.toFixed(2)}`, url: res.frames[0] });
      }
      fs.mkdirSync(path.dirname(QUICK_MOUTH_OUT), { recursive: true });
      const dataUrl = await page.evaluate(async (items) => {
        const c = document.createElement("canvas");
        c.width = items.length * 380;
        c.height = 560;
        const ctx = c.getContext("2d");
        ctx.fillStyle = "#2d2f38";
        ctx.fillRect(0, 0, c.width, c.height);
        const load = (src) => new Promise((res) => { const im = new Image(); im.onload = () => res(im); im.src = src; });
        ctx.font = "bold 18px sans-serif";
        ctx.fillStyle = "#ffd980";
        for (let i = 0; i < items.length; i++) {
          const im = await load(items[i].url);
          ctx.fillText(items[i].label, i * 380 + 16, 28);
          ctx.drawImage(im, i * 380 + 10, 40, 360, 504);
        }
        return c.toDataURL("image/png");
      }, shotsOut);
      fs.writeFileSync(QUICK_MOUTH_OUT, Buffer.from(dataUrl.slice(dataUrl.indexOf(",") + 1), "base64"));
      console.log(`[30fps-v28] QUICK_MOUTH saved -> ${QUICK_MOUTH_OUT} (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
      return;
    }

    if (QUICK_S01_OUT) {
      const shot0 = manifest.shots[0];
      const quickFrames = [];
      for (const side of ["left", "right"]) {
        const slot = shot0.stage?.[side];
        if (!slot) {
          quickFrames.push([]);
        } else {
          const ck = slot.character;
          const metaEntry = charMeta[ck] || {};
          const semMap = metaEntry.semantic_motions || {};
          const idleGroup = semMap.idle || "idle01";
          await page.evaluate(
            ({ c, u, idle, guard }) => window.__ensureCharacter(c, u, idle, guard),
            { c: ck, u: `/models/${ck}/model.json`, idle: idleGroup, guard: metaEntry.neutral_mouth_guard || null }
          );
          const expName = resolveExpressionName(metaEntry, slot.emotion);
          const motionGroup = semMap[slot.motion || "idle"] || idleGroup;
          const warmInfo = await page.evaluate((a) => window.__startShotMotion(a), {
            charKey: ck, expName, motionGroup, allowClosedEyes: false, warmupFrames: 24,
          });
          console.log(`[QUICK_S01] ${side} (${ck}) warmed:`, warmInfo);
          const res = await page.evaluate((a) => window.__renderBatch(a), {
            charKey: ck, allowClosedEyes: false, mouthSamples: [0, 0.25, 0.45, 0.2, 0], startIdx: 0, midCuesByFrame: {},
          });
          quickFrames.push(res.frames);
        }
      }
      fs.mkdirSync(path.dirname(QUICK_S01_OUT), { recursive: true });
      const dataUrl = await page.evaluate(async ([leftArr, rightArr]) => {
        const c = document.createElement("canvas");
        c.width = 5 * 360;
        c.height = 2 * 504;
        const ctx = c.getContext("2d");
        ctx.fillStyle = "#26282e";
        ctx.fillRect(0, 0, c.width, c.height);
        const load = (src) => new Promise((res) => { const im = new Image(); im.onload = () => res(im); im.src = src; });
        for (let r = 0; r < 2; r++) {
          const arr = r === 0 ? leftArr : rightArr;
          for (let i = 0; i < arr.length; i++) {
            const im = await load(arr[i]);
            ctx.drawImage(im, i * 360, r * 504, 360, 504);
          }
        }
        return c.toDataURL("image/png");
      }, quickFrames);
      fs.writeFileSync(QUICK_S01_OUT, Buffer.from(dataUrl.slice(dataUrl.indexOf(",") + 1), "base64"));
      console.log(`[30fps-v26] QUICK_S01 saved -> ${QUICK_S01_OUT} (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
      return;
    }

    let cachedBlankPngBuf = null;
    for (const side of ["left", "right"]) {
      const ts = Date.now();
      const plans = shotPlans[side];
      const sideTotalFrames = plans.reduce((acc, p) => acc + p.nFrames, 0);
      let hits = 0;
      let misses = 0;
      const hairAgg = { frontMin: 999, frontMax: -999, sideMin: 999, sideMax: -999, backMin: 999, backMax: -999 };
      const proresClips = [];
      const webmClips = [];

      for (const plan of plans) {
        const { shot, slot, nFrames, cacheKey, proresCache, webmCache, hit } = plan;
        proresClips.push(proresCache);
        webmClips.push(webmCache);

        if (hit) {
          hits++;
          console.log(`[30fps-cache] HIT  ${shot.shot_id}_${side} key=${cacheKey} (${nFrames}f)`);
          continue;
        }
        misses++;

        const tmpMov = path.join(CACHE_DIR, `${cacheKey}_prores.tmp.${process.pid}.mov`);
        const tmpWebm = path.join(CACHE_DIR, `${cacheKey}_webm.tmp.${process.pid}.webm`);
        const writers = {
          [side]: [
            { kind: "prores", writer: makeProresWriter(tmpMov) },
            { kind: "webm", writer: makeWebmAlphaWriter(tmpWebm) },
          ],
        };

        try {
          if (!slot) {
            if (!cachedBlankPngBuf) {
              const blankDataUrl = await page.evaluate(() => window.__makeTransparentFrame());
              cachedBlankPngBuf = Buffer.from(blankDataUrl.slice(blankDataUrl.indexOf(",") + 1), "base64");
            }
            for (let f = 0; f < nFrames; f++) {
              await Promise.all(writers[side].map((entry) => entry.writer.writePng(cachedBlankPngBuf)));
            }
            await Promise.all(writers[side].map((entry) => entry.writer.close()));
            if (!isValidCachedFile(tmpMov) || !isValidCachedFile(tmpWebm)) {
              throw new Error(`Empty temp empty-slot cache file for ${shot.shot_id}_${side}`);
            }
            fs.renameSync(tmpMov, proresCache);
            fs.renameSync(tmpWebm, webmCache);
            totalFramesRendered += nFrames;
            console.log(`[30fps-v28] MISS ${shot.shot_id}_${side} (empty) key=${cacheKey} -> ${nFrames}f transparent`);
            continue;
          }

          const { ck, isEnter, isExit, prevSpeaking, idleGroup, expName, motionGroup, allowClosedEyes, allMouth, synthetic, midCuesByFrame, activeSpeakerSide } = plan;
          const transitionCfg = {
            side,
            nFrames,
            enter: isEnter,
            exit: isExit,
            prevSpeaking,
            speaking: Boolean(slot.speaking),
          };
          const metaEntry = charMeta[ck] || {};
          const ensureRes = await page.evaluate(
            ({ c, u, idle, guard }) => window.__ensureCharacter(c, u, idle, guard),
            { c: ck, u: `/models/${ck}/model.json`, idle: idleGroup, guard: metaEntry.neutral_mouth_guard || null }
          );

          await page.evaluate((a) => window.__startShotMotion(a), {
            charKey: ck, expName, motionGroup, allowClosedEyes, warmupFrames: ensureRes.prewarmed ? 28 : 12, emotion: slot.emotion,
          });

          let totalIdleRestarts = 0;
          let totalCueHits = 0;
          let shotMouthAll = [];
          const sideCenter = CHAR_CENTER_LAYOUT[side] || CHAR_CENTER_LAYOUT.left;
          const pivotX = STAGE_W * 0.5 - (sideCenter.centerX - CANVAS_W * 0.5);
          const pivotY = STAGE_SPLIT_Y * 0.5 - (sideCenter.centerY - CANVAS_H * 0.5);
          const BATCH = 25;
          for (let idx = 0; idx < nFrames; idx += BATCH) {
            const slice = allMouth.slice(idx, idx + BATCH);
            const camSlice = [];
            for (let j = 0; j < slice.length; j++) {
              const cam = evaluateCameraFrame(
                shot.camera,
                idx + j,
                nFrames,
                STAGE_W,
                STAGE_SPLIT_Y,
                activeSpeakerSide,
                shot.director
              );
              camSlice.push({ ...cam, pivotX, pivotY });
            }
            const wantRawFrames = writers[side].some((entry) => entry.kind === "webm");
            const res = await page.evaluate(
              (a) => window.__renderBatch(a),
              { charKey: ck, allowClosedEyes, mouthSamples: slice, startIdx: idx, midCuesByFrame, emotion: slot.emotion, transitionCfg, cameraSamples: camSlice, wantRawFrames }
            );
            totalIdleRestarts += res.idleRestarts;
            totalCueHits += res.cueHits;
            shotMouthAll = shotMouthAll.concat(res.mouthReadback || []);
            hairAgg.frontMin = Math.min(hairAgg.frontMin, res.hairStats.frontMin);
            hairAgg.frontMax = Math.max(hairAgg.frontMax, res.hairStats.frontMax);
            hairAgg.sideMin = Math.min(hairAgg.sideMin, res.hairStats.sideMin);
            hairAgg.sideMax = Math.max(hairAgg.sideMax, res.hairStats.sideMax);
            hairAgg.backMin = Math.min(hairAgg.backMin, res.hairStats.backMin);
            hairAgg.backMax = Math.max(hairAgg.backMax, res.hairStats.backMax);

            for (let k = 0; k < res.frames.length; k++) {
              const url = res.frames[k];
              const camBuf = Buffer.from(url.slice(url.indexOf(",") + 1), "base64");
              const rawUrl = res.rawFrames ? res.rawFrames[k] : null;
              const rawBuf = rawUrl ? Buffer.from(rawUrl.slice(rawUrl.indexOf(",") + 1), "base64") : camBuf;
              await Promise.all(
                writers[side].map((entry) => entry.writer.writePng(entry.kind === "webm" ? rawBuf : camBuf))
              );
            }
          }
          const mValid = shotMouthAll.filter((v) => v >= 0);
          const mMean = mValid.length ? mValid.reduce((a, b) => a + b, 0) / mValid.length : 0;
          const mMax = mValid.length ? Math.max(...mValid) : 0;
          if (slot.speaking && mMax < 0.45) {
            throw new Error(`MOUTH ASSERT FAIL: ${shot.shot_id}_${side} (${ck}) speaking mMax=${mMax.toFixed(3)} < 0.45`);
          }
          if (!slot.speaking && mMax > 0.05) {
            throw new Error(`MOUTH ASSERT FAIL: ${shot.shot_id}_${side} (${ck}) silent mMax=${mMax.toFixed(3)} > 0.05`);
          }

          await Promise.all(writers[side].map((entry) => entry.writer.close()));
          if (!isValidCachedFile(tmpMov) || !isValidCachedFile(tmpWebm)) {
            throw new Error(`Empty temp cache file for ${shot.shot_id}_${side}`);
          }
          fs.renameSync(tmpMov, proresCache);
          fs.renameSync(tmpWebm, webmCache);
          totalFramesRendered += nFrames;
          console.log(
            `[30fps-v28] MISS ${shot.shot_id}_${side} (${ck}, key=${cacheKey}, spk=${Boolean(slot.speaking)}, mMean=${mMean.toFixed(3)}, mMax=${mMax.toFixed(3)}, cues=${totalCueHits}, idle=${totalIdleRestarts}, lip=${synthetic ? "rhythm" : "rms"}) -> ${nFrames}f`
          );
        } catch (err) {
          try { fs.rmSync(tmpMov, { force: true }); } catch (_e) {}
          try { fs.rmSync(tmpWebm, { force: true }); } catch (_e) {}
          throw err;
        }
      }

      const outMov = side === "left" ? leftMov : rightMov;
      const outWebm = side === "left" ? leftWebm : rightWebm;
      const pConcat = concatClips(proresClips, outMov, sideTotalFrames, "prores");
      const wConcat = concatClips(webmClips, outWebm, sideTotalFrames, "webm");
      const concatMs = pConcat.ms + wConcat.ms;
      console.log(
        `[30fps-cache] side=${side} hits=${hits}/${plans.length} misses=${misses}/${plans.length} concat_ms=${concatMs} (prores=${pConcat.method}:${pConcat.frames}f, webm=${wConcat.method}:${wConcat.frames}f)`
      );
      const movMb = (fs.statSync(outMov).size / 1024 / 1024).toFixed(2);
      const webmMb = (fs.statSync(outWebm).size / 1024 / 1024).toFixed(2);
      console.log(
        `[30fps-v26] ${side} DONE: ${sideTotalFrames}f in ${((Date.now() - ts) / 1000).toFixed(1)}s | MOV=${movMb}MB | WebM=${webmMb}MB | hairF=[${hairAgg.frontMin.toFixed(3)},${hairAgg.frontMax.toFixed(3)}] hairS=[${hairAgg.sideMin.toFixed(3)},${hairAgg.sideMax.toFixed(3)}] hairB=[${hairAgg.backMin.toFixed(3)},${hairAgg.backMax.toFixed(3)}]`
      );
    }
  } finally {
    if (browser) await browser.close();
    if (server) server.close();
  }

  console.log(`[30fps-v26] ALL DONE: rendered=${totalFramesRendered} frames in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
