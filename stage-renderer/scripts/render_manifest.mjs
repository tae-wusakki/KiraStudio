import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";

const args = process.argv.slice(2);
function getArg(name) {
  const idx = args.indexOf(name);
  return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : null;
}

const manifestArg = getArg("--manifest");
const outArg = getArg("--out");
const clipsProjectArg = getArg("--clips-project");
if (!manifestArg || !outArg) {
  console.error("Usage: node scripts/render_manifest.mjs --manifest <manifest.json> --out <output.mp4> [--clips-project <id>]");
  process.exit(1);
}

const projectRoot = path.resolve(import.meta.dirname, "..");
const jobDir = path.join(projectRoot, "public", "job");
const audioOutDir = path.join(jobDir, "audio");
fs.mkdirSync(audioOutDir, { recursive: true });

const manifest = JSON.parse(fs.readFileSync(manifestArg, "utf-8"));

const left30 = path.join(projectRoot, "public", "assets", "clips_30fps", manifest.project_id, "left_30fps_alpha.webm");
const right30 = path.join(projectRoot, "public", "assets", "clips_30fps", manifest.project_id, "right_30fps_alpha.webm");
const clipsManifestPath = path.join(
  projectRoot,
  "public",
  "assets",
  "live2d",
  "clips",
  manifest.project_id,
  "clips_manifest.json"
);
const fallbackClipsManifestPath = clipsProjectArg
  ? path.join(
      projectRoot,
      "public",
      "assets",
      "live2d",
      "clips",
      clipsProjectArg,
      "clips_manifest.json"
    )
  : null;
if (fs.existsSync(left30) && fs.existsSync(right30)) {
  manifest.dynamic_video_tracks = {
    left: `assets/clips_30fps/${manifest.project_id}/left_30fps_alpha.webm`,
    right: `assets/clips_30fps/${manifest.project_id}/right_30fps_alpha.webm`,
    fps: 30,
  };
  manifest.dynamic_clips = null;
  console.log(`Attached TRUE 30fps VP9 Alpha video tracks for ${manifest.project_id}`);
} else if (fs.existsSync(clipsManifestPath)) {
  manifest.dynamic_clips = JSON.parse(fs.readFileSync(clipsManifestPath, "utf-8"));
  console.log(`Attached dynamic_clips for ${manifest.project_id} (fps=${manifest.dynamic_clips.fps})`);
} else if (fallbackClipsManifestPath && fs.existsSync(fallbackClipsManifestPath)) {
  manifest.dynamic_clips = JSON.parse(fs.readFileSync(fallbackClipsManifestPath, "utf-8"));
  manifest.dynamic_clips.source_project_id = clipsProjectArg;
  console.log(`Attached dynamic_clips from ${clipsProjectArg} for ${manifest.project_id} (fps=${manifest.dynamic_clips.fps})`);
}

// Strict asset pre-check before writing runtime job/manifest.json: never substitute placeholders.
const publicRoot = path.join(projectRoot, "public");
const missingAssets = [];
const checkAsset = (rel, label) => {
  if (!rel || typeof rel !== "string") return;
  const full = path.join(publicRoot, rel);
  if (!fs.existsSync(full)) {
    missingAssets.push(`${label}: ${rel}`);
  }
};
checkAsset(manifest.bgm, "BGM");
checkAsset(manifest.default_bg, "默认背景");
for (const shot of manifest.shots || []) {
  checkAsset(shot.background, `${shot.shot_id} 背景覆盖`);
  const mode = String(shot.visual_mode || "stage_2d").toLowerCase();
  if (mode === "static" || mode === "comfy_t2i") {
    checkAsset(shot.image_path, `${shot.shot_id} 画面`);
  }
  if (mode === "comfy_i2v" || mode === "comfy_lipsync") {
    checkAsset(shot.video_clip, `${shot.shot_id} 视频片段`);
  }
  for (const prop of shot.props || []) {
    if (prop && prop.image) {
      checkAsset(prop.image, `${shot.shot_id} ${prop.style === "chibi" ? "Q版" : "道具"} ${prop.id || ""}`.trim());
    }
  }
  for (const cue of shot.sfx || []) {
    if (cue && cue.name) {
      checkAsset(`assets/sfx/${cue.name}.wav`, `${shot.shot_id} 音效 ${cue.name}`);
    }
  }
}
if (missingAssets.length > 0) {
  console.error("MISSING_ASSETS:\n" + missingAssets.map((m) => `  - ${m}`).join("\n"));
  process.exit(1);
}

for (const shot of manifest.shots) {
  if (shot.audio_path && fs.existsSync(shot.audio_path)) {
    const fname = path.basename(shot.audio_path);
    fs.copyFileSync(shot.audio_path, path.join(audioOutDir, fname));
    shot.audio_path = `job/audio/${fname}`;
  }
  if (shot.video_clip && fs.existsSync(shot.video_clip)) {
    const vname = path.basename(shot.video_clip);
    fs.copyFileSync(shot.video_clip, path.join(audioOutDir, vname));
    shot.video_clip = `job/audio/${vname}`;
  }
}

fs.writeFileSync(path.join(jobDir, "manifest.json"), JSON.stringify(manifest, null, 2), "utf-8");

const compositionId = manifest.template === "galgame_16x9" ? "GalgameStage" : "ManzaiStage";
const chromeExe = process.env.KIRA_CHROME_EXE || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const remotionBin = path.join(projectRoot, "node_modules", "@remotion", "cli", "remotion-cli.js");
fs.mkdirSync(path.dirname(path.resolve(outArg)), { recursive: true });

const remotionArgs = [
  remotionBin,
  "render",
  "src/index.ts",
  compositionId,
  path.resolve(outArg),
];
if (chromeExe && fs.existsSync(chromeExe)) {
  remotionArgs.push(`--browser-executable=${chromeExe}`);
}
remotionArgs.push("--codec=h264", "--log=info");

console.log(`Rendering Remotion composition ${compositionId} -> ${outArg}`);
execFileSync(process.execPath, remotionArgs, { cwd: projectRoot, stdio: "inherit" });
