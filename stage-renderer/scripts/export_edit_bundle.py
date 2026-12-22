"""Export Plan A editable multi-track bundle (edit_bundle/) — V2.6 fixed edition.

Fixes:
- Unique prop filenames: <shot_id>_<id>_<style>.png (eliminates S05/S06 cat_visual overwrite)
- Accurate cross-shot prop duration based on explicit `exit`/`swap` rules + 1.4s cap on burst_ephemeral
- Exact frame-accurate total_frames matching character MOVs & Remotion (0 frame drift)
- Highest-priority lookup in user's private sticker library (<sticker_library>/ready/)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import wave
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dubbing_pipeline.video.camera import evaluate_camera_frame, normalize_camera_spec

FPS = 30
SPLIT_Y = 980
W, H = 1080, 1920

# Exact slot specs mirroring stage-renderer/src/physics/simulateSplitStage.ts
SLOT_SPECS = {
    "center": (540, 1305, 460, 390),
    "left": (225, 1320, 270, 270),
    "right": (855, 1320, 270, 270),
    "badge_tl": (235, 1135, 270, 270),
    "badge_tr": (845, 1135, 270, 270),
    "badge_br": (845, 1475, 270, 270),
}

DEFAULT_MANIFEST = Path(os.environ.get("KIRA_MANIFEST_PATH", "output/demo_sample/manifest.json"))
PUBLIC_DIR = Path(os.environ.get("KIRA_PUBLIC_DIR", "stage-renderer/public"))
PRIVATE_READY_DIR = Path(os.environ.get("KIRA_STICKER_DIR", "assets/stickers")) / "ready"


def fmt_srt_time(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def resolve_prop_source(rel_path: str) -> Path:
    stem = Path(rel_path).stem
    if PRIVATE_READY_DIR.exists():
        cand = PRIVATE_READY_DIR / f"{stem}.png"
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    return PUBLIC_DIR / rel_path


def build_bottom_bg(mode: str) -> Image.Image:
    bh = H - SPLIT_Y
    if mode in ("street_alley", "sunny_street", "studio_corridor"):
        p = PUBLIC_DIR / "assets" / "bg" / f"{mode}.png"
        if p.exists():
            with Image.open(p) as im:
                return im.convert("RGB").resize((W, bh), Image.Resampling.LANCZOS)
    if mode == "chuni_purple":
        yy, xx = np.mgrid[0:bh, 0:W]
        dx = (xx - W / 2) / (W * 0.65)
        dy = (yy - bh * 0.42) / (bh * 0.65)
        r = np.clip(np.sqrt(dx * dx + dy * dy), 0, 1)
        c0 = np.array([75, 29, 99], dtype=np.float32)
        c1 = np.array([21, 7, 34], dtype=np.float32)
        rgb = np.clip(c0 * (1 - r[:, :, None]) + c1 * r[:, :, None], 0, 255).astype(np.uint8)
        im = Image.fromarray(rgb, mode="RGB").convert("RGBA")
        ov = Image.new("RGBA", (W, bh), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        cx, cy = W // 2, 340
        for deg in range(0, 360, 10):
            ang = math.radians(deg)
            a1, a2 = ang - 0.025, ang + 0.025
            pts = [(cx, cy), (cx + math.cos(a1) * 950, cy + math.sin(a1) * 950), (cx + math.cos(a2) * 950, cy + math.sin(a2) * 950)]
            d.polygon(pts, fill=(228, 181, 255, 65) if deg % 20 == 0 else (158, 76, 224, 42))
        return Image.alpha_composite(im, ov).convert("RGB")
    if mode == "warm_sun":
        yy, xx = np.mgrid[0:bh, 0:W]
        t = np.clip((xx / W * 0.55 + yy / bh * 0.45), 0, 1)
        c0 = np.array([255, 253, 244], dtype=np.float32)
        c1 = np.array([251, 224, 168], dtype=np.float32)
        rgb = np.clip(c0 * (1 - t[:, :, None]) + c1 * t[:, :, None], 0, 255).astype(np.uint8)
        return Image.fromarray(rgb, mode="RGB")
    im = Image.new("RGB", (W, bh), (250, 246, 238))
    d = ImageDraw.Draw(im)
    for x in range(0, W, 34):
        d.line((x, 0, x, bh), fill=(232, 225, 214), width=1)
    for y in range(0, bh, 34):
        d.line((0, y, W, y), fill=(232, 225, 214), width=1)
    return im


def make_polaroid_png(src_img: Path, out_png: Path, is_center: bool = True, tape_color=(244, 182, 194, 205)) -> None:
    card_w = 410 if is_center else 250
    img_h = 280 if is_center else 178
    pad_s = 16 if is_center else 12
    pad_b = 28 if is_center else 20
    cw, ch = card_w, pad_s + img_h + pad_b
    canvas = Image.new("RGBA", (cw + 40, ch + 40), (0, 0, 0, 0))
    sh = Image.new("RGBA", (cw, ch), (40, 28, 18, 55))
    sh_c = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sh_c.paste(sh, (20, 28))
    sh_c = sh_c.filter(ImageFilter.GaussianBlur(radius=8))
    canvas = Image.alpha_composite(canvas, sh_c)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((20, 22, 20 + cw, 22 + ch), radius=6, fill=(255, 253, 248, 255), outline=(210, 200, 188, 180), width=2)
    with Image.open(src_img) as im:
        rgb = im.convert("RGB")
        iw, ih = card_w - 2 * pad_s, img_h
        sw, sh0 = rgb.size
        sc = max(iw / sw, ih / sh0) * 1.16
        nw, nh = int(round(sw * sc)), int(round(sh0 * sc))
        rs = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
        crop = rs.crop(((nw - iw) // 2, (nh - ih) // 2, (nw + iw) // 2, (nh + ih) // 2))
        canvas.paste(crop, (20 + pad_s, 22 + pad_s))
    tw, th = (116, 28) if is_center else (82, 22)
    canvas.alpha_composite(Image.new("RGBA", (tw, th), tape_color), (20 + (cw - tw) // 2, 8))
    canvas.save(out_png, format="PNG")


def read_wav_f32(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return sr, data


def write_wav_s16(path: Path, sr: int, data: np.ndarray) -> None:
    pcm = (np.clip(data, -0.99, 0.99) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def resample_linear(arr: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(arr) == 0:
        return arr
    new_len = max(1, int(round(len(arr) * dst_sr / src_sr)))
    return np.interp(np.linspace(0, 1, new_len), np.linspace(0, 1, len(arr)), arr).astype(np.float32)


def merge_consecutive_backgrounds(shot_timings: list[dict], fps: int = FPS) -> list[dict]:
    """Merge consecutive shots with identical theater_bg into continuous V1 clips."""
    merged_bg_items: list[dict] = []
    for b in shot_timings:
        mode = b.get("theater_bg") or "notebook"
        if merged_bg_items and merged_bg_items[-1]["theater_bg"] == mode and (
            merged_bg_items[-1]["start_frame"] + merged_bg_items[-1]["duration_frames"] == b["start_frame"]
        ):
            merged_bg_items[-1]["duration_frames"] += b["duration_frames"]
            merged_bg_items[-1]["duration_sec"] = round(merged_bg_items[-1]["duration_frames"] / fps, 4)
            merged_bg_items[-1]["shot_ids"].append(b["shot_id"])
        else:
            merged_bg_items.append({
                "shot_id": b["shot_id"],
                "shot_ids": [b["shot_id"]],
                "start_frame": b["start_frame"],
                "duration_frames": b["duration_frames"],
                "start_sec": b["start_sec"],
                "duration_sec": b["duration_sec"],
                "theater_bg": mode,
            })
    return merged_bg_items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    bundle_dir = manifest_path.parent / "edit_bundle"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    for sub in ("01_background", "02_characters_30fps_alpha", "03_props_and_stamps", "04_subtitles", "05_audio"):
        (bundle_dir / sub).mkdir(parents=True, exist_ok=True)

    # Clean stale prop & clip artifacts so Resolve never merges old S05/S06 PNGs
    props_dir = bundle_dir / "03_props_and_stamps"
    if props_dir.exists():
        for old_f in props_dir.iterdir():
            if old_f.is_file():
                old_f.unlink()
            elif old_f.is_dir():
                shutil.rmtree(old_f)
    bg_clips_dir = bundle_dir / "01_background" / "clips"
    if bg_clips_dir.exists():
        shutil.rmtree(bg_clips_dir)
    bg_clips_dir.mkdir(parents=True, exist_ok=True)
    prop_clips_dir = bundle_dir / "03_props_and_stamps" / "clips"
    prop_clips_dir.mkdir(parents=True, exist_ok=True)

    # 1. Backgrounds (prefer KIRA_PACK_DIR, fallback PUBLIC_DIR, then solid canvas)
    rel_bg = m.get("default_bg") or "assets/bg/bg_studio.png"
    bg_src: Path | None = None
    search_roots = []
    env_pack_dir = os.environ.get("KIRA_PACK_DIR")
    if env_pack_dir:
        search_roots.append(Path(env_pack_dir).resolve())
    search_roots.append(PUBLIC_DIR.resolve())
    for root in search_roots:
        cand = (root / rel_bg).resolve()
        if (cand == root or root in cand.parents) and cand.is_file():
            bg_src = cand
            break
    if bg_src is not None:
        with Image.open(bg_src) as bg_im:
            bg_rgb = bg_im.convert("RGB")
            sc = max(W / bg_rgb.width, SPLIT_Y / bg_rgb.height)
            nw, nh = int(round(bg_rgb.width * sc)), int(round(bg_rgb.height * sc))
            rs = bg_rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            top_bg = rs.crop(((nw - W) // 2, (nh - SPLIT_Y) // 2, (nw + W) // 2, (nh + SPLIT_Y) // 2))
    else:
        top_bg = Image.new("RGB", (W, SPLIT_Y), (242, 238, 232))
    top_bg.save(bundle_dir / "01_background" / "top_circle_lounge_1080x980.png")

    for mode in ("notebook", "chuni_purple", "warm_sun", "street_alley", "sunny_street", "studio_corridor"):
        bot = build_bottom_bg(mode)
        bot.save(bundle_dir / "01_background" / f"bottom_{mode}_1080x940.png")
        full = Image.new("RGB", (W, H), (255, 255, 255))
        full.paste(top_bg, (0, 0))
        full.paste(bot, (0, SPLIT_Y))
        ImageDraw.Draw(full).rectangle((0, SPLIT_Y - 4, W, SPLIT_Y + 4), fill=(252, 240, 245))
        full.save(bundle_dir / "01_background" / f"bg_{mode}_1080x1920.png")

    # 2. Exact frame-accurate timeline (matches bake_live2d_30fps_alpha.mjs & Remotion identically!)
    sr_out = 48000
    shot_timings: list[dict] = []
    voice_chunks: list[np.ndarray] = []
    speaking_spans: list[tuple[float, float]] = []
    sfx_cues: list[dict] = []
    srt_lines: list[str] = []
    srt_idx = 1

    # Prop lifecycle tracker (exact exit/swap + 1.4s cap for burst_ephemeral)
    live_props: dict[str, dict] = {}
    prop_tracks: list[dict] = []
    tape_palette = [(244, 182, 194, 205), (181, 216, 235, 205), (232, 210, 166, 205), (201, 182, 228, 205)]

    cursor_f = 0
    camera_segments: list[dict] = []
    for s in m["shots"]:
        audio_f = max(1, round(float(s["duration_sec"]) * FPS))
        pause_f = max(0, round(float(s.get("pause_after", 0)) * FPS))
        dur_f = max(15, audio_f + pause_f)
        start_f = cursor_f
        end_f = cursor_f + dur_f
        start_sec = start_f / FPS
        dur_sec = dur_f / FPS

        stage_obj = s.get("stage") or {}
        if (stage_obj.get("left") or {}).get("speaking"):
            active_speaker_side = "left"
        elif (stage_obj.get("right") or {}).get("speaking"):
            active_speaker_side = "right"
        else:
            active_speaker_side = "center"
        cam_spec = normalize_camera_spec(s.get("camera"), s.get("director"))
        resolved_target = active_speaker_side if cam_spec.target == "auto" else cam_spec.target
        cam_seg = {
            "shot_id": s["shot_id"],
            "start_frame": start_f,
            "duration_frames": dur_f,
            "framing": cam_spec.framing,
            "move": cam_spec.move,
            "target": cam_spec.target,
            "resolved_target": resolved_target,
            "active_speaker_side": active_speaker_side,
            "intensity": cam_spec.intensity,
            "transition_frames": cam_spec.transition_frames,
        }
        camera_segments.append(cam_seg)

        shot_timings.append({
            "shot_id": s["shot_id"],
            "start_frame": start_f,
            "duration_frames": dur_f,
            "start_sec": round(start_sec, 4),
            "duration_sec": round(dur_sec, 4),
            "audio_sec": round(float(s["duration_sec"]), 4),
            "theater_bg": s.get("theater_bg") or "notebook",
        })

        # Voice
        vsr, vdata = read_wav_f32(Path(s["audio_path"]))
        vdata = resample_linear(vdata, vsr, sr_out)
        target_len = int(round(dur_sec * sr_out))
        padded = np.zeros(target_len, dtype=np.float32)
        copy_n = min(len(vdata), target_len)
        padded[:copy_n] = vdata[:copy_n]
        voice_chunks.append(padded)
        speaking_spans.append((start_sec, start_sec + float(s["duration_sec"])))

        # SRT
        for ch in s.get("subtitle_chunks") or []:
            cs = start_sec + float(ch["start_sec"])
            ce = start_sec + float(ch["end_sec"])
            srt_lines.append(f"{srt_idx}\n{fmt_srt_time(cs)} --> {fmt_srt_time(ce)}\n{ch['text']}\n")
            srt_idx += 1

        # SFX
        for cue in s.get("sfx") or []:
            sfx_cues.append({
                "shot_id": s["shot_id"],
                "name": cue["name"],
                "at_sec": round(start_sec + float(cue.get("at_sec", 0)), 4),
                "volume": float(cue.get("volume", 0.85)),
            })

        # Props (close exited/swapped props accurately, spawn uniquely named PNGs)
        for p in s.get("props") or []:
            pid = p["id"]
            ev_f = start_f + round(float(p.get("at_sec", 0)) * FPS)
            if p.get("anim") == "exit":
                if pid in live_props:
                    rec = live_props.pop(pid)
                    rec["end_frame"] = max(rec["start_frame"] + 1, ev_f)
                    prop_tracks.append(rec)
                continue
            if not p.get("image"):
                continue
            src = resolve_prop_source(p["image"])
            if not src.exists():
                continue

            # If replacing an active prop with same id (e.g. S05 -> S06 cat_visual swap), close the old one here!
            if pid in live_props:
                old = live_props.pop(pid)
                old["end_frame"] = max(old["start_frame"] + 1, ev_f)
                prop_tracks.append(old)

            style = p.get("style") or "sticker"
            slot = p.get("slot") or "center"
            phys = p.get("physics") or ""
            # Non-sequential unique filename (prevents Resolve image-sequence collapsing like S[05-06]_*)
            out_name = f"{s['shot_id']}_{pid}_{src.stem}_{style}.png"
            out_fp = bundle_dir / "03_props_and_stamps" / out_name
            if style == "polaroid":
                tc = tape_palette[len(pid) % len(tape_palette)]
                make_polaroid_png(src, out_fp, is_center=(slot == "center"), tape_color=tc)
            else:
                shutil.copy2(src, out_fp)

            with Image.open(out_fp) as _im:
                src_w, src_h = _im.size
            prop_scale = float(p.get("scale", 1.0))
            cx, cy, max_w, max_h = SLOT_SPECS.get(slot, (540, 1305, 360, 300))
            if style == "chibi":
                max_w, max_h = min(max_w, 250), min(max_h, 250)
            c_sc = min(max_w / max(1, src_w), max_h / max(1, src_h))
            target_w = round(src_w * c_sc * prop_scale, 2)
            target_h = round(src_h * c_sc * prop_scale, 2)

            rec = {
                "shot_id": s["shot_id"],
                "id": pid,
                "file": f"03_props_and_stamps/{out_name}",
                "slot": slot,
                "style": style,
                "physics": phys,
                "scale": prop_scale,
                "src_w": src_w,
                "src_h": src_h,
                "target_w": target_w,
                "target_h": target_h,
                "center_x": cx,
                "center_y": cy,
                "start_frame": ev_f,
                "end_frame": None,
            }
            if phys == "burst_ephemeral":
                # Strict 1.4s TTL capped at shot boundary
                rec["end_frame"] = min(end_f, ev_f + 42)
                prop_tracks.append(rec)
            else:
                live_props[pid] = rec

        cursor_f = end_f

    total_frames = cursor_f
    total_sec = total_frames / FPS
    for rec in live_props.values():
        rec["end_frame"] = total_frames
        prop_tracks.append(rec)
    prop_tracks.sort(key=lambda r: (r["start_frame"], r["slot"]))
    def make_exact_mov(src_png: Path, out_mov: Path, frames: int) -> None:
        import subprocess
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-loop", "1", "-framerate", str(FPS), "-i", str(src_png),
            "-frames:v", str(max(1, frames)),
            "-c:v", "png", "-pix_fmt", "rgba",
            "-an", str(out_mov),
        ]
        subprocess.run(cmd, check=True)

    for r in prop_tracks:
        r["at_sec"] = round(r["start_frame"] / FPS, 4)
        r["end_sec"] = round(r["end_frame"] / FPS, 4)
        r["duration_frames"] = max(1, r["end_frame"] - r["start_frame"])
        src_png = bundle_dir / r["file"]
        mov_name = f"{Path(r['file']).stem}_{r['duration_frames']}f.mov"
        mov_rel = f"03_props_and_stamps/clips/{mov_name}"
        make_exact_mov(src_png, bundle_dir / mov_rel, r["duration_frames"])
        r["resolve_file"] = mov_rel

    # Merge consecutive shots with identical theater_bg into continuous V1 clips (+2f tail pad to prevent Resolve 1f gaps)
    merged_bg_items = merge_consecutive_backgrounds(shot_timings, fps=FPS)
    cam_by_shot = {seg["shot_id"]: seg for seg in camera_segments}

    def render_camera_bg_mov(
        top_img: Image.Image,
        bot_img: Image.Image,
        segs: list[dict],
        out_mov: Path,
        pad_frames: int = 2,
    ) -> None:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(FPS),
            "-i", "pipe:0",
            "-c:v", "png", "-pix_fmt", "rgba",
            "-an", str(out_mov),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        cx, cy = W * 0.5, SPLIT_Y * 0.5
        last_bytes = b""
        try:
            for seg in segs:
                seg_dur = int(seg["duration_frames"])
                is_dyn = seg["move"] != "none" or seg["framing"] != "wide"
                if not is_dyn:
                    frame_canvas = Image.new("RGB", (W, H), (255, 255, 255))
                    frame_canvas.paste(top_img, (0, 0))
                    frame_canvas.paste(bot_img, (0, SPLIT_Y))
                    ImageDraw.Draw(frame_canvas).rectangle((0, SPLIT_Y - 4, W, SPLIT_Y + 4), fill=(252, 240, 245))
                    raw = frame_canvas.tobytes()
                    for _ in range(seg_dur):
                        proc.stdin.write(raw)
                    last_bytes = raw
                    continue

                for f_idx in range(seg_dur):
                    cam = evaluate_camera_frame(
                        seg,
                        f_idx,
                        seg_dur,
                        W,
                        SPLIT_Y,
                        active_speaker_side=seg.get("active_speaker_side", "center"),
                    )
                    rad = math.radians(cam.rotate_deg)
                    cos_a = math.cos(rad)
                    sin_a = math.sin(rad)
                    inv_s = 1.0 / max(1e-6, cam.scale)
                    a = cos_a * inv_s
                    b = sin_a * inv_s
                    d = -sin_a * inv_s
                    e = cos_a * inv_s
                    c = cx - (a * (cx + cam.tx) + b * (cy + cam.ty))
                    f = cy - (d * (cx + cam.tx) + e * (cy + cam.ty))
                    warped_top = top_img.transform(
                        (W, SPLIT_Y),
                        Image.Transform.AFFINE,
                        (a, b, c, d, e, f),
                        resample=Image.Resampling.BICUBIC,
                    )
                    frame_canvas = Image.new("RGB", (W, H), (255, 255, 255))
                    frame_canvas.paste(warped_top, (0, 0))
                    frame_canvas.paste(bot_img, (0, SPLIT_Y))
                    ImageDraw.Draw(frame_canvas).rectangle((0, SPLIT_Y - 4, W, SPLIT_Y + 4), fill=(252, 240, 245))
                    last_bytes = frame_canvas.tobytes()
                    proc.stdin.write(last_bytes)
            for _ in range(max(0, pad_frames)):
                if last_bytes:
                    proc.stdin.write(last_bytes)
        finally:
            proc.stdin.close()
            stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg camera BG render failed (exit={rc}): {stderr_out}")

    for idx_bg, b in enumerate(merged_bg_items, start=1):
        mode = b["theater_bg"]
        bg_png = bundle_dir / "01_background" / f"bg_{mode}_1080x1920.png"
        if not bg_png.exists():
            bg_png = bundle_dir / "01_background" / "bg_notebook_1080x1920.png"
        mov_name = f"BG{idx_bg:02d}_{mode}_{b['duration_frames']}f.mov"
        mov_rel = f"01_background/clips/{mov_name}"
        group_segs = [cam_by_shot[sid] for sid in b["shot_ids"] if sid in cam_by_shot]
        has_dynamic_cam = any(seg["move"] != "none" or seg["framing"] != "wide" for seg in group_segs)
        if has_dynamic_cam and group_segs:
            bot_png = bundle_dir / "01_background" / f"bottom_{mode}_1080x940.png"
            if not bot_png.exists():
                bot_png = bundle_dir / "01_background" / "bottom_notebook_1080x940.png"
            with Image.open(bot_png) as _bot_im:
                bot_rgb = _bot_im.convert("RGB")
                render_camera_bg_mov(top_bg, bot_rgb, group_segs, bundle_dir / mov_rel, pad_frames=2)
            b["camera_baked"] = True
        else:
            # Render +2 padding frames so Resolve never hits a 1-frame short read at clip boundaries
            make_exact_mov(bg_png, bundle_dir / mov_rel, b["duration_frames"] + 2)
            b["camera_baked"] = False
        b["resolve_file"] = mov_rel

    # Audio output
    voice_full = np.concatenate(voice_chunks)
    total_samples = len(voice_full)
    write_wav_s16(bundle_dir / "05_audio" / "voice_track.wav", sr_out, voice_full)

    bgm_src = PUBLIC_DIR / (m.get("bgm") or "assets/bgm/comedy_loop.wav")
    if bgm_src.exists():
        bsr, bdata = read_wav_f32(bgm_src)
        bdata = resample_linear(bdata, bsr, sr_out)
        bgm_full = np.tile(bdata, int(math.ceil(total_samples / max(1, len(bdata)))))[:total_samples].copy()
        gain = np.full(total_samples, 0.38, dtype=np.float32)
        for s0, s1 in speaking_spans:
            gain[max(0, int(s0 * sr_out)) : min(total_samples, int(s1 * sr_out))] = 0.14
        write_wav_s16(bundle_dir / "05_audio" / "bgm_track.wav", sr_out, bgm_full * gain)

    sfx_full = np.zeros(total_samples, dtype=np.float32)
    for cue in sfx_cues:
        sp = PUBLIC_DIR / "assets" / "sfx" / f"{cue['name']}.wav"
        if not sp.exists():
            continue
        ssr, sdata = read_wav_f32(sp)
        sdata = resample_linear(sdata, ssr, sr_out) * cue["volume"]
        i0 = max(0, int(cue["at_sec"] * sr_out))
        i1 = min(total_samples, i0 + len(sdata))
        if i1 > i0:
            sfx_full[i0:i1] += sdata[: i1 - i0]
    write_wav_s16(bundle_dir / "05_audio" / "sfx_track.wav", sr_out, sfx_full)

    srt_p = bundle_dir / "04_subtitles" / f"{m['project_id']}.srt"
    srt_p.write_text("\n".join(srt_lines), encoding="utf-8")

    spec = {
        "project_id": m["project_id"],
        "title": m["title"],
        "resolution": [W, H],
        "fps": FPS,
        "total_frames": total_frames,
        "total_duration_sec": round(total_sec, 4),
        "split_y": SPLIT_Y,
        "camera_segments": camera_segments,
        "tracks": {
            "background": merged_bg_items,
            "shots": shot_timings,
            "left_character_alpha": "02_characters_30fps_alpha/left_character_30fps_alpha.mov",
            "right_character_alpha": "02_characters_30fps_alpha/right_character_30fps_alpha.mov",
            "character_layout": {
                "src_w": 720,
                "src_h": 1008,
                "left": {
                    "target_w": 720.0,
                    "target_h": 1008.0,
                    "center_x": 284.4,
                    "center_y": 544.0,
                    "crop_bottom_px": 68.0,
                },
                "right": {
                    "target_w": 720.0,
                    "target_h": 1008.0,
                    "center_x": 792.0,
                    "center_y": 544.0,
                    "crop_bottom_px": 68.0,
                },
            },
            "props": prop_tracks,
            "subtitles_srt": f"04_subtitles/{m['project_id']}.srt",
            "audio": {
                "voice": "05_audio/voice_track.wav",
                "bgm_ducked": "05_audio/bgm_track.wav",
                "sfx": "05_audio/sfx_track.wav",
            },
        },
        "sfx_cues": sfx_cues,
    }
    (bundle_dir / "timeline_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EXPORTED V2.6 edit_bundle -> {bundle_dir}")
    print(f"  total_frames={total_frames} ({total_sec:.3f}s) | props={len(prop_tracks)} unique entries | sfx={len(sfx_cues)} | srt={srt_idx-1}")


if __name__ == "__main__":
    main()
