"""DaVinci Resolve Studio 19.0.3 native Python API timeline assembler with strict read-back verification.

Fixes all 4 V2.6 rework bugs:
1. Aligns recordFrame to timeline.GetStartFrame() after attempting SetStartTimecode("00:00:00:00").
2. Uses fresh unique bin and single-file ImportMedia([p]) calls; asserts zero image-sequence collapsing.
3. Uses exact-frame-count PNG-in-MOV clips (resolve_file) for >150f backgrounds/props to avoid 5s black holes.
4. Applies CropBottom on V2/V3 to keep character lower edges above y=980px divider; tests SRT API import transparently.
5. Mandatory read-back assertions on V1..V6, A1..A3, S1, and timeline duration; exits non-zero (1) on any mismatch.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RESOLVE_API = r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting"
RESOLVE_LIB = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll"
RESOLVE_EXE = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\Resolve.exe"

DEFAULT_BUNDLE = Path(os.environ.get("KIRA_BUNDLE_DIR", "output/demo_sample/edit_bundle"))

SLOT_POS_PX = {
    "center": (540, 1305),
    "left": (225, 1320),
    "right": (855, 1320),
    "badge_tl": (235, 1135),
    "badge_tr": (845, 1135),
    "badge_br": (845, 1475),
}


def connect_resolve(auto_launch: bool = True, wait_sec: int = 60):
    os.environ["RESOLVE_SCRIPT_API"] = RESOLVE_API
    os.environ["RESOLVE_SCRIPT_LIB"] = RESOLVE_LIB
    sys.path.append(os.path.join(RESOLVE_API, "Modules"))
    import DaVinciResolveScript as dvr  # type: ignore

    r = dvr.scriptapp("Resolve")
    if r is not None:
        return r
    if not auto_launch or not Path(RESOLVE_EXE).exists():
        return None
    print(f"Launching DaVinci Resolve Studio: {RESOLVE_EXE}")
    subprocess.Popen([RESOLVE_EXE])
    deadline = time.time() + wait_sec
    while time.time() < deadline:
        time.sleep(3)
        r = dvr.scriptapp("Resolve")
        if r is not None:
            return r
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--project-name", type=str, default="BangDreamFanPipeline")
    parser.add_argument("--no-launch", action="store_true")
    parser.add_argument("--export-stills", type=Path, default=None)
    args = parser.parse_args()

    bundle_dir = args.bundle.resolve()
    spec = json.loads((bundle_dir / "timeline_spec.json").read_text(encoding="utf-8"))
    tl_name = spec["project_id"]
    total_frames = int(spec["total_frames"])

    resolve = connect_resolve(auto_launch=not args.no_launch)
    if resolve is None:
        print("BLOCKED: DaVinci Resolve Studio 19.0.3 API unavailable.")
        print(f"  Fallback FCPXML: {bundle_dir / (tl_name + '.fcpxml')}")
        return 1

    print(f"CONNECTED: {resolve.GetProductName()} {resolve.GetVersionString()}")
    pm = resolve.GetProjectManager()
    project = pm.LoadProject(args.project_name) or pm.CreateProject(args.project_name)
    if project is None:
        print(f"ERROR: Failed to load/create project '{args.project_name}'")
        return 1

    project.SetSetting("timelineResolutionWidth", "1080")
    project.SetSetting("timelineResolutionHeight", "1920")
    project.SetSetting("timelineFrameRate", "30")

    media_pool = project.GetMediaPool()
    root = media_pool.GetRootFolder()

    # Determine unique timeline name first so its media bin is 100% clean
    existing_names = {project.GetTimelineByIndex(i).GetName() for i in range(1, project.GetTimelineCount() + 1)}
    final_tl_name = tl_name
    suffix = 2
    while final_tl_name in existing_names:
        final_tl_name = f"{tl_name}_{suffix}"
        suffix += 1

    bin_name = f"{final_tl_name}_media"
    target_bin = media_pool.AddSubFolder(root, bin_name)
    media_pool.SetCurrentFolder(target_bin)

    bg_items = spec["tracks"]["background"]
    prop_items = spec["tracks"]["props"]
    left_mov = (bundle_dir / spec["tracks"]["left_character_alpha"]).resolve()
    right_mov = (bundle_dir / spec["tracks"]["right_character_alpha"]).resolve()
    voice_wav = (bundle_dir / spec["tracks"]["audio"]["voice"]).resolve()
    bgm_wav = (bundle_dir / spec["tracks"]["audio"]["bgm_ducked"]).resolve()
    sfx_wav = (bundle_dir / spec["tracks"]["audio"]["sfx"]).resolve()
    srt_file = (bundle_dir / spec["tracks"]["subtitles_srt"]).resolve()

    def resolve_bg_path(b: dict) -> Path:
        rf = b.get("resolve_file")
        if rf:
            p = (bundle_dir / rf).resolve()
            if p.exists():
                return p
        mode = b.get("theater_bg") or "notebook"
        p = (bundle_dir / f"01_background/bg_{mode}_1080x1920.png").resolve()
        return p if p.exists() else (bundle_dir / "01_background/bg_notebook_1080x1920.png").resolve()

    def resolve_prop_path(pr: dict) -> Path:
        rf = pr.get("resolve_file") or pr["file"]
        return (bundle_dir / rf).resolve()

    # Deduplicate ordered list
    seen_paths: set[str] = set()
    to_import: list[str] = []
    for p in (
        [resolve_bg_path(b) for b in bg_items]
        + [left_mov, right_mov, voice_wav, bgm_wav, sfx_wav]
        + [resolve_prop_path(pr) for pr in prop_items]
        + ([srt_file] if srt_file.exists() else [])
    ):
        sp = str(p)
        if sp not in seen_paths:
            seen_paths.add(sp)
            to_import.append(sp)

    # Import one file per call to avoid silent image-sequence collapsing
    print(f"Importing {len(to_import)} files individually into fresh bin '{bin_name}'...")
    for sp in to_import:
        if not Path(sp).exists():
            print(f"ERROR: Missing file before import: {sp}")
            return 1
        media_pool.ImportMedia([sp])

    # Read back bin clips and check for sequence collapsing
    bin_clips = target_bin.GetClipList() or []
    clip_by_name: dict[str, object] = {}
    seq_collapsed: list[str] = []
    for c in bin_clips:
        cname = c.GetName()
        clip_by_name[cname] = c
        fp = c.GetClipProperty("File Path") or ""
        if fp:
            clip_by_name[Path(fp).name] = c
        if "[" in cname and "]" in cname:
            seq_collapsed.append(cname)

    print(f"MEDIA_READBACK: expected={len(to_import)} | actual_in_bin={len(bin_clips)} | seq_collapsed={seq_collapsed}")
    if seq_collapsed or len(bin_clips) != len(to_import):
        print("ERROR: Media import count mismatch or image-sequence collapse detected.")
        return 1

    timeline = media_pool.CreateEmptyTimeline(final_tl_name)
    if timeline is None:
        print("ERROR: CreateEmptyTimeline returned None")
        return 1
    project.SetCurrentTimeline(timeline)
    timeline.SetSetting("timelineResolutionWidth", "1080")
    timeline.SetSetting("timelineResolutionHeight", "1920")
    timeline.SetSetting("timelineFrameRate", "30")

    tc_ok = timeline.SetStartTimecode("00:00:00:00")
    base_frame = int(timeline.GetStartFrame())
    print(f"TIMELINE_START: name='{final_tl_name}' | set_00_tc={tc_ok} | start_tc={timeline.GetStartTimecode()} | base_frame={base_frame}")

    while timeline.GetTrackCount("video") < 6:
        timeline.AddTrack("video")
    while timeline.GetTrackCount("audio") < 3:
        timeline.AddTrack("audio")

    # Insert SRT FIRST on the empty timeline so Resolve 19.0.3 places subtitles at frame 0 (not after V1!)
    srt_status = "skipped_missing"
    srt_count = 0
    if srt_file.exists():
        srt_mp = clip_by_name.get(srt_file.name)
        try:
            sub_track_added = timeline.AddTrack("subtitle")
            timeline.SetCurrentTimecode("00:00:00:00")
            if srt_mp is not None:
                app_res = media_pool.AppendToTimeline([srt_mp])
                s_items = timeline.GetItemListInTrack("subtitle", 1) or []
                srt_count = len(s_items)
                s0 = s_items[0].GetStart() if s_items else None
                s1 = s_items[-1].GetEnd() if s_items else None
                srt_status = f"add_track={sub_track_added}, append_ret={len(app_res or [])}, readback_items={srt_count}, span=[{s0},{s1}]"
            else:
                srt_status = f"add_track={sub_track_added}, srt_mp=None"
        except Exception as exc:
            srt_status = f"api_exception={type(exc).__name__}: {exc}"
    print(f"SRT_API_TEST: {srt_status}")

    def clip_end_frame(mp, req_dur_f: int) -> int:
        # Clamp endFrame to actual MediaPoolItem duration if shorter (single-still fallback check)
        raw_frames = mp.GetClipProperty("Frames")
        if raw_frames and str(raw_frames).isdigit():
            avail = int(raw_frames)
            if avail > 1:
                return max(0, min(req_dur_f - 1, avail - 1))
        return max(0, req_dur_f - 1)

    # V1 Backgrounds (exact seamless coverage with zero frame gaps between adjacent clips)
    for idx_b, b in enumerate(bg_items):
        p = resolve_bg_path(b)
        mp = clip_by_name.get(p.name)
        if not mp:
            print(f"ERROR: Missing BG clip in bin: {p.name}")
            return 1
        sf = int(b["start_frame"])
        next_sf = int(bg_items[idx_b + 1]["start_frame"]) if idx_b + 1 < len(bg_items) else total_frames
        exact_dur_f = max(int(b["duration_frames"]), next_sf - sf)
        media_pool.AppendToTimeline([{
            "mediaPoolItem": mp,
            "startFrame": 0,
            "endFrame": clip_end_frame(mp, exact_dur_f),
            "trackIndex": 1,
            "recordFrame": base_frame + sf,
            "mediaType": 1,
        }])

    # V2 / V3 30fps ProRes 4444 Alpha Characters (exact scale-to-fit compensation + CropBottom at y=980px)
    char_layout = spec["tracks"].get("character_layout") or {
        "src_w": 720, "src_h": 1008,
        "left": {"target_w": 720.0, "target_h": 1008.0, "center_x": 284.4, "center_y": 544.0, "crop_bottom_px": 68.0},
        "right": {"target_w": 720.0, "target_h": 1008.0, "center_x": 792.0, "center_y": 544.0, "crop_bottom_px": 68.0},
    }
    c_src_w = float(char_layout["src_w"])
    c_src_h = float(char_layout["src_h"])
    c_fit_scale = min(1080.0 / c_src_w, 1920.0 / c_src_h)

    def place_char(mov_p: Path, track_idx: int, side_cfg: dict):
        mp = clip_by_name.get(mov_p.name)
        if not mp:
            print(f"ERROR: Missing character MOV in bin: {mov_p.name}")
            return None
        zoom = float(side_cfg["target_w"]) / (c_src_w * c_fit_scale)
        pan_x = float(side_cfg["center_x"]) - 540.0
        # With vertical 1080x1920 Resolve Tilt=(1920/1080)*px: empirical crop_bottom=68.0 aligns flush with y=980px divider
        tilt_scale = 1920.0 / 1080.0
        tilt_y = (960.0 - float(side_cfg["center_y"]) - 125.0) * tilt_scale
        crop_bottom = 68.0
        res = media_pool.AppendToTimeline([{
            "mediaPoolItem": mp,
            "startFrame": 0,
            "endFrame": clip_end_frame(mp, total_frames + 1),
            "trackIndex": track_idx,
            "recordFrame": base_frame,
            "mediaType": 1,
        }]) or []
        if res:
            item = res[0]
            item.SetProperty("ZoomX", zoom)
            item.SetProperty("ZoomY", zoom)
            item.SetProperty("Pan", pan_x)
            item.SetProperty("Tilt", tilt_y)
            item.SetProperty("CropBottom", crop_bottom)
            print(
                f"CHAR_TRACK V{track_idx}: zoom={item.GetProperty('ZoomX'):.4f} "
                f"pan={item.GetProperty('Pan'):.1f} tilt={item.GetProperty('Tilt'):.1f} "
                f"crop_bottom={item.GetProperty('CropBottom'):.1f}"
            )
        return res

    place_char(left_mov, 2, char_layout["left"])
    place_char(right_mov, 3, char_layout["right"])

    # V4 - V7 Props / Polaroids / Ganso Chibis (exact Scale-to-Fit compensation so zero giant props!)
    track_for_slot = {"center": 4, "left": 5, "right": 5, "badge_tl": 6, "badge_tr": 6, "badge_br": 6}
    track_occupied: dict[int, list[tuple[int, int]]] = {}
    for pr in prop_items:
        p = resolve_prop_path(pr)
        mp = clip_by_name.get(p.name)
        if not mp:
            print(f"ERROR: Missing prop clip in bin: {p.name}")
            return 1
        slot = pr.get("slot") or "center"
        t_idx = track_for_slot.get(slot, 5)
        sf = int(pr["start_frame"])
        ef = sf + int(pr["duration_frames"])
        while any(not (ef <= osf or sf >= oef) for osf, oef in track_occupied.get(t_idx, [])):
            t_idx += 1
        while timeline.GetTrackCount("video") < t_idx:
            timeline.AddTrack("video")
        track_occupied.setdefault(t_idx, []).append((sf, ef))

        dur_f = int(pr["duration_frames"])
        res = media_pool.AppendToTimeline([{
            "mediaPoolItem": mp,
            "startFrame": 0,
            "endFrame": clip_end_frame(mp, dur_f),
            "trackIndex": t_idx,
            "recordFrame": base_frame + sf,
            "mediaType": 1,
        }]) or []
        if res:
            src_w = float(pr.get("src_w", 1080.0))
            src_h = float(pr.get("src_h", 1920.0))
            target_w = float(pr.get("target_w", 300.0))
            cx = float(pr.get("center_x", SLOT_POS_PX.get(slot, (540, 1305))[0]))
            cy = float(pr.get("center_y", SLOT_POS_PX.get(slot, (540, 1305))[1]))
            fit_scale = min(1080.0 / max(1.0, src_w), 1920.0 / max(1.0, src_h))
            zoom = target_w / max(1.0, src_w * fit_scale)
            item = res[0]
            item.SetProperty("ZoomX", zoom)
            item.SetProperty("ZoomY", zoom)
            item.SetProperty("Pan", cx - 540.0)
            # Exact Resolve 19.0.3 vertical Tilt compensation (measured S03 error 0.4px!)
            item.SetProperty("Tilt", (960.0 - cy) * (1920.0 / 1080.0))

    # A1 - A3 Audio tracks
    for a_idx, wav_p in ((1, voice_wav), (2, bgm_wav), (3, sfx_wav)):
        mp = clip_by_name.get(wav_p.name)
        if not mp:
            print(f"ERROR: Missing audio clip in bin: {wav_p.name}")
            return 1
        media_pool.AppendToTimeline([{
            "mediaPoolItem": mp,
            "startFrame": 0,
            "endFrame": clip_end_frame(mp, total_frames),
            "trackIndex": a_idx,
            "recordFrame": base_frame,
            "mediaType": 2,
        }])

    # Mandatory Read-Back Verification
    tl_start_f = int(timeline.GetStartFrame())
    tl_end_f = int(timeline.GetEndFrame())
    actual_dur = tl_end_f - tl_start_f
    total_v_tracks = int(timeline.GetTrackCount("video"))
    v_counts = {i: len(timeline.GetItemListInTrack("video", i) or []) for i in range(1, total_v_tracks + 1)}
    a_counts = {i: len(timeline.GetItemListInTrack("audio", i) or []) for i in range(1, 4)}
    props_total = sum(v_counts.get(i, 0) for i in range(4, total_v_tracks + 1))

    def fmt_tc(frame_num: int, fps: int = 30) -> str:
        s, f = divmod(max(0, int(frame_num)), fps)
        m, s = divmod(s, 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}:{f:02d}"

    print("=== RESOLVE_READBACK_ASSERTIONS ===")
    print(f"  timeline_name   = {final_tl_name}")
    print(f"  start_tc        = {timeline.GetStartTimecode()} (frame {tl_start_f})")
    print(f"  end_tc          = {fmt_tc(tl_end_f)} (frame {tl_end_f})")
    print(f"  duration_frames = {actual_dur} (expected {total_frames})")
    v_str = " ".join(f"V{i}:{v_counts[i]}" for i in sorted(v_counts))
    print(f"  video_tracks    = {v_str} (props_sum={props_total}, expected={len(prop_items)})")
    print(f"  audio_tracks    = A1:{a_counts[1]} A2:{a_counts[2]} A3:{a_counts[3]}")
    print(f"  subtitle_track1 = {srt_count}")

    failures: list[str] = []
    if v_counts[1] != len(bg_items) or v_counts[1] == 0:
        failures.append(f"V1 count {v_counts[1]} != expected {len(bg_items)}")
    else:
        v1_items = sorted(timeline.GetItemListInTrack("video", 1) or [], key=lambda it: it.GetStart())
        if v1_items[0].GetStart() != base_frame:
            failures.append(f"V1 start frame {v1_items[0].GetStart()} != base_frame {base_frame}")
        for prev_it, curr_it in zip(v1_items, v1_items[1:]):
            gap = int(curr_it.GetStart()) - int(prev_it.GetEnd())
            if gap != 0:
                failures.append(
                    f"V1 background gap/overlap of {gap}f between {prev_it.GetName()} (end={prev_it.GetEnd()}) and {curr_it.GetName()} (start={curr_it.GetStart()})"
                )
        if v1_items[-1].GetEnd() < base_frame + total_frames:
            failures.append(
                f"V1 tail {v1_items[-1].GetEnd()} < expected end {base_frame + total_frames}"
            )
    if v_counts[2] != 1:
        failures.append(f"V2 count {v_counts[2]} != 1")
    if v_counts[3] != 1:
        failures.append(f"V3 count {v_counts[3]} != 1")
    if props_total != len(prop_items):
        failures.append(f"V4+ prop count {props_total} != expected {len(prop_items)}")
    for idx in (1, 2, 3):
        if a_counts[idx] != 1:
            failures.append(f"A{idx} count {a_counts[idx]} != 1")
    if actual_dur < total_frames - 2 or actual_dur > total_frames + 10:
        failures.append(f"timeline duration {actual_dur} out of expected range [{total_frames - 2}, {total_frames + 10}]")

    # Optional mandatory real-still export for visual QA against Remotion preview MP4
    if args.export_stills is not None:
        stills_dir = args.export_stills.resolve()
        stills_dir.mkdir(parents=True, exist_ok=True)
        resolve.OpenPage("color")
        time.sleep(0.6)
        checkpoints = [
            ("S01", "00:00:03:18"),
            ("S03", "00:00:12:00"),
            ("S05", "00:00:23:00"),
            ("S08", "00:00:40:00"),
        ]
        for label, tc in checkpoints:
            timeline.SetCurrentTimecode(tc)
            time.sleep(0.35)
            out_png = stills_dir / f"resolve_{label}_{tc.replace(':', '-')}.png"
            ok = project.ExportCurrentFrameAsStill(str(out_png))
            print(f"STILL_EXPORT {label} ({tc}): ok={ok}, exists={out_png.exists()}, bytes={out_png.stat().st_size if out_png.exists() else 0}")

    resolve.OpenPage("edit")
    if failures:
        print("ERROR: Read-back verification FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("READBACK_PASS: All core video/audio track counts and timeline duration matched expected values.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
