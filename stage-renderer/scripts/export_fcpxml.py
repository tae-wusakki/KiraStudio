"""Export valid FCPXML 1.9 timeline (1080x1920 @ 30fps) with full-span gap anchor for DaVinci Resolve Studio 19.0.3."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
import os
from pathlib import Path
from urllib.parse import quote
from xml.dom import minidom

FPS = 30
W, H = 1080, 1920

DEFAULT_MANIFEST = Path(os.environ.get("KIRA_MANIFEST_PATH", "output/demo_sample/manifest.json"))

SLOT_POS_PX = {
    "center": (540, 1305),
    "left": (225, 1320),
    "right": (855, 1320),
    "badge_tl": (235, 1135),
    "badge_tr": (845, 1135),
    "badge_br": (845, 1475),
}


def file_uri(p: Path) -> str:
    return "file:///" + quote(p.resolve().as_posix(), safe="/:")


def f_time(frames: int) -> str:
    return f"{max(0, int(frames)) * 100}/{FPS * 100}s"


def pos_to_fcpxml_xy(px: float, py: float) -> str:
    dx_pct = ((px - W / 2.0) / H) * 100.0
    dy_pct = ((H / 2.0 - py) / H) * 100.0
    return f"{dx_pct:.3f} {dy_pct:.3f}"


def build_fcpxml(manifest_path: Path, out_path: Path | None = None) -> Path:
    bundle_dir = manifest_path.parent / "edit_bundle"
    spec = json.loads((bundle_dir / "timeline_spec.json").read_text(encoding="utf-8"))
    project_id = spec["project_id"]
    total_frames = int(spec["total_frames"])

    fcpxml = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(fcpxml, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name="FFVideoFormat1080x1920p30",
        frameDuration="100/3000s",
        width=str(W),
        height=str(H),
    )

    asset_map: dict[str, str] = {}

    def reg_asset(rel_path: str, name: str, has_video: bool, has_audio: bool, dur_frames: int) -> str:
        if rel_path in asset_map:
            return asset_map[rel_path]
        aid = f"r{len(asset_map) + 2}"
        abs_p = (bundle_dir / rel_path).resolve()
        attrs = {
            "id": aid,
            "name": name,
            "start": "0s",
            "duration": f_time(dur_frames),
            "hasVideo": "1" if has_video else "0",
            "hasAudio": "1" if has_audio else "0",
        }
        if has_video:
            attrs["format"] = "r1"
        asset_el = ET.SubElement(resources, "asset", **attrs)
        ET.SubElement(asset_el, "media-rep", kind="original-media", src=file_uri(abs_p))
        asset_map[rel_path] = aid
        return aid

    bg_items = spec["tracks"]["background"]
    for b in bg_items:
        mode = b.get("theater_bg") or "notebook"
        rel = f"01_background/bg_{mode}_1080x1920.png"
        if not (bundle_dir / rel).exists():
            rel = "01_background/bg_notebook_1080x1920.png"
        reg_asset(rel, f"bg_{mode}", True, False, total_frames)

    left_aid = reg_asset(spec["tracks"]["left_character_alpha"], "left_character_30fps_alpha", True, False, total_frames)
    right_aid = reg_asset(spec["tracks"]["right_character_alpha"], "right_character_30fps_alpha", True, False, total_frames)
    voice_aid = reg_asset(spec["tracks"]["audio"]["voice"], "voice_track", False, True, total_frames)
    bgm_aid = reg_asset(spec["tracks"]["audio"]["bgm_ducked"], "bgm_track", False, True, total_frames)
    sfx_aid = reg_asset(spec["tracks"]["audio"]["sfx"], "sfx_track", False, True, total_frames)

    prop_tracks = spec["tracks"]["props"]
    for p in prop_tracks:
        reg_asset(p["file"], f"{p['shot_id']}_{p['id']}", True, False, total_frames)

    lib = ET.SubElement(fcpxml, "library")
    ev = ET.SubElement(lib, "event", name="BangDreamFanPipeline")
    proj = ET.SubElement(ev, "project", name=project_id)
    seq = ET.SubElement(proj, "sequence", format="r1", duration=f_time(total_frames), tcStart="0s", tcFormat="NDF")
    spine = ET.SubElement(seq, "spine")

    # Full-span <gap> anchor so NO connected clip overflows its parent span!
    anchor = ET.SubElement(spine, "gap", name="master_anchor", offset="0s", start="0s", duration=f_time(total_frames))

    # V1 (lane 1): backgrounds
    for b in bg_items:
        mode = b.get("theater_bg") or "notebook"
        rel = f"01_background/bg_{mode}_1080x1920.png"
        if not (bundle_dir / rel).exists():
            rel = "01_background/bg_notebook_1080x1920.png"
        ET.SubElement(
            anchor,
            "video",
            name=f"{b['shot_id']}_bg_{mode}",
            ref=asset_map[rel],
            lane="1",
            offset=f_time(b["start_frame"]),
            start="0s",
            duration=f_time(b["duration_frames"]),
        )

    # V2/V3: 30fps Alpha characters
    l_el = ET.SubElement(anchor, "asset-clip", name="V2_left_char", ref=left_aid, lane="2", offset="0s", start="0s", duration=f_time(total_frames))
    ET.SubElement(l_el, "adjust-transform", position=pos_to_fcpxml_xy(270, 504), scale="0.96 0.96")
    r_el = ET.SubElement(anchor, "asset-clip", name="V3_right_char", ref=right_aid, lane="3", offset="0s", start="0s", duration=f_time(total_frames))
    ET.SubElement(r_el, "adjust-transform", position=pos_to_fcpxml_xy(810, 504), scale="0.96 0.96")

    # V4-V6: props / polaroids / ganso chibis (exact exit/swap + 1.4s ephemeral TTL)
    lane_map = {"center": "4", "left": "5", "right": "5", "badge_tl": "6", "badge_tr": "6", "badge_br": "6"}
    for p in prop_tracks:
        slot = p.get("slot") or "center"
        px, py = SLOT_POS_PX.get(slot, (540, 1305))
        v_el = ET.SubElement(
            anchor,
            "video",
            name=f"{p['shot_id']}_{p['id']}",
            ref=asset_map[p["file"]],
            lane=lane_map.get(slot, "5"),
            offset=f_time(p["start_frame"]),
            start="0s",
            duration=f_time(p["duration_frames"]),
        )
        ET.SubElement(v_el, "adjust-transform", position=pos_to_fcpxml_xy(px, py), scale="1 1")

    # A1-A3: audio tracks
    ET.SubElement(anchor, "asset-clip", name="A1_voice", ref=voice_aid, lane="-1", offset="0s", start="0s", duration=f_time(total_frames), audioRole="dialogue")
    ET.SubElement(anchor, "asset-clip", name="A2_bgm", ref=bgm_aid, lane="-2", offset="0s", start="0s", duration=f_time(total_frames), audioRole="music")
    ET.SubElement(anchor, "asset-clip", name="A3_sfx", ref=sfx_aid, lane="-3", offset="0s", start="0s", duration=f_time(total_frames), audioRole="effects")

    xml_bytes = ET.tostring(fcpxml, encoding="utf-8")
    pretty = minidom.parseString(xml_bytes).toprettyxml(indent="  ", encoding="utf-8")
    pretty_text = pretty.decode("utf-8").replace(
        '<?xml version="1.0" encoding="utf-8"?>',
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>',
        1,
    )
    out_fp = out_path or (bundle_dir / f"{project_id}.fcpxml")
    out_fp.write_text(pretty_text, encoding="utf-8")
    ET.parse(out_fp)
    print(f"EXPORTED V2.6 FCPXML -> {out_fp} (total_frames={total_frames}, assets={len(asset_map)}, props={len(prop_tracks)})")
    return out_fp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    build_fcpxml(args.manifest.resolve(), args.out)


if __name__ == "__main__":
    main()
