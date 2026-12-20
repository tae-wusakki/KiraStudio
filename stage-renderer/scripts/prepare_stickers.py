"""Auto-preprocess private stickers with rembg isnet-anime (dual-track: cutout vs rounded card).

Pipeline: <sticker_library>/raw/ -> <sticker_library>/ready/
- Crops bottom ~8% hardcoded subtitle bar on 16:9 anime screenshots (h >= 720 and w/h >= 1.5).
- Dual-track routing:
  1. Multi-person / scene / end-card gag frames (filename keyword match OR anomalous cutout ratio)
     -> clean subtitle-cropped rounded comic sticker card + 9px white border.
  2. Single-character reaction cutouts -> rembg isnet-anime transparent cutout + despeckle +
     tight crop + 9px white border.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Optional: set U2NET_HOME env var to customize rembg model cache location

import numpy as np
import rembg
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, label

LIB_ROOT = Path(os.environ.get("KIRA_STICKER_DIR", "assets/stickers"))
RAW_DIR = LIB_ROOT / "raw"
READY_DIR = LIB_ROOT / "ready"
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

CARD_KEYWORDS = (
    "_trio_",
    "_duo_",
    "_quad_",
    "_group_",
    "_all_",
    "_split_",
    "elevator_puzzle",
    "end_card",
    "flying_jeep",
)


def add_white_border_edt(img: Image.Image, border_px: int = 9) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    mask = arr[:, :, 3] > 20
    if not mask.any():
        return rgba
    dist = distance_transform_edt(~mask)
    ba = np.clip((border_px + 0.6 - dist) / 1.2, 0.0, 1.0)
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 0))
    white.putalpha(Image.fromarray((ba * 255.0).astype(np.uint8), mode="L"))
    return Image.alpha_composite(white, rgba)


def crop_subtitle_bar(img: Image.Image, ratio: float = 0.08) -> Image.Image:
    w, h = img.size
    if h >= 720 and (w / max(1, h)) >= 1.5:
        keep_h = int(round(h * (1.0 - ratio)))
        return img.crop((0, 0, w, keep_h))
    return img


def make_rounded_card(rgb_img: Image.Image, max_side: int = 560, pad: int = 22, border_px: int = 9) -> Image.Image:
    w, h = rgb_img.size
    sc = min((max_side - 2 * pad) / max(1, w), (max_side - 2 * pad) / max(1, h))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    resized = rgb_img.convert("RGBA").resize((nw, nh), Image.Resampling.LANCZOS)

    radius = max(16, int(min(nw, nh) * 0.065))
    mask = Image.new("L", (nw, nh), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([0, 0, nw - 1, nh - 1], radius=radius, fill=255)
    resized.putalpha(mask)

    canvas = Image.new("RGBA", (nw + 2 * pad, nh + 2 * pad), (0, 0, 0, 0))
    canvas.paste(resized, (pad, pad), resized)
    return add_white_border_edt(canvas, border_px=border_px)


def despeckle_alpha(arr: np.ndarray, min_frac: float = 0.008) -> np.ndarray:
    fg = arr[:, :, 3] >= 24
    if not fg.any():
        return arr
    lbl, n = label(fg)
    if n <= 1:
        return arr
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    total = int(fg.sum())
    keep = np.where(counts >= max(120, int(total * min_frac)))[0]
    if len(keep) == 0:
        keep = np.array([int(np.argmax(counts))])
    keep_mask = np.isin(lbl, keep)
    out = arr.copy()
    out[~keep_mask, 3] = 0
    out[out[:, :, 3] < 20, 3] = 0
    return out


def finalize_cutout(arr: np.ndarray, max_side: int = 560, pad: int = 22, border_px: int = 9) -> Image.Image:
    rgba = Image.fromarray(arr, mode="RGBA")
    bbox = rgba.getbbox()
    if bbox:
        rgba = rgba.crop(bbox)
    w, h = rgba.size
    sc = min((max_side - 2 * pad) / max(1, w), (max_side - 2 * pad) / max(1, h))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    resized = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (nw + 2 * pad, nh + 2 * pad), (0, 0, 0, 0))
    canvas.paste(resized, (pad, pad), resized)
    return add_white_border_edt(canvas, border_px=border_px)


def ensure_readme() -> None:
    readme = LIB_ROOT / "README.txt"
    readme.write_text(
        "KiraStudio — 私有贴纸库（最高优先级查找源）\n"
        "========================================================\n\n"
        "目录结构：\n"
        "- raw\\   ：把随手截图/下载的元祖番剧颜艺图、梗图原图丢这里\n"
        "- ready\\ ：运行 prepare_private_stickers.py（isnet-anime 双轨）输出到这里\n\n"
        "双轨规则：\n"
        "1. 16:9 番剧截图自动裁除底部 8% 硬字幕区；\n"
        "2. 单人颜艺走 isnet-anime 透明抠图 + 9px 纯白描边；\n"
        "3. 多人/分镜/场景梗图（关键词命中或前景占比异常自动回退）走圆角漫画贴纸卡 + 9px 纯白描边。\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch process private stickers via rembg isnet-anime.")
    parser.add_argument("--force", action="store_true", help="Reprocess all files even if ready/ exists.")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N files (0 = all).")
    parser.add_argument("--only", type=str, default="", help="Comma-separated filename substrings to process.")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    READY_DIR.mkdir(parents=True, exist_ok=True)
    ensure_readme()

    only_subs = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else []
    files = [
        p for p in sorted(RAW_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        and (not only_subs or any(sub in p.name for sub in only_subs))
    ]
    if args.limit > 0:
        files = files[: args.limit]

    t0 = time.time()
    sess = rembg.new_session("isnet-anime")
    providers = sess.inner_session.get_providers()
    print(f"[private-sticker] isnet-anime ready in {time.time()-t0:.2f}s | providers={providers} | candidates={len(files)}", flush=True)

    counts = {"cutout": 0, "card_keyword": 0, "card_fallback": 0, "skipped": 0}
    t1 = time.time()
    for i, p in enumerate(files, 1):
        out_p = READY_DIR / f"{p.stem}.png"
        if not args.force and out_p.exists() and out_p.stat().st_mtime >= p.stat().st_mtime:
            counts["skipped"] += 1
            continue

        with Image.open(p) as im:
            cropped = crop_subtitle_bar(im.convert("RGB"), ratio=0.08)

        lower_name = p.name.lower()
        if any(kw in lower_name for kw in CARD_KEYWORDS):
            final = make_rounded_card(cropped)
            mode = "card_keyword"
        else:
            cut_rgba = rembg.remove(cropped, session=sess)
            cut_arr = np.asarray(cut_rgba).copy()
            fg_ratio = float((cut_arr[:, :, 3] >= 24).mean())
            if fg_ratio < 0.06 or fg_ratio > 0.88:
                final = make_rounded_card(cropped)
                mode = "card_fallback"
            else:
                clean_arr = despeckle_alpha(cut_arr)
                final = finalize_cutout(clean_arr)
                mode = "cutout"

        final.save(out_p, format="PNG")
        counts[mode] += 1
        if i <= 6 or i % 25 == 0 or i == len(files):
            print(f"[private-sticker] ({i}/{len(files)}) [{mode:13s}] {p.name} -> {final.size}", flush=True)

    elapsed = time.time() - t1
    print(
        f"[private-sticker] DONE in {elapsed:.1f}s | cutout={counts['cutout']} "
        f"card_keyword={counts['card_keyword']} card_fallback={counts['card_fallback']} "
        f"skipped={counts['skipped']} | total_out={len(list(READY_DIR.glob('*.png')))}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
