"""Verify raw baked Live2D PNGs and add a smooth 9px white sticker outline."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

RAW_ROOT = Path(os.environ.get("KIRA_RAW_SPRITES_DIR", "output/raw_sprites"))
REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE2D_ROOT = Path(os.environ.get("KIRA_LIVE2D_DIR", "assets/live2d"))
SPRITES_ROOT = REPO_ROOT / "stage-renderer" / "public" / "assets" / "sprites"

BORDER_PX = 9


def add_white_sticker_border(img: Image.Image, border_px: int = BORDER_PX) -> tuple[Image.Image, dict]:
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    opaque_ratio = float(np.mean(alpha > 16))
    ys, xs = np.where(alpha > 16)
    if len(xs) == 0:
        raise ValueError("Rendered sprite is completely transparent")

    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    # Smooth circular dilation via Euclidean distance on alpha mask:
    # Build kernel mask with radius = border_px, pad alpha, apply MaxFilter or morphological max
    # Using scipy-free exact radial offset union on numpy for crisp, smooth anti-aliased sticker edge.
    h, w = alpha.shape
    a_float = alpha.astype(np.float32) / 255.0
    dilated = a_float.copy()
    r = border_px
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            dist = (dx * dx + dy * dy) ** 0.5
            if dist > r + 0.5:
                continue
            weight = 1.0 if dist <= r - 0.5 else max(0.0, (r + 0.5) - dist)
            if weight <= 0.0:
                continue
            src_y0 = max(0, -dy)
            src_y1 = min(h, h - dy)
            src_x0 = max(0, -dx)
            src_x1 = min(w, w - dx)
            dst_y0 = max(0, dy)
            dst_y1 = min(h, h + dy)
            dst_x0 = max(0, dx)
            dst_x1 = min(w, w + dx)
            shifted = a_float[src_y0:src_y1, src_x0:src_x1] * weight
            np.maximum(dilated[dst_y0:dst_y1, dst_x0:dst_x1], shifted, out=dilated[dst_y0:dst_y1, dst_x0:dst_x1])

    # Slight 0.6px blur on dilated outline alpha for extra smooth edges, then composite original over white border
    border_alpha = Image.fromarray(np.clip(dilated * 255.0, 0, 255).astype(np.uint8), mode="L")
    border_alpha = border_alpha.filter(ImageFilter.GaussianBlur(radius=0.6))

    white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 0))
    white_bg.putalpha(border_alpha)

    out = Image.alpha_composite(white_bg, rgba)
    return out, {"opaque_ratio": round(opaque_ratio, 4), "bbox": bbox}


def main() -> int:
    raw_summary_path = RAW_ROOT / "bake_raw_summary.json"
    if not raw_summary_path.exists():
        print(f"Missing {raw_summary_path}", file=sys.stderr)
        return 1
    raw_summary = json.loads(raw_summary_path.read_text(encoding="utf-8"))

    SPRITES_ROOT.mkdir(parents=True, exist_ok=True)
    for char_key, info in raw_summary.items():
        if info.get("status") != "ok":
            print(f"[border] skip {char_key}: {info.get('status')}")
            continue
        raw_dir = RAW_ROOT / char_key
        out_dir = SPRITES_ROOT / char_key
        out_dir.mkdir(parents=True, exist_ok=True)

        source_info_path = LIVE2D_ROOT / char_key / "source_info.json"
        source_info = json.loads(source_info_path.read_text(encoding="utf-8")) if source_info_path.exists() else {}

        stats = {}
        png_files = sorted(raw_dir.glob("*.png"))
        for p in png_files:
            with Image.open(p) as im:
                bordered, st = add_white_sticker_border(im, BORDER_PX)
                if st["opaque_ratio"] < 0.05:
                    raise RuntimeError(f"{char_key}/{p.name} opaque_ratio too low: {st['opaque_ratio']}")
                bordered.save(out_dir / p.name, format="PNG")
                stats[p.name] = st

        meta = {
            "character": char_key,
            "costume_key": source_info.get("costume_key"),
            "source_status": source_info.get("status"),
            "expressions_map": info.get("expressions_map"),
            "mouth_levels": {"closed": 0.0, "mid": 0.45, "open": 0.95},
            "canvas_size": [768, 1024],
            "white_border_px": BORDER_PX,
            "file_count": len(png_files),
            "sample_bbox": stats.get("neutral_closed.png"),
            "baked_at": datetime.now(timezone.utc).isoformat(),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[border] {char_key}: {len(png_files)} sprites -> {out_dir} (opaque={meta['sample_bbox']['opaque_ratio']})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
