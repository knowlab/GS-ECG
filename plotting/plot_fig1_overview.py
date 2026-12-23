#!/usr/bin/env python3
"""Regenerate Figure 1 (gs_ecg_overview.png) with Panel a-b label patches and Panel d.

Starts from ``originals/gs_ecg_overview.original.png`` (2200 x 2220 px, 300 DPI),
applies Panel a-b text updates (including ``G+S fusion (vs S×2, G×2)``), renders
Panel d (GS-ECG framework conceptual schematic) at 4x supersampling using the house
palette and typography of Panels a-c, and writes the stitched 2200 x 3015 px PNG.

Usage:
    python plot_fig1_overview.py [--out-dir <dir>] [--out <path>] [--preview-dir <dir>]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
ORIGINAL_PATH = SCRIPT_DIR / "originals" / "gs_ecg_overview.original.png"
OUT_PATH = PROJECT_ROOT / "results" / "figures_rendered" / "gs_ecg_overview.png"


def _resolve_font_paths() -> dict[str, str]:
    candidates = [
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf", "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf"),
        ("/usr/share/fonts/truetype/msttcorefonts/arial.ttf", "/usr/share/fonts/truetype/msttcorefonts/arialbd.ttf"),
        ("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for r_path, b_path in candidates:
        if Path(r_path).is_file() and Path(b_path).is_file():
            return {"r": r_path, "b": b_path}
    raise FileNotFoundError("No compatible sans-serif TrueType font (Arial / Liberation Sans / DejaVu Sans) found.")


FONTS = _resolve_font_paths()

# House palette sampled directly from gs_ecg_overview.original.png Panels a-c
COL_WHITE = (255, 255, 255, 255)
COL_INK = (26, 32, 44, 255)              # #1a202c
COL_ARROW = (78, 88, 104, 255)           # #4e5868
COL_NEUTRAL_FILL = (241, 244, 248, 255)  # #f1f4f8
COL_NEUTRAL_EDGE = (130, 142, 158, 255)  # #828e9e

# Column palettes harmonized with Panels a-c (Navy blue, Emerald green, Warm ochre)
COL_STYLES = [
    {  # Col 1: When (Navy / Fusion blue)
        "fill": (230, 240, 250, 255),      # #e6f0fa
        "edge": (28, 93, 153, 255),        # #1c5d99
        "title": (22, 74, 122, 255),       # #164a7a
        "sub": (28, 93, 153, 255),         # #1c5d99
        "q_title": "When",
        "q_sub": "Is a specialist needed?",
        "axis": "By label budget",
        "out_title": "Crossover zones",
        "out_sub": "G, fusion or S alone",
    },
    {  # Col 2: What (Emerald / Specialist green)
        "fill": (219, 241, 232, 255),      # #dbf1e8
        "edge": (45, 148, 112, 255),       # #2d9470
        "title": (19, 97, 70, 255),        # #136146
        "sub": (27, 120, 87, 255),         # #1b7857
        "q_title": "What",
        "q_sub": "What does each add?",
        "axis": "By clinical finding",
        "out_title": "Finding drivers",
        "out_sub": "Why each model helps",
    },
    {  # Col 3: Which (Warm amber / Fine-tune ochre)
        "fill": (250, 237, 220, 255),      # #faeddc
        "edge": (194, 125, 48, 255),       # #c27d30
        "title": (138, 75, 15, 255),       # #8a4b0f
        "sub": (163, 91, 21, 255),         # #a35b15
        "q_title": "Which",
        "q_sub": "Which model to deploy?",
        "axis": "By deployment setting",
        "out_title": "Lookup table",
        "out_sub": "Model per finding, budget",
    },
]

# Panel a-b text patches (always applied starting from the pristine original)
PANEL_ABC_PATCHES = [
    dict(
        tag="panel_a_backbone",
        region=(1150, 372, 1540, 422),
        old="from scratch, 0.73M",
        new="from scratch, 0.26M",
        style="r",
        align="center",
    ),
    dict(
        tag="panel_b_backbone",
        region=(450, 1305, 855, 1352),
        old="from scratch, 0.73M",
        new="from scratch, 0.26M",
        style="r",
        align="center",
    ),
    dict(
        tag="panel_a_combine_sub",
        region=(1650, 140, 2120, 180),
        old="GS-ECG (vs S\u00d72, G\u00d72)",
        new="G+S fusion (vs S\u00d72, G\u00d72)",
        style="r",
        align="center",
    ),
]


def load_font(style: str, size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONTS[style], size)


def font_for_cap_height(style: str, target_px: float, sample: str = "H") -> ImageFont.FreeTypeFont:
    """Return TrueType font whose rendered ``sample`` glyph height matches ``target_px``."""
    best = None
    lo = max(8.0, target_px * 0.8)
    hi = target_px * 2.0
    for s in np.arange(lo, hi, 0.25):
        f = load_font(style, float(s))
        _, t, _, b = f.getbbox(sample, anchor="ls")
        err = abs((b - t) - target_px)
        if best is None or err < best[0]:
            best = (err, float(s), f)
    assert best is not None
    return best[2]


def patch_text_line(img: Image.Image, spec: dict) -> None:
    """Replace a single line of text on a flat background using exact width-matched sans-serif."""
    arr = np.asarray(img.convert("RGB")).astype(int)
    x0, y0, x1, y1 = spec["region"]
    reg = arr[y0:y1, x0:x1]
    cols, counts = np.unique(reg.reshape(-1, 3), axis=0, return_counts=True)
    bg = cols[counts.argmax()]
    diff = np.abs(reg - bg).sum(axis=2)
    ys, xs = np.nonzero(diff > 60)
    assert len(xs) > 0, f"{spec['tag']}: no text pixels found in {spec['region']}"
    bx0, bx1 = int(xs.min() + x0), int(xs.max() + x0)
    by0, by1 = int(ys.min() + y0), int(ys.max() + y0)
    strong = reg[diff >= np.percentile(diff[diff > 60], 90)]
    ink = tuple(int(v) for v in np.median(strong, axis=0))

    width = bx1 - bx0 + 1
    best = None
    for s in np.arange(8.0, 90.0, 0.25):
        f = load_font(spec["style"], float(s))
        l, t, r, _ = f.getbbox(spec["old"], anchor="ls")
        err = abs((r - l) - width)
        if best is None or err < best[0]:
            best = (err, float(s), l, t, f)
    assert best is not None
    err, size, _, t, f = best
    assert err <= 4.0, f"{spec['tag']}: width mismatch {err:.1f}px"

    baseline = by0 - t
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        (bx0 - 3, by0 - 3, bx1 + 3, by1 + 3),
        fill=tuple(int(v) for v in bg) + (255,),
    )
    new_text = spec["new"]
    nl, _, nr, _ = f.getbbox(new_text, anchor="ls")
    new_w = nr - nl
    if spec["align"] == "left":
        start = bx0 - nl
    elif spec["align"] == "right":
        start = bx1 + 1 - nr
    else:
        start = (bx0 + bx1 + 1) / 2.0 - new_w / 2.0 - nl
    draw.text((start, baseline), new_text, font=f, fill=ink + (255,), anchor="ls")
    print(
        f"Patched {spec['tag']}: size={size:.2f}px (err={err:.1f}px), "
        f"bbox=({bx0},{by0},{bx1},{by1}), text='{new_text}'"
    )


def draw_dashed_rounded_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    radius: float,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int],
    width: float,
    dash_len: float,
    gap_len: float,
) -> None:
    """Draw a rounded rectangle with a seamless arc-length-parameterized dashed border."""
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=None)

    r = min(radius, (x1 - x0) / 2.0, (y1 - y0) / 2.0)
    w_flat = (x1 - x0) - 2.0 * r
    h_flat = (y1 - y0) - 2.0 * r
    arc_len = 0.5 * math.pi * r

    segments = [
        (w_flat, lambda t: (x0 + r + t * w_flat, y0)),
        (arc_len, lambda t: (x1 - r + r * math.cos(-0.5 * math.pi + t * 0.5 * math.pi),
                             y0 + r + r * math.sin(-0.5 * math.pi + t * 0.5 * math.pi))),
        (h_flat, lambda t: (x1, y0 + r + t * h_flat)),
        (arc_len, lambda t: (x1 - r + r * math.cos(t * 0.5 * math.pi),
                             y1 - r + r * math.sin(t * 0.5 * math.pi))),
        (w_flat, lambda t: (x1 - r - t * w_flat, y1)),
        (arc_len, lambda t: (x0 + r + r * math.cos(0.5 * math.pi + t * 0.5 * math.pi),
                             y1 - r + r * math.sin(0.5 * math.pi + t * 0.5 * math.pi))),
        (h_flat, lambda t: (x0, y1 - r - t * h_flat)),
        (arc_len, lambda t: (x0 + r + r * math.cos(math.pi + t * 0.5 * math.pi),
                             y0 + r + r * math.sin(math.pi + t * 0.5 * math.pi))),
    ]

    total_perim = sum(seg_l for seg_l, _ in segments)
    n_cycles = max(4, round(total_perim / (dash_len + gap_len)))
    cycle = total_perim / n_cycles
    actual_dash = cycle * (dash_len / (dash_len + gap_len))

    def point_at(s: float) -> tuple[float, float]:
        s = s % total_perim
        acc = 0.0
        for seg_l, fn in segments:
            if s <= acc + seg_l or seg_l <= 0:
                t = 0.0 if seg_l <= 0 else (s - acc) / seg_l
                return fn(min(1.0, max(0.0, t)))
            acc += seg_l
        return segments[0][1](0.0)

    stroke_w = max(1, int(round(width)))
    step = max(2.0, width * 0.5)
    for k in range(n_cycles):
        s0 = k * cycle
        s1 = s0 + actual_dash
        n_pts = max(3, int(math.ceil((s1 - s0) / step)) + 1)
        pts = [point_at(s0 + (s1 - s0) * i / (n_pts - 1)) for i in range(n_pts)]
        draw.line(pts, fill=outline, width=stroke_w, joint="curve")


def draw_down_arrow(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y_start: float,
    y_tip: float,
    shaft_w: float,
    head_w: float,
    head_h: float,
    color: tuple[int, int, int, int],
) -> None:
    """Draw a crisp vertical downward arrow matching Panel a-b geometry."""
    y_head_base = y_tip - head_h
    half_sw = shaft_w / 2.0
    draw.rectangle(
        (cx - half_sw, y_start, cx + half_sw, y_head_base + 2.0),
        fill=color,
    )
    draw.polygon(
        [
            (cx - head_w / 2.0, y_head_base),
            (cx + head_w / 2.0, y_head_base),
            (cx, y_tip),
        ],
        fill=color,
    )


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y_cap_center: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    color: tuple[int, int, int, int],
) -> None:
    """Horizontally center ``text`` at ``cx`` and optically center its cap height at ``y_cap_center``."""
    _, cap_top, _, _ = font.getbbox("H", anchor="ms")
    cap_h = -cap_top
    baseline = y_cap_center + cap_h / 2.0
    draw.text((cx, baseline), text, font=font, fill=color, anchor="ms")


def render_panel_d(canvas_w: int = 2200, y_origin_global: int = 2173) -> Image.Image:
    """Render Panel d at 4x supersampling and downsample with LANCZOS."""
    scale = 4
    total_h_global = 3015
    panel_h = total_h_global - y_origin_global  # 842 px

    hi = Image.new("RGBA", (canvas_w * scale, panel_h * scale), COL_WHITE)
    draw = ImageDraw.Draw(hi)

    def sy(y_global: float) -> float:
        return (y_global - y_origin_global) * scale

    def sx(x_global: float) -> float:
        return x_global * scale

    f_letter = font_for_cap_height("b", 35.0 * scale, sample="d")
    f_header = font_for_cap_height("b", 30.0 * scale, sample="H")
    f_top_bar = font_for_cap_height("b", 25.0 * scale, sample="H")
    f_box_title = font_for_cap_height("b", 25.0 * scale, sample="H")
    f_box_sub = font_for_cap_height("r", 22.0 * scale, sample="H")
    f_neutral = font_for_cap_height("r", 22.5 * scale, sample="H")

    header_baseline = sy(2269)
    draw.text((sx(46), header_baseline), "d", font=f_letter, fill=COL_INK, anchor="ls")
    draw.text(
        (sx(107), header_baseline),
        "GS-ECG framework: when, what and which",
        font=f_header,
        fill=COL_INK,
        anchor="ls",
    )

    top_y0, top_y1 = 2298, 2378
    draw.rounded_rectangle(
        (sx(48), sy(top_y0), sx(2152), sy(top_y1)),
        radius=16 * scale,
        fill=COL_NEUTRAL_FILL,
        outline=COL_NEUTRAL_EDGE,
        width=int(round(3.5 * scale)),
    )
    draw_centered_text(
        draw,
        cx=sx(1100),
        y_cap_center=sy(0.5 * (top_y0 + top_y1)),
        text="Given an ECG foundation model (G), how best to use it?",
        font=f_top_bar,
        color=COL_INK,
    )

    col_bounds = [
        (48, 712, 380),
        (768, 1432, 1100),
        (1488, 2152, 1820),
    ]
    r1_y0, r1_y1 = 2418, 2554
    r2_y0, r2_y1 = 2594, 2674
    r3_y0, r3_y1 = 2714, 2850

    for (x0, x1, cx), st in zip(col_bounds, COL_STYLES):
        draw_down_arrow(
            draw,
            cx=sx(cx),
            y_start=sy(top_y1 + 1),
            y_tip=sy(r1_y0 - 1),
            shaft_w=4.5 * scale,
            head_w=20.0 * scale,
            head_h=15.0 * scale,
            color=COL_ARROW,
        )

        draw.rounded_rectangle(
            (sx(x0), sy(r1_y0), sx(x1), sy(r1_y1)),
            radius=18 * scale,
            fill=st["fill"],
            outline=st["edge"],
            width=int(round(4.0 * scale)),
        )
        draw_centered_text(draw, sx(cx), sy(r1_y0 + 44), st["q_title"], f_box_title, st["title"])
        draw_centered_text(draw, sx(cx), sy(r1_y0 + 93), st["q_sub"], f_box_sub, st["sub"])

        draw_down_arrow(
            draw,
            cx=sx(cx),
            y_start=sy(r1_y1 + 1),
            y_tip=sy(r2_y0 - 1),
            shaft_w=4.5 * scale,
            head_w=20.0 * scale,
            head_h=15.0 * scale,
            color=COL_ARROW,
        )

        draw.rounded_rectangle(
            (sx(x0), sy(r2_y0), sx(x1), sy(r2_y1)),
            radius=16 * scale,
            fill=COL_NEUTRAL_FILL,
            outline=COL_NEUTRAL_EDGE,
            width=int(round(3.5 * scale)),
        )
        draw_centered_text(
            draw,
            sx(cx),
            sy(0.5 * (r2_y0 + r2_y1)),
            st["axis"],
            f_neutral,
            COL_INK,
        )

        draw_down_arrow(
            draw,
            cx=sx(cx),
            y_start=sy(r2_y1 + 1),
            y_tip=sy(r3_y0 - 1),
            shaft_w=4.5 * scale,
            head_w=20.0 * scale,
            head_h=15.0 * scale,
            color=COL_ARROW,
        )

        draw.rounded_rectangle(
            (sx(x0), sy(r3_y0), sx(x1), sy(r3_y1)),
            radius=18 * scale,
            fill=st["fill"],
            outline=st["edge"],
            width=int(round(4.0 * scale)),
        )
        draw_centered_text(draw, sx(cx), sy(r3_y0 + 44), st["out_title"], f_box_title, st["title"])
        draw_centered_text(draw, sx(cx), sy(r3_y0 + 93), st["out_sub"], f_box_sub, st["sub"])

    bot_y0, bot_y1 = 2888, 2968
    draw_dashed_rounded_rect(
        draw,
        box=(sx(48), sy(bot_y0), sx(2152), sy(bot_y1)),
        radius=16 * scale,
        fill=COL_WHITE,
        outline=COL_NEUTRAL_EDGE,
        width=3.5 * scale,
        dash_len=22.0 * scale,
        gap_len=14.0 * scale,
    )
    draw_centered_text(
        draw,
        cx=sx(1100),
        y_cap_center=sy(0.5 * (bot_y0 + bot_y1)),
        text="Options compared throughout: G, S and fusion (G+S)",
        font=f_neutral,
        color=COL_INK,
    )

    return hi.resize((canvas_w, panel_h), resample=Image.Resampling.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Figure 1 overview with Panel d.")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional dir for zoom crops.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (writes gs_ecg_overview.png).")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output PNG path.")
    args = parser.parse_args()

    out_path = (args.out_dir / "gs_ecg_overview.png") if args.out_dir is not None else args.out

    assert ORIGINAL_PATH.is_file(), f"Missing original figure backup: {ORIGINAL_PATH}"
    orig = Image.open(ORIGINAL_PATH)
    dpi = orig.info.get("dpi", (300, 300))
    img = orig.convert("RGBA")
    assert img.size == (2200, 2220), f"Unexpected original size: {img.size}"

    for spec in PANEL_ABC_PATCHES:
        patch_text_line(img, spec)

    y_split = 2173
    top_abc = img.crop((0, 0, 2200, y_split))
    panel_d = render_panel_d(canvas_w=2200, y_origin_global=y_split)

    full = Image.new("RGBA", (2200, y_split + panel_d.height), COL_WHITE)
    full.paste(top_abc, (0, 0))
    full.paste(panel_d, (0, y_split))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp.png")
    full.save(tmp_out, dpi=dpi)
    tmp_out.replace(out_path)
    print(f"Saved Figure 1 ({full.size[0]} x {full.size[1]} px, dpi={dpi}) -> {out_path}")

    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        full.save(args.preview_dir / "gs_ecg_overview_with_panel_d.png", dpi=dpi)
        panel_d_crop = full.crop((0, 2195, 2200, full.height))
        panel_d_crop.save(args.preview_dir / "panel_d_crop.png", dpi=dpi)
        combine_crop = full.crop((1600, 85, 2170, 200))
        combine_crop.save(args.preview_dir / "panel_a_combine_crop.png", dpi=dpi)
        print(f"Saved zoom crops -> {args.preview_dir}")


if __name__ == "__main__":
    main()
