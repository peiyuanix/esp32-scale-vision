"""Physical calibration specification and analytical 7-segment renderer.

Every synthetic training parameter in this project originates from measuring the
real physical scale in `assets/reference/` (used for calibration and replay verification):

1. Scale body geometry (256x192 locator space):
   - Rounded square glass body: ~38x38 px
   - LED display center lies 4.2 px below the top glass edge (~11.1% of height)
2. Empty-screen background alignments (`assets/backgrounds/`):
   - Measured LED-region center and small camera roll correction for each empty
     background photo so the synthetic LED aligns with the real glass surface.
3. Analytical 4x-supersampled 7-segment display templates:
   - Replaces the legacy binary `.npz` cache so every font dimension (`digit_h`,
     `digit_w`, `pitch`, `slant`, `gap`, `stroke_radii`) is explicit and easy
     to recalibrate for a different scale.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

TRAINING_DIR = Path(__file__).resolve().parent
ASSETS_DIR = TRAINING_DIR / "assets"
BACKGROUNDS_DIR = ASSETS_DIR / "backgrounds"
REFERENCE_DIR = ASSETS_DIR / "reference"

ROI_H, ROI_W = 48, 96
SUPERSAMPLE = 4

SEG_NAMES = ("a", "b", "c", "d", "e", "f", "g")
DIGITS_SEG = {
    "0": "abcdef",
    "1": "bc",
    "2": "abdeg",
    "3": "abcdg",
    "4": "bcfg",
    "5": "acdfg",
    "6": "acdefg",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcdfg",
    "_": "",
}

DIGIT_SEG_LUT = np.zeros((11, 7), dtype=np.float32)
for _d in range(10):
    for _si, _sn in enumerate(SEG_NAMES):
        if _sn in DIGITS_SEG[str(_d)]:
            DIGIT_SEG_LUT[_d, _si] = 1.0

# ---------------------------------------------------------------------------
# Step 0 Calibration Measurements (measured from `assets/reference/` lit shots)
# ---------------------------------------------------------------------------

# In 256x192 locator coordinates, the 38x38 glass body has top_edge -> LED = 4.2 px (11.1%).
SCALE_GLASS_HEIGHT_256 = 38.0
SCALE_LED_FROM_TOP_256 = 4.2

# Empty-screen backgrounds for the locator (256x192 coordinates + roll correction deg).
LOCATOR_BG_SPECS = [
    ("empty_bright_1.jpg",    (69.5, 97.1), +3.9, "clean"),
    ("empty_bright_2.jpg",    (69.5, 97.1), +3.9, "bg_only"),
    ("empty_dark.jpg",        (65.5, 89.1), +3.8, "clean"),
    ("standing_bright_1.jpg", (52.5, 83.6), +2.8, "feet"),
    ("standing_bright_2.jpg", (52.5, 83.6), +1.7, "feet"),
]
LEGACY_BG_NAME = "empty_legacy_gray.jpg"

# Empty-screen backgrounds for the reader (1600x1200 rotated coordinates).
READER_BG_SPECS = [
    ("empty_bright_1.jpg",    (434, 622), True),
    ("empty_bright_2.jpg",    (434, 622), False),
    ("empty_dark.jpg",        (409, 572), True),
    ("standing_bright_1.jpg", (328, 535), True),
    ("standing_bright_2.jpg", (328, 535), False),
]

# Real lit reference shots (used for calibration check, preview comparison & replay).
# (label, filename, led_center_256, angle_deg, expected_cents)
REFERENCE_LIT_SPECS = [
    ("REAL shifted", "lit_bright_shifted.jpg", (39.3, 82.3), 0.0, 1605),
    ("REAL dark",    "lit_dark.jpg",           (37.0, 74.0), 4.7, 4755),
    ("REAL tilted",  "lit_bright_tilted.jpg",  (40.9, 77.1), 9.7, 3445),
]


def dist_to_segment(
    px: np.ndarray,
    py: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> np.ndarray:
    vx, vy = x1 - x0, y1 - y0
    l2 = vx * vx + vy * vy + 1e-12
    t = np.clip(((px - x0) * vx + (py - y0) * vy) / l2, 0.0, 1.0)
    cx = x0 + t * vx
    cy = y0 + t * vy
    return np.hypot(px - cx, py - cy)


def build_locator_7seg_banks(
    radii: tuple[float, ...] = (0.74, 0.92, 1.12),
    digit_h: float = 13.8,
    digit_w: float = 6.5,
    pitch: float = 8.4,
    slant: float = 0.16,
    gap: float = 1.05,
    aa: float = 0.42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render 4x-supersampled zero-bleed 7-segment banks for locator synthesis.

    Returns `(templates_bank, dp_bank, kg_bank, digit_seg_lut)` with shapes:
      - templates_bank: (len(radii), 4, 7, 48, 96)
      - dp_bank:        (len(radii), 48, 96)
      - kg_bank:        (len(radii), 48, 96)
      - digit_seg_lut:  (11, 7)
    """
    H4, W4 = ROI_H * SUPERSAMPLE, ROI_W * SUPERSAMPLE
    yy4, xx4 = np.mgrid[0:H4, 0:W4].astype(np.float32)
    y = (yy4 + 0.5) / SUPERSAMPLE
    x = (xx4 + 0.5) / SUPERSAMPLE

    cy = (ROI_H - 1) * 0.5
    cx = (ROI_W - 1) * 0.5

    xs_pos = [
        cx - 1.5 * pitch - 0.5,
        cx - 0.5 * pitch - 0.3,
        cx + 0.5 * pitch + 0.3,
        cx + 1.5 * pitch + 0.5,
    ]
    hh = digit_h * 0.5
    hw = digit_w * 0.5

    def to_pt(dcx: float, ux: float, uy: float) -> tuple[float, float]:
        return dcx + ux + slant * uy, cy + uy

    seg_defs = {
        "a": (-hw + gap, -hh,         +hw - gap, -hh),
        "b": (+hw,       -hh + gap,   +hw,       -gap * 0.85),
        "c": (+hw,       +gap * 0.85, +hw,       +hh - gap),
        "d": (-hw + gap, +hh,         +hw - gap, +hh),
        "e": (-hw,       +gap * 0.85, -hw,       +hh - gap),
        "f": (-hw,       -hh + gap,   -hw,       -gap * 0.85),
        "g": (-hw + gap, 0.0,         +hw - gap, 0.0),
    }

    dp_x, dp_y = to_pt(0.5 * (xs_pos[1] + xs_pos[2]), 0.0, +hh - 0.3)
    d_dp = np.hypot(x - dp_x, y - dp_y)
    dp_val = np.clip((0.75 + aa - d_dp) / (2.0 * aa), 0.0, 1.0).reshape(ROI_H, SUPERSAMPLE, ROI_W, SUPERSAMPLE).mean(axis=(1, 3)).astype(np.float32)

    kg_x, kg_y = to_pt(xs_pos[3] + hw + 2.6, 0.0, +hh - 0.6)
    d_kg = np.hypot((x - kg_x) / 1.15, (y - kg_y) / 1.0)
    kg_val = (np.clip((1.05 + aa - d_kg) / (2.0 * aa), 0.0, 1.0).reshape(ROI_H, SUPERSAMPLE, ROI_W, SUPERSAMPLE).mean(axis=(1, 3)) * 0.70).astype(np.float32)

    banks, dps, kgs = [], [], []
    for r in radii:
        tpl = np.zeros((4, 7, ROI_H, ROI_W), dtype=np.float32)
        for pos, dcx in enumerate(xs_pos):
            for si, sname in enumerate(SEG_NAMES):
                ux0, uy0, ux1, uy1 = seg_defs[sname]
                x0, y0 = to_pt(dcx, ux0, uy0)
                x1, y1 = to_pt(dcx, ux1, uy1)
                d = dist_to_segment(x, y, x0, y0, x1, y1)
                val4 = np.clip((r + aa - d) / (2.0 * aa), 0.0, 1.0)
                tpl[pos, si] = val4.reshape(ROI_H, SUPERSAMPLE, ROI_W, SUPERSAMPLE).mean(axis=(1, 3))
        banks.append(tpl)
        dps.append(dp_val)
        kgs.append(kg_val)

    return (
        np.stack(banks, axis=0),
        np.stack(dps, axis=0),
        np.stack(kgs, axis=0),
        DIGIT_SEG_LUT.copy(),
    )


def build_reader_7seg_banks(
    radii: tuple[float, ...] = (1.18, 1.48, 1.82),
    digit_h: float = 19.0,
    digit_w: float = 9.2,
    pitch: float = 11.8,
    slant: float = 0.10,
    gap: float = 1.40,
    aa: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render 4x-supersampled HD 7-segment banks calibrated to 1600x1200 rectified 48x96 crops."""
    H4, W4 = ROI_H * SUPERSAMPLE, ROI_W * SUPERSAMPLE
    yy4, xx4 = np.mgrid[0:H4, 0:W4].astype(np.float32)
    y = (yy4 + 0.5) / SUPERSAMPLE
    x = (xx4 + 0.5) / SUPERSAMPLE

    cy = (ROI_H - 1) * 0.5
    cx = (ROI_W - 1) * 0.5 - 1.5

    hh = digit_h * 0.5
    hw = digit_w * 0.5
    xs_pos = [
        cx - 1.5 * pitch - 0.5,
        cx - 0.5 * pitch - 0.3,
        cx + 0.5 * pitch + 0.4,
        cx + 1.5 * pitch + 0.6,
    ]

    def to_pt(dcx: float, ux: float, uy: float) -> tuple[float, float]:
        return dcx + ux + slant * uy, cy + uy

    seg_defs = {
        "a": (-hw + gap, -hh,         +hw - gap, -hh),
        "b": (+hw,       -hh + gap,   +hw,       -gap * 0.85),
        "c": (+hw,       +gap * 0.85, +hw,       +hh - gap),
        "d": (-hw + gap, +hh,         +hw - gap, +hh),
        "e": (-hw,       +gap * 0.85, -hw,       +hh - gap),
        "f": (-hw,       -hh + gap,   -hw,       -gap * 0.85),
        "g": (-hw + gap, 0.0,         +hw - gap, 0.0),
    }

    t_banks, dp_banks, kg_banks = [], [], []
    for r in radii:
        tpl = np.zeros((4, 7, ROI_H, ROI_W), dtype=np.float32)
        for pos, dcx in enumerate(xs_pos):
            for si, sname in enumerate(SEG_NAMES):
                ux0, uy0, ux1, uy1 = seg_defs[sname]
                x0, y0 = to_pt(dcx, ux0, uy0)
                x1, y1 = to_pt(dcx, ux1, uy1)
                d = dist_to_segment(x, y, x0, y0, x1, y1)
                val4 = np.clip((r + aa - d) / (2.0 * aa), 0.0, 1.0)
                tpl[pos, si] = val4.reshape(ROI_H, SUPERSAMPLE, ROI_W, SUPERSAMPLE).mean(axis=(1, 3))

        dp_x = 0.5 * (xs_pos[1] + xs_pos[2]) + slant * (hh - 0.5)
        dp_y = cy + hh - 0.5
        d_dp = np.hypot(x - dp_x, y - dp_y)
        dp = np.clip((r * 1.05 + aa - d_dp) / (2.0 * aa), 0.0, 1.0).reshape(ROI_H, SUPERSAMPLE, ROI_W, SUPERSAMPLE).mean(axis=(1, 3))

        kg_x0, kg_y0 = xs_pos[3] + hw + 2.6 + slant * hh, cy + hh - 0.2
        kg_x1, kg_y1 = kg_x0 + 2.6, kg_y0
        d_kg = dist_to_segment(x, y, kg_x0, kg_y0, kg_x1, kg_y1)
        kg = np.clip((r * 0.95 + aa - d_kg) / (2.0 * aa), 0.0, 1.0).reshape(ROI_H, SUPERSAMPLE, ROI_W, SUPERSAMPLE).mean(axis=(1, 3))

        t_banks.append(tpl)
        dp_banks.append(dp)
        kg_banks.append(kg)

    return np.stack(t_banks, axis=0), np.stack(dp_banks, axis=0), np.stack(kg_banks, axis=0)
