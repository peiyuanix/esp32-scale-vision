"""Render the two public self-test JPEGs from geometry, with no capture data."""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from scale_spec import DIGIT_SEG_LUT, ROI_H, ROI_W, build_reader_7seg_banks


def render(digits, angle_deg, background, pen):
    y, x = np.ogrid[:1600, :1200]
    angle = np.radians(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    center_x, center_y = 312, 522
    u = c * (x - center_x) + s * (y - center_y)
    v = -s * (x - center_x) + c * (y - center_y)
    bright = background > 50
    floor = background + np.broadcast_to(x, (1600, 1200)) / 1200 * (15 if bright else 6)
    floor = np.where(np.abs(y - (center_y - 80)) < 22, floor * 0.24, floor)
    dx = np.maximum(np.abs(u) - 105, 0)
    dy = np.maximum(np.abs(v - 93) - 104, 0)
    glass = dx ** 2 + dy ** 2 <= 15 ** 2
    scene = np.where(glass, floor * (1.20 if bright else 0.82) + 5, floor)

    templates, dot, kg = build_reader_7seg_banks()
    mask = np.asarray(DIGIT_SEG_LUT)[[int(digit) for digit in digits]]
    led = np.max(templates[pen] * mask[..., None, None], axis=(0, 1))
    led = np.maximum(np.maximum(led, 0.35 * dot[pen]), 0.48 * kg[pen])
    tx = np.rint(u + (ROI_W - 1) / 2).astype(int)
    ty = np.rint(v + (ROI_H - 1) / 2).astype(int)
    inside = (tx >= 0) & (tx < ROI_W) & (ty >= 0) & (ty < ROI_H)
    scene[inside] += (132 if bright else 175) * led[ty[inside], tx[inside]]
    portrait = np.clip(scene, 0, 255).astype(np.uint8)[..., None]
    camera = tf.reverse(tf.transpose(portrait, [1, 0, 2]), [0, 1])
    return tf.image.encode_jpeg(camera, quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tf.io.write_file(str(args.output / "dark.jpg"), render("4765", 0, 16, 1))
    tf.io.write_file(str(args.output / "tilt.jpg"), render("3445", 7, 16, 1))


if __name__ == "__main__":
    main()
