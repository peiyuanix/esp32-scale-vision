"""Shared coordinate geometry, camera orientation, rectification, and pose decoding."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# Full-resolution camera frame (1600x1200) is an exact 6.25x multiple of the 256x192 locator input.
RAW_H, RAW_W = 1600, 1200
LOC_H, LOC_W = 256, 192
HEAT_H, HEAT_W = 64, 48
STRIDE_LOC = LOC_H / HEAT_H       # 4.0 px in 256x192
STRIDE_RAW_Y = RAW_H / HEAT_H     # 25.0 px in 1600x1200
STRIDE_RAW_X = RAW_W / HEAT_W     # 25.0 px in 1600x1200
PATCH_S = 96

_GY, _GX = tf.meshgrid(
    tf.cast(tf.range(HEAT_H), tf.float32) + 0.5,
    tf.cast(tf.range(HEAT_W), tf.float32) + 0.5,
    indexing="ij",
)
_LY, _LX = tf.meshgrid(
    tf.cast(tf.range(LOC_H), tf.float32),
    tf.cast(tf.range(LOC_W), tf.float32),
    indexing="ij",
)
_LY = tf.reshape(_LY, [LOC_H, LOC_W, 1])
_LX = tf.reshape(_LX, [LOC_H, LOC_W, 1])


def make_gaussian_kernel(size: int, sigma: float) -> tf.Tensor:
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    k /= k.sum()
    return tf.constant(k[:, :, None, None], dtype=tf.float32)


_K_BLOOM = make_gaussian_kernel(5, 1.15)


def orient_raw_1600x1200(jpeg_path: Path) -> np.ndarray:
    """Decode an OV5640 landscape JPEG and orient it to upright portrait grayscale (1600, 1200, 1) uint8."""
    raw = tf.io.read_file(str(jpeg_path))
    img = tf.io.decode_jpeg(raw, channels=3)
    gray = tf.image.rgb_to_grayscale(img)
    transverse = tf.transpose(tf.reverse(gray, axis=[0, 1]), perm=[1, 0, 2])
    return transverse.numpy()


def make_centered_homography(
    ocx: float,
    ocy: float,
    scx: tf.Tensor,
    scy: tf.Tensor,
    angle_rad: tf.Tensor,
    scale_x: tf.Tensor,
    scale_y: tf.Tensor,
    kx: tf.Tensor,
    ky: tf.Tensor,
) -> tf.Tensor:
    """Build inverse projective transform mapping output pixels (ocx, ocy) to source (scx, scy).

    angle_rad > 0 rotates clockwise in image coordinates.
    """
    cos_a = tf.cos(angle_rad)
    sin_a = tf.sin(angle_rad)
    inv_sx = 1.0 / scale_x
    inv_sy = 1.0 / scale_y

    m00 = cos_a * inv_sx
    m01 = sin_a * inv_sx
    m10 = -sin_a * inv_sy
    m11 = cos_a * inv_sy

    D = 1.0 - kx * ocx - ky * ocy
    c0 = kx / D
    c1 = ky / D
    a0 = (m00 + scx * kx) / D
    a1 = (m01 + scx * ky) / D
    a2 = scx - (m00 * ocx + m01 * ocy) / D
    b0 = (m10 + scy * kx) / D
    b1 = (m11 + scy * ky) / D
    b2 = scy - (m10 * ocx + m11 * ocy) / D
    return tf.stack([a0, a1, a2, b0, b1, b2, c0, c1], axis=-1)


def make_pose_targets(
    cy_loc: tf.Tensor,
    cx_loc: tf.Tensor,
    scale_f: tf.Tensor,
    angle_rad: tf.Tensor,
    has_display: tf.Tensor,
    sigma: float = 1.35,
) -> tf.Tensor:
    """Build CenterNet-Pose supervision target tensor (64, 48, 8):
      [0]: hm_gauss    Gaussian soft heatmap for Focal Loss negative down-weighting
      [1]: hm_pos_mask exact center cell one-hot positive mask
      [2]: target_oy   sub-cell y offset
      [3]: target_ox   sub-cell x offset
      [4]: target_ds   relative scale delta (scale - 1.0)
      [5]: target_sin  sin(angle_rad)
      [6]: target_cos  cos(angle_rad)
      [7]: reg_mask    3x3 neighborhood regression mask around center
    """
    gy = cy_loc / STRIDE_LOC
    gx = cx_loc / STRIDE_LOC
    has_f = tf.cast(has_display, tf.float32)

    gauss = tf.exp(-((_GY - gy) ** 2 + (_GX - gx) ** 2) / (2.0 * sigma * sigma)) * has_f

    iy = tf.clip_by_value(tf.cast(tf.floor(gy), tf.int32), 0, HEAT_H - 1)
    ix = tf.clip_by_value(tf.cast(tf.floor(gx), tf.int32), 0, HEAT_W - 1)
    pos_y = tf.one_hot(iy, HEAT_H, dtype=tf.float32)[:, None]
    pos_x = tf.one_hot(ix, HEAT_W, dtype=tf.float32)[None, :]
    pos_mask = pos_y * pos_x * has_f

    oy_map = tf.clip_by_value(gy - _GY, -1.5, 1.5)
    ox_map = tf.clip_by_value(gx - _GX, -1.5, 1.5)
    ds_map = tf.fill([HEAT_H, HEAT_W], scale_f - 1.0)
    sin_map = tf.fill([HEAT_H, HEAT_W], tf.sin(angle_rad))
    cos_map = tf.fill([HEAT_H, HEAT_W], tf.cos(angle_rad))

    near = tf.cast((tf.abs(_GY - gy) <= 1.45) & (tf.abs(_GX - gx) <= 1.45), tf.float32)
    reg_mask = near * has_f * (0.35 + 0.65 * gauss)

    return tf.stack([gauss, pos_mask, oy_map, ox_map, ds_map, sin_map, cos_map, reg_mask], axis=-1)


def sep_block(x, ch: int, strides: int, name: str):
    x = layers.SeparableConv2D(ch, 3, strides=strides, padding="same", use_bias=False, name=f"{name}_sep")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def decode_centernet_pose(out_6ch: np.ndarray, threshold: float = 0.45):
    """Decode (64, 48, 6) locator output -> (detected, prob, cx_1600, cy_1600, scale_f, angle_deg)."""
    hm_logits = out_6ch[:, :, 0]
    hm_prob = 1.0 / (1.0 + np.exp(-np.clip(hm_logits, -20.0, 20.0)))
    max_p = float(hm_prob.max())
    if max_p < threshold:
        return False, max_p, None, None, 1.0, 0.0
    py, px = np.unravel_index(int(np.argmax(hm_prob)), hm_prob.shape)
    oy = float(np.clip(out_6ch[py, px, 1], -1.2, 1.2))
    ox = float(np.clip(out_6ch[py, px, 2], -1.2, 1.2))
    ds = float(np.clip(out_6ch[py, px, 3], -0.35, 0.45))
    s_v = float(out_6ch[py, px, 4])
    c_v = float(out_6ch[py, px, 5])

    cy_raw = (py + 0.5 + oy) * STRIDE_RAW_Y
    cx_raw = (px + 0.5 + ox) * STRIDE_RAW_X
    scale_f = float(np.clip(1.0 + ds, 0.68, 1.45))
    angle_deg = float(np.degrees(np.arctan2(s_v, max(c_v, 0.1))))
    return True, max_p, cx_raw, cy_raw, scale_f, angle_deg


def rectify_crop_from_raw_1600(
    raw_1600: np.ndarray,
    cx_raw: float,
    cy_raw: float,
    scale_f: float,
    angle_deg: float,
    out_h: int = 48,
    out_w: int = 96,
) -> np.ndarray:
    """Bilinearly rectify, scale, and crop a 48x96 Reader input directly from 1600x1200 grayscale."""
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    ocx = (out_w - 1.0) * 0.5
    ocy = (out_h - 1.0) * 0.5

    a0 = scale_f * cos_a
    a1 = -scale_f * sin_a
    b0 = scale_f * sin_a
    b1 = scale_f * cos_a
    a2 = cx_raw - (a0 * ocx + a1 * ocy)
    b2 = cy_raw - (b0 * ocx + b1 * ocy)

    t = tf.constant([[a0, a1, a2, b0, b1, b2, 0.0, 0.0]], dtype=tf.float32)
    out = tf.raw_ops.ImageProjectiveTransformV3(
        images=raw_1600[None, ...].astype(np.float32),
        transforms=t,
        output_shape=tf.constant([out_h, out_w], dtype=tf.int32),
        fill_value=0.0,
        interpolation="BILINEAR",
        fill_mode="NEAREST",
    )[0]
    return np.clip(np.round(out.numpy()), 0, 255).astype(np.uint8)
