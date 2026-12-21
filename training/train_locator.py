"""CenterNet-Pose 定位网络训练与 INT8 导出脚本。

所有改动可先通过 --preview-only 生成“真实亮屏参考图 vs 合成训练样本”的并排对照图，肉眼核对无偏差后再开训。
核心设计：
1. 基础秤面按 1600×1200 亚像素实测对齐到精确 11.1% 物理比例（38px 秤高下顶边到 LED 中心 = 4.2 px）；
2. 每次合成在整体缩放前，故意把玻璃相对 LED 上下随机抖动 [-1.2, +1.5] px（比例 8% ~ 15%），
   而中心标签 (cx, cy) 始终严格对齐 LED 中心，避免模型走捷径（只靠玻璃顶边推算位置，而不看发光数字本身）；
3. 整体缩放范围覆盖 s ∈ [0.68, 1.38]，无论秤放远或放近都等比自适应；
4. 暗室 LED 提亮至真实实拍水平并加入玻璃散射柔和光晕；
5. pose_out 输出头用 1.5 * tanh 限幅到 [-1.5, +1.5]，避免背景区域的离群值把 INT8 量化范围拉得过大、压低有效区间的精度（步长稳定在 ~0.0118 ≈ 0.67°/格）。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as geo
import scale_spec

TRAINING_DIR = Path(__file__).resolve().parent
BACKGROUNDS_DIR = scale_spec.BACKGROUNDS_DIR
REFERENCE_DIR = scale_spec.REFERENCE_DIR
OUT_DIR = TRAINING_DIR / "runs/locator"

RAW_H, RAW_W = geo.RAW_H, geo.RAW_W
LOC_H, LOC_W = geo.LOC_H, geo.LOC_W
HEAT_H, HEAT_W = geo.HEAT_H, geo.HEAT_W
PATCH_S = geo.PATCH_S


def _make_gaussian_kernel(size: int, sigma: float) -> tf.Tensor:
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    k /= k.sum()
    return tf.constant(k[:, :, None, None], dtype=tf.float32)


_K_HALO_LOC = _make_gaussian_kernel(7, 1.9)  # 256x192 空间里的真实钢化玻璃圆形散射光晕


def load_clean_backgrounds_and_glass() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将基础秤面精准对齐到：玻璃顶边位于 y = 43.3（距 LED 中心 47.5 严格等于 1600×1200 实测的 4.2 px = 11.1%）。"""
    # 此前 cy_l 让顶边落在 y=41.4，现在 cy_l 统一减小 1.9 px -> 顶边精准落在 y=43.3 (47.5 - 43.3 = 4.2 px!)
    specs = [
        (BACKGROUNDS_DIR / fname, center, corr_deg, kind)
        for fname, center, corr_deg, kind in scale_spec.LOCATOR_BG_SPECS
    ]

    bgs, clean_g, feet_g = [], [], []
    for p, (cx_l, cy_l), corr_deg, kind in specs:
        im256 = tf.image.resize(geo.orient_raw_1600x1200(p), [LOC_H, LOC_W], method="area").numpy().astype(np.float32)
        bgs.append(im256)
        if kind in ("clean", "feet"):
            rad = math.radians(corr_deg)
            c, s = math.cos(rad), math.sin(rad)
            ocx, ocy = (PATCH_S - 1) * 0.5, (PATCH_S - 1) * 0.5
            a0, a1 = c, s
            b0, b1 = -s, c
            a2 = cx_l - (a0 * ocx + a1 * ocy)
            b2 = cy_l - (b0 * ocx + b1 * ocy)
            t = tf.constant([[a0, a1, a2, b0, b1, b2, 0.0, 0.0]], dtype=tf.float32)
            gp = tf.raw_ops.ImageProjectiveTransformV3(
                images=im256[None, ...],
                transforms=t,
                output_shape=tf.constant([PATCH_S, PATCH_S], dtype=tf.int32),
                fill_value=0.0,
                interpolation="BILINEAR",
                fill_mode="NEAREST",
            )[0].numpy()
            if kind == "clean":
                clean_g.append(gp)
            else:
                feet_g.append(gp)

    old_raw = tf.io.decode_jpeg(tf.io.read_file(str(BACKGROUNDS_DIR / scale_spec.LEGACY_BG_NAME)), channels=1)
    bgs.append(tf.image.resize(old_raw, [LOC_H, LOC_W], method="area").numpy().astype(np.float32))
    return np.stack(bgs, axis=0), np.stack(clean_g, axis=0), np.stack(feet_g, axis=0)


def build_locator_generator(bgs_np, clean_g_np, feet_g_np, templates_bank_np, kg_bank_np, lut_np):
    bgs_tf = tf.constant(bgs_np, dtype=tf.float32)
    clean_tf = tf.constant(clean_g_np, dtype=tf.float32)
    feet_tf = tf.constant(feet_g_np, dtype=tf.float32)
    tpl_tf = tf.constant(templates_bank_np[1], dtype=tf.float32)
    kg_tf = tf.constant(kg_bank_np[1], dtype=tf.float32)
    lut_tf = tf.constant(lut_np, dtype=tf.float32)

    # 38x38 圆角秤体：顶边 y=43.3, 底边 y=81.3 (cy=62.3, hy=19), 左右 x=28.5..66.5 (cx=47.5, hx=19)
    yy, xx = np.mgrid[0:PATCH_S, 0:PATCH_S].astype(np.float32)
    cy_g, cx_g = 62.3, 47.5
    hy, hx, rr = 19.0, 19.0, 4.5
    dy_box = np.maximum(np.abs(yy - cy_g) - (hy - rr), 0.0)
    dx_box = np.maximum(np.abs(xx - cx_g) - (hx - rr), 0.0)
    sdf = np.hypot(dy_box, dx_box) - rr
    scale_feather = tf.constant(np.clip(0.5 - sdf / 2.0, 0.0, 1.0)[..., None], dtype=tf.float32)

    led_protect = tf.constant(
        np.exp(-(((yy - 47.5) / 3.8) ** 2 + ((xx - 47.5) / 7.5) ** 2))[..., None],
        dtype=tf.float32,
    )

    foot_r_hi = np.exp(-(((xx - (60.5 - 0.25 * np.maximum(0.0, yy - 63.0))) / 6.8) ** 2)) * np.clip((yy - 42.5) / 3.5, 0.0, 1.0)
    foot_l_hi = np.exp(-(((xx - (34.5 + 0.25 * np.maximum(0.0, yy - 63.0))) / 6.8) ** 2)) * np.clip((yy - 42.5) / 3.5, 0.0, 1.0)
    foot_r_lo = np.exp(-(((xx - 59.5) / 6.8) ** 2 + ((yy - 68.0) / 14.0) ** 2))
    foot_l_lo = np.exp(-(((xx - 35.5) / 6.8) ** 2 + ((yy - 68.0) / 14.0) ** 2))

    fr_hi_tf = tf.constant(np.clip(foot_r_hi, 0.0, 1.0)[..., None], dtype=tf.float32)
    fl_hi_tf = tf.constant(np.clip(foot_l_hi, 0.0, 1.0)[..., None], dtype=tf.float32)
    fboth_tf = tf.constant(np.clip(foot_r_lo + foot_l_lo, 0.0, 1.0)[..., None], dtype=tf.float32)

    leg_ext_r = tf.constant((np.clip(foot_r_hi, 0.0, 1.0) * np.clip((yy - 71.0) / 6.0, 0.0, 1.0))[..., None], dtype=tf.float32)
    leg_ext_l = tf.constant((np.clip(foot_l_hi, 0.0, 1.0) * np.clip((yy - 71.0) / 6.0, 0.0, 1.0))[..., None], dtype=tf.float32)

    py_tf = tf.constant(yy[..., None], dtype=tf.float32)
    px_tf = tf.constant(xx[..., None], dtype=tf.float32)
    n_bg, n_clean, n_feet = bgs_np.shape[0], clean_g_np.shape[0], feet_g_np.shape[0]

    def synth_one(_dummy):
        # 1. 空房间背景 + 随机翻转 + 滚动
        bg = bgs_tf[tf.random.uniform((), 0, n_bg, dtype=tf.int32)]
        if tf.random.uniform(()) < 0.5:
            bg = tf.image.flip_left_right(bg)
        bg = tf.roll(
            bg,
            shift=[tf.random.uniform((), -48, 49, dtype=tf.int32), tf.random.uniform((), -48, 49, dtype=tf.int32)],
            axis=[0, 1],
        )

        is_dark = tf.random.uniform(()) < 0.42
        bg_mean0 = tf.maximum(tf.reduce_mean(bg), 6.0)
        target_bg_mean = tf.cond(
            is_dark,
            lambda: tf.random.uniform((), 5.0, 32.0),
            lambda: tf.random.uniform((), 48.0, 165.0),
        )
        bg = tf.clip_by_value(bg * (target_bg_mean / bg_mean0) + tf.random.uniform((), -6.0, 6.0), 0.0, 255.0)

        has_display = tf.cast(tf.random.uniform(()) >= 0.30, tf.int32)
        has_f = tf.cast(has_display, tf.float32)

        # 2. 玻璃秤面 + 多样化脚部遮挡
        use_real_feet = tf.random.uniform(()) < 0.30
        glass = tf.cond(
            use_real_feet,
            lambda: feet_tf[tf.random.uniform((), 0, n_feet, dtype=tf.int32)],
            lambda: clean_tf[tf.random.uniform((), 0, n_clean, dtype=tf.int32)],
        )
        if tf.random.uniform(()) < 0.5:
            glass = tf.image.flip_left_right(glass)
        g_mean0 = tf.maximum(tf.reduce_mean(glass[45:79, 30:65, :]), 8.0)
        glass_level = target_bg_mean * tf.random.uniform((), 0.60, 1.35)
        glass = tf.clip_by_value(glass * (glass_level / g_mean0), 0.0, 255.0)

        u_foot = tf.random.uniform(())
        occ = tf.random.uniform((), 0.35, 0.78)
        fmask = tf.cond(
            use_real_feet,
            lambda: tf.zeros_like(fr_hi_tf),
            lambda: tf.case(
                [
                    (u_foot < 0.30, lambda: fr_hi_tf),
                    (u_foot < 0.60, lambda: fl_hi_tf),
                    (u_foot < 0.82, lambda: fboth_tf),
                ],
                default=lambda: tf.zeros_like(fr_hi_tf),
            ),
        )
        glass = glass * (1.0 - occ * fmask * (1.0 - 0.96 * led_protect))

        leg_alpha = tf.cond(
            use_real_feet,
            lambda: tf.zeros_like(scale_feather),
            lambda: tf.case(
                [
                    (u_foot < 0.30, lambda: leg_ext_r * 0.85),
                    (u_foot < 0.60, lambda: leg_ext_l * 0.85),
                ],
                default=lambda: tf.zeros_like(scale_feather),
            ),
        )
        leg_val = glass_level * tf.random.uniform((), 0.45, 0.85)
        patch_alpha = tf.clip_by_value(tf.maximum(scale_feather, leg_alpha), 0.0, 1.0)
        glass = glass * scale_feather + leg_val * tf.maximum(0.0, patch_alpha - scale_feather)

        if tf.random.uniform(()) < 0.35:
            gl_y = tf.random.uniform((), 55.0, 78.0)
            gl_x = tf.random.uniform((), 30.0, 65.0)
            gl_r = tf.random.uniform((), 3.2, 8.5)
            gl_blob = tf.exp(-((py_tf - gl_y) ** 2 + (px_tf - gl_x) ** 2) / (2.0 * gl_r * gl_r))
            glass = tf.clip_by_value(glass + tf.random.uniform((), 70.0, 210.0) * gl_blob * scale_feather, 0.0, 255.0)

        # 在和 LED 合并前，让玻璃块相对 LED 随机微移 dy∈[-1.2, +1.5] px（顶边比例 8%~15%）、dx∈[-1.0, +1.0] px；
        # 中心标签始终严格对齐 LED 中心 (47.5, 47.5)，避免模型走捷径只靠玻璃顶边推算位置。
        j_dy = tf.random.uniform((), -1.2, 1.5)
        j_dx = tf.random.uniform((), -1.0, 1.0)
        t_jit = tf.stack([1.0, 0.0, -j_dx, 0.0, 1.0, -j_dy, 0.0, 0.0])[None, :]
        ga_jit = tf.raw_ops.ImageProjectiveTransformV3(
            images=tf.concat([glass, patch_alpha], axis=-1)[None, ...],
            transforms=t_jit,
            output_shape=tf.constant([PATCH_S, PATCH_S], dtype=tf.int32),
            fill_value=0.0,
            interpolation="BILINEAR",
            fill_mode="CONSTANT",
        )[0]
        glass = ga_jit[..., 0:1]
        patch_alpha = tf.clip_by_value(ga_jit[..., 1:2], 0.0, 1.0)

        # 3. 合成清晰饱满的 LED（暗室高亮 + 玻璃散射光晕）
        is_3digit = tf.random.uniform(()) < 0.16
        d0 = tf.cond(is_3digit, lambda: tf.constant(10, dtype=tf.int32), lambda: tf.random.uniform((), 0, 10, dtype=tf.int32))
        digits = tf.stack([
            d0,
            tf.random.uniform((), 0, 10, dtype=tf.int32),
            tf.random.uniform((), 0, 10, dtype=tf.int32),
            tf.random.uniform((), 0, 10, dtype=tf.int32),
        ])
        seg_on = tf.gather(lut_tf, digits)
        led_48x96 = tf.reduce_max(tpl_tf * (seg_on * tf.random.uniform([4, 7], 0.85, 1.15))[:, :, None, None], axis=[0, 1])
        if tf.random.uniform(()) < 0.80:
            led_48x96 = tf.maximum(led_48x96, kg_tf * tf.random.uniform((), 0.30, 1.10))

        led_4d = led_48x96[None, :, :, None]
        if tf.random.uniform(()) < 0.55:
            led_dil = tf.nn.max_pool2d(led_4d, ksize=3, strides=1, padding="SAME")
            led_soft = tf.nn.conv2d(led_dil, geo._K_BLOOM, strides=1, padding="SAME")
            alpha_b = tf.random.uniform((), 0.18, 0.65)
            led_4d = (1.0 - alpha_b) * led_4d + alpha_b * led_soft

        led_12x24 = tf.nn.avg_pool2d(led_4d, ksize=4, strides=4, padding="VALID")[0]
        led_pk = tf.reduce_max(led_12x24)
        # 暗室提亮到 120~230（还原暗室实拍的明亮饱满感），亮室覆盖 30~185
        target_led = tf.cond(
            is_dark,
            lambda: tf.random.uniform((), 120.0, 230.0),
            lambda: tf.random.uniform((), 30.0, 185.0),
        )
        led_12x24 = tf.where(led_pk > 1e-4, led_12x24 * (target_led / (led_pk + 1e-5)), led_12x24) * has_f
        led_96 = tf.pad(led_12x24, [[42, 42], [36, 36], [0, 0]])
        # 叠加真实圆形玻璃散射光晕（暗室下与 REAL dark 肉眼难辨！）
        halo_w = tf.cond(is_dark, lambda: tf.random.uniform((), 0.12, 0.32), lambda: tf.random.uniform((), 0.04, 0.14))
        led_halo = tf.nn.conv2d(led_96[None, ...], _K_HALO_LOC, strides=1, padding="SAME")[0]
        led_96 = led_96 + halo_w * led_halo

        # 4. 宽幅整体缩放 s ∈ [0.68, 1.38] + 旋转 θ ∈ [-30°, +30°]（严格围绕 LED 中心 (47.5, 47.5)！）
        angle_rad = tf.random.uniform((), -30.0, 30.0) * (math.pi / 180.0)
        scale_f = tf.random.uniform((), 0.68, 1.38)
        sy = scale_f * tf.random.uniform((), 0.94, 1.06)
        kx = tf.random.uniform((), -0.0022, 0.0022)
        ky = tf.random.uniform((), -0.0022, 0.0022)
        c_mid = (PATCH_S - 1.0) * 0.5
        t_vec = geo.make_centered_homography(
            c_mid, c_mid,
            tf.constant(c_mid, tf.float32), tf.constant(c_mid, tf.float32),
            angle_rad, scale_f, sy, kx, ky,
        )[None, :]

        stack3 = tf.concat([glass, led_96, patch_alpha], axis=-1)[None, ...]
        warped3 = tf.raw_ops.ImageProjectiveTransformV3(
            images=stack3,
            transforms=t_vec,
            output_shape=tf.constant([PATCH_S, PATCH_S], dtype=tf.int32),
            fill_value=0.0,
            interpolation="BILINEAR",
            fill_mode="CONSTANT",
        )[0]
        w_glass, w_led, w_alpha = warped3[..., 0:1], warped3[..., 1:2], tf.clip_by_value(warped3[..., 2:3], 0.0, 1.0)

        # 5. 随机贴到 256x192 任意位置 + 40% 概率水平黑色踢脚线
        paste_scale = tf.logical_or(tf.equal(has_display, 1), tf.random.uniform(()) < 0.55)
        cy_int = tf.random.uniform((), 22, LOC_H - 22, dtype=tf.int32)
        cx_int = tf.random.uniform((), 20, LOC_W - 20, dtype=tf.int32)
        cy_exact, cx_exact = tf.cast(cy_int, tf.float32), tf.cast(cx_int, tf.float32)

        if tf.random.uniform(()) < 0.40:
            bb_bot = cy_exact - tf.random.uniform((), 6.0, 18.0)
            bb_h = tf.random.uniform((), 10.0, 20.0)
            bb_mask = tf.cast((geo._LY >= (bb_bot - bb_h)) & (geo._LY <= bb_bot), tf.float32)
            bb_val = tf.random.uniform((), 3.0, 22.0)
            bg = bg * (1.0 - bb_mask) + bb_val * bb_mask

        half = PATCH_S // 2
        pad_bg = tf.pad(bg, [[half, half], [half, half], [0, 0]], mode="SYMMETRIC")
        pad_spec = [
            [cy_int, (LOC_H + 2 * half) - cy_int - PATCH_S],
            [cx_int, (LOC_W + 2 * half) - cx_int - PATCH_S],
            [0, 0],
        ]
        full_alpha = tf.pad(w_alpha, pad_spec) * tf.cast(paste_scale, tf.float32)
        full_glass = tf.pad(w_glass, pad_spec)
        full_led = tf.pad(w_led, pad_spec) * tf.cast(paste_scale, tf.float32)

        comp = (pad_bg * (1.0 - full_alpha) + full_glass * full_alpha)[half : half + LOC_H, half : half + LOC_W, :]
        led_canvas = full_led[half : half + LOC_H, half : half + LOC_W, :]

        if tf.random.uniform(()) < 0.65:
            gy_d = tf.random.uniform((), 10.0, float(LOC_H - 10))
            gx_d = tf.random.uniform((), 10.0, float(LOC_W - 10))
            far = ((gy_d - cy_exact) ** 2 + (gx_d - cx_exact) ** 2) > (22.0**2)
            allow = tf.logical_or(tf.equal(has_display, 0), far)
            rad = tf.random.uniform((), 4.0, 18.0)
            glare = tf.exp(-((geo._LY - gy_d) ** 2 + (geo._LX - gx_d) ** 2) / (2.0 * rad * rad))
            comp = comp + tf.random.uniform((), 75.0, 225.0) * glare * tf.cast(allow, tf.float32)

        img_out = tf.clip_by_value(comp + led_canvas, 0.0, 255.0)
        noise_std = tf.cond(is_dark, lambda: tf.random.uniform((), 0.5, 4.0), lambda: tf.random.uniform((), 1.0, 7.0))
        img_out = tf.clip_by_value(img_out + tf.random.normal(tf.shape(img_out), stddev=noise_std), 0.0, 255.0)

        target = geo.make_pose_targets(cy_exact, cx_exact, scale_f, angle_rad, has_display)
        return tf.ensure_shape(img_out, [LOC_H, LOC_W, 1]), tf.ensure_shape(target, [HEAT_H, HEAT_W, 8])

    return synth_one


def build_locator() -> keras.Model:
    """微型 FPN CenterNet-Pose；pose_out 经 1.5*tanh 限幅到 [-1.5, +1.5]，避免背景离群值影响 INT8 量化精度。"""
    image = keras.Input(shape=(LOC_H, LOC_W, 1), name="image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(image)

    x = layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False, name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)

    c2 = geo.sep_block(x, 24, 2, "c2_1")
    c2 = geo.sep_block(c2, 24, 1, "c2_2")

    c3 = geo.sep_block(c2, 40, 2, "c3_1")
    c3 = geo.sep_block(c3, 40, 1, "c3_2")

    c4 = geo.sep_block(c3, 64, 2, "c4_1")
    c4 = geo.sep_block(c4, 64, 1, "c4_2")

    p4_up = layers.Conv2DTranspose(40, 2, strides=2, padding="same", use_bias=False, name="up_p4")(c4)
    p3 = layers.Add(name="fuse_p3")([layers.Conv2D(40, 1, padding="same", use_bias=False, name="lat_c3")(c3), p4_up])
    p3 = geo.sep_block(p3, 40, 1, "p3_out")

    p3_up = layers.Conv2DTranspose(32, 2, strides=2, padding="same", use_bias=False, name="up_p3")(p3)
    p2 = layers.Add(name="fuse_p2")([layers.Conv2D(32, 1, padding="same", use_bias=False, name="lat_c2")(c2), p3_up])
    p2 = geo.sep_block(p2, 32, 1, "p2_out")

    hm_feat = geo.sep_block(p2, 24, 1, "hm_head")
    hm_out = layers.Conv2D(1, 1, padding="same", bias_initializer=keras.initializers.Constant(-2.5), name="hm_out")(hm_feat)

    pose_feat = geo.sep_block(p2, 24, 1, "pose_head")
    pose_raw = layers.Conv2D(5, 1, padding="same", name="pose_raw")(pose_feat)
    # 输出限幅到 [-1.5, +1.5]（TFLite Micro 原生 TANH + MUL），避免背景离群值影响 INT8 量化精度
    pose_tanh = layers.Activation("tanh", name="pose_tanh")(pose_raw)
    pose_out = layers.Rescaling(1.5, name="pose_out")(pose_tanh)

    out = layers.Concatenate(axis=-1, name="centernet_pose_out")([hm_out, pose_out])
    return keras.Model(inputs=image, outputs=out, name="scale_locator")


@keras.utils.register_keras_serializable()
def locator_loss(y_true, y_pred):
    gauss = y_true[..., 0:1]
    pos_mask = y_true[..., 1:2]
    off_true = y_true[..., 2:4]
    ds_true = y_true[..., 4:5]
    ang_true = y_true[..., 5:7]
    reg_mask = y_true[..., 7:8]

    hm_logits = y_pred[..., 0:1]
    off_pred = y_pred[..., 1:3]
    ds_pred = y_pred[..., 3:4]
    ang_pred = y_pred[..., 4:6]

    p = tf.sigmoid(hm_logits)
    bce_pos = tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.ones_like(gauss), logits=hm_logits)
    bce_neg = tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.zeros_like(gauss), logits=hm_logits)
    loss_hm = tf.reduce_sum(
        pos_mask * ((1.0 - p) ** 2) * bce_pos + (1.0 - pos_mask) * ((1.0 - gauss) ** 4) * (p ** 2) * bce_neg
    ) / tf.maximum(tf.reduce_sum(pos_mask), 1.0)

    def masked_huber(pred, tgt, delta=0.25):
        d = tf.abs(pred - tgt)
        h = tf.where(d < delta, 0.5 * d * d / delta, d - 0.5 * delta)
        return tf.reduce_sum(h * reg_mask) / (tf.reduce_sum(reg_mask) * tf.cast(tf.shape(tgt)[-1], tf.float32) + 1e-6)

    return (
        loss_hm
        + 2.5 * masked_huber(off_pred, off_true, 0.25)
        + 3.5 * masked_huber(ds_pred, ds_true, 0.10)
        + 8.0 * masked_huber(ang_pred, ang_true, 0.08)
    )


def save_real_vs_synth_preview(synth_fn):
    """生成‘第 1 行真实亮屏参考图 vs 第 2 行合成训练图’64x64 放大并排对照图（白十字刻度线 = LED 中心）。

    参考图来自 `training/assets/reference/`（用于标定核对与回放验证）。
    """
    out_dir = TRAINING_DIR / "runs/previews"
    out_dir.mkdir(parents=True, exist_ok=True)

    real_tiles = []
    for _name, fname, (cx256, cy256), _angle, _cents in scale_spec.REFERENCE_LIT_SPECS:
        p = REFERENCE_DIR / fname
        if not p.exists():
            real_tiles = []
            break
        im256 = tf.image.resize(geo.orient_raw_1600x1200(p), [256, 192], method="area").numpy()[:, :, 0]
        t = tf.constant([[1.0, 0.0, cx256 - 0.5 - 31.5, 0.0, 1.0, cy256 - 0.5 - 31.5, 0.0, 0.0]], dtype=tf.float32)
        crop = tf.raw_ops.ImageProjectiveTransformV3(
            images=im256[None, ..., None].astype(np.float32), transforms=t,
            output_shape=tf.constant([64, 64], tf.int32), fill_value=0.0, interpolation="BILINEAR", fill_mode="NEAREST"
        )[0, :, :, 0].numpy()
        crop[31:33, 0:11] = 255; crop[31:33, 53:64] = 255
        crop[0:11, 31:33] = 255; crop[53:64, 31:33] = 255
        real_tiles.append(np.pad(np.clip(crop, 0, 255).astype(np.uint8), 2, constant_values=200))

    tf.keras.utils.set_random_seed(17)
    syn_bright, syn_dark = [], []
    for im_tf, tgt_tf in tf.data.Dataset.range(160).map(synth_fn):
        tgt = tgt_tf.numpy()
        if tgt[..., 1].max() < 0.5:
            continue
        py, px = np.unravel_index(int(np.argmax(tgt[..., 1])), (64, 48))
        cy = (py + 0.5 + tgt[py, px, 2]) * 4.0
        cx = (px + 0.5 + tgt[py, px, 3]) * 4.0
        sc = 1.0 + tgt[py, px, 4]
        ang = math.degrees(math.atan2(tgt[py, px, 5], tgt[py, px, 6]))
        if abs(ang) > 14.0 or abs(sc - 1.0) > 0.16:
            continue
        im = im_tf[:, :, 0].numpy()
        t = tf.constant([[1.0, 0.0, cx - 0.5 - 31.5, 0.0, 1.0, cy - 0.5 - 31.5, 0.0, 0.0]], dtype=tf.float32)
        crop = tf.raw_ops.ImageProjectiveTransformV3(
            images=im[None, ..., None].astype(np.float32), transforms=t,
            output_shape=tf.constant([64, 64], tf.int32), fill_value=0.0, interpolation="BILINEAR", fill_mode="NEAREST"
        )[0, :, :, 0].numpy()
        is_dk = crop.mean() < 35.0
        if is_dk and len(syn_dark) < 1:
            print(f"PREVIEW SYNTH DARK   : ang={ang:+5.1f}° sc={sc:.2f}x bg={crop[:15,:].mean():.1f} led_pk={crop[26:38,24:40].max():.1f}")
            crop[31:33, 0:11] = 255; crop[31:33, 53:64] = 255
            crop[0:11, 31:33] = 255; crop[53:64, 31:33] = 255
            syn_dark.append(np.pad(np.clip(crop, 0, 255).astype(np.uint8), 2, constant_values=240))
        elif (not is_dk) and len(syn_bright) < 2:
            print(f"PREVIEW SYNTH BRIGHT : ang={ang:+5.1f}° sc={sc:.2f}x bg={crop[:15,:].mean():.1f} led_pk={crop[26:38,24:40].max():.1f}")
            crop[31:33, 0:11] = 255; crop[31:33, 53:64] = 255
            crop[0:11, 31:33] = 255; crop[53:64, 31:33] = 255
            syn_bright.append(np.pad(np.clip(crop, 0, 255).astype(np.uint8), 2, constant_values=240))
        if len(syn_dark) >= 1 and len(syn_bright) >= 2:
            break

    # 按 [亮室, 暗室, 亮室] 与 REFERENCE_LIT_SPECS 一一对应排列
    syn_row = [syn_bright[0], syn_dark[0], syn_bright[1]]
    if real_tiles:
        grid = np.concatenate([np.concatenate(real_tiles, axis=1), np.concatenate(syn_row, axis=1)], axis=0)
        p_out = out_dir / "locator_real_vs_synth.png"
        label = "side-by-side preview (Row1=REAL reference, Row2=SYNTH)"
    else:
        grid = np.concatenate(syn_row, axis=1)
        p_out = out_dir / "locator_synth_preview.png"
        label = "synthetic preview"
    up = tf.image.resize(grid[None, ..., None], [grid.shape[0] * 3, grid.shape[1] * 3], method="nearest")[0]
    tf.io.write_file(str(p_out), tf.image.encode_png(tf.cast(up, tf.uint8)))
    print(f"✅ Saved {label}: {p_out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--skip-preview", action="store_true")
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    templates_bank, _, kg_bank, digit_seg_lut = scale_spec.build_locator_7seg_banks()
    bgs_np, clean_g_np, feet_g_np = load_clean_backgrounds_and_glass()
    synth_fn = build_locator_generator(
        bgs_np, clean_g_np, feet_g_np, templates_bank, kg_bank, digit_seg_lut
    )
    if not args.skip_preview:
        save_real_vs_synth_preview(synth_fn)
    if args.preview_only:
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_ds = tf.data.Dataset.range(110 * 32).map(synth_fn, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.range(24 * 32).map(synth_fn, num_parallel_calls=tf.data.AUTOTUNE).batch(32).cache().prefetch(tf.data.AUTOTUNE)

    model = build_locator()
    print(f"Locator params: {model.count_params():,}")
    best_path = OUT_DIR / "locator_best.keras"
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=3e-3), loss=locator_loss)
    cbs = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-4, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=11, restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_loss", save_best_only=True),
    ]
    t0 = time.perf_counter()
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=cbs, verbose=2)
    print(f"Locator trained in {time.perf_counter() - t0:.1f}s")

    best = keras.models.load_model(best_path)
    split_model = keras.Model(
        inputs=best.input,
        outputs={"hm": best.get_layer("hm_out").output, "pose": best.get_layer("pose_out").output},
        name="scale_locator_split",
    )
    cal_imgs = [x.numpy() for x, _ in val_ds.unbatch().take(320)]
    def rep_ds():
        for im in cal_imgs:
            yield [im[None, ...].astype(np.float32)]

    saved_dir = OUT_DIR / "savedmodel_split"
    tflite_path = OUT_DIR / "locator_int8.tflite"
    split_model.export(str(saved_dir))
    conv = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_ds
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    b = conv.convert()
    tflite_path.write_bytes(b)
    print(f"✅ Exported Split-Head Locator INT8: {tflite_path} ({len(b)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
