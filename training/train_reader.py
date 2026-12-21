"""高清拉正读数网络训练与 INT8 导出脚本（GPU 内联批量在线合成）。

专为 1600×1200 原图经定位网络拉正裁切后的 48×96 高清灰度小图设计：
1. 像素级实测对齐 1600×1200 拉正字号（4 位数字宽 ~52~55 px、高 ~23 px），
   使用 4x 超采样几何七段模板在 48×96 生成 3 档零串光笔段（细/中/粗 + 小数点 + kg 单位点）；
2. 背景底图全部裁自 1600×1200 熄屏空秤照片（不混入真实亮屏参考图），保留真实顶边与钢化玻璃纹理；
3. 覆盖实拍常见光照与退化分布：
   - 暗室正常曝光（bg=5~35, delta=110~190）
   - 暗室高增益过曝白光晕（~18% 概率：raw peak=265~460 截断到 255 + 强光晕）
   - 亮室低对比度 + 轻微斜拍失焦（bg=60~155, delta=48~115）
   - 脚影 / 局部反光斑 / 空间亮度渐变 / 3 位数（18%）与 4 位数 / 熄屏与纯杂物负样本（12%）；
4. 几何扰动覆盖定位网络的残余误差（±10° 旋转 + ±11px x / ±7.5px y 平移 + 缩放 + 斜切 + 轻微透视）；
5. 训练时在 `train_step()` 内直接于 GPU 显存合成 batch，避免 CPU 数据加载瓶颈。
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
OUT_DIR_DEFAULT = TRAINING_DIR / "runs/reader"
PREVIEW_DIR = TRAINING_DIR / "runs/previews"

ROI_H, ROI_W = scale_spec.ROI_H, scale_spec.ROI_W
PAD_H, PAD_W = 96, 160
SS = scale_spec.SUPERSAMPLE

SEG_NAMES = scale_spec.SEG_NAMES
DIGITS_SEG = scale_spec.DIGITS_SEG
DIGIT_SEG_LUT = scale_spec.DIGIT_SEG_LUT

HEAD_CLASSES = {
    "readable": 2,
    "tens": 11,
    "ones": 10,
    "tenths": 10,
    "hundredths": 10,
}
HEAD_NAMES = tuple(HEAD_CLASSES.keys())
TENS_BLANK_ID = 10
INVALID_READABLE_WEIGHT = 4.0


def _make_gaussian_kernel(size: int, sigma: float) -> tf.Tensor:
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    k /= k.sum()
    return tf.constant(k[:, :, None, None], dtype=tf.float32)


_K_PSF = _make_gaussian_kernel(3, 0.78)
_K_BLOOM_SMALL = _make_gaussian_kernel(5, 1.35)
_K_BLOOM_WIDE = _make_gaussian_kernel(13, 3.8)
_K_DEFOCUS_1 = _make_gaussian_kernel(5, 1.05)
_K_DEFOCUS_2 = _make_gaussian_kernel(7, 1.55)

_PY_NP, _PX_NP = np.mgrid[0:PAD_H, 0:PAD_W].astype(np.float32)
_PX = tf.constant((_PX_NP / float(PAD_W))[None, :, :, None], dtype=tf.float32)
_PY = tf.constant((_PY_NP / float(PAD_H))[None, :, :, None], dtype=tf.float32)


build_hd_7seg_banks = scale_spec.build_reader_7seg_banks


def load_real_raw1600_bg_patches() -> tuple[np.ndarray, np.ndarray]:
    """直接从 1600×1200 熄屏空秤图裁切 (96×160) 空玻璃底图与杂物负样本块（不混入亮屏参考图）。"""
    glass_patches = []
    clutter_patches = []

    def crop_pad(full_hw1: np.ndarray, cx: int, cy: int) -> np.ndarray:
        pad = np.pad(full_hw1, ((PAD_H, PAD_H), (PAD_W, PAD_W), (0, 0)), mode="edge")
        y0 = cy + PAD_H - PAD_H // 2
        x0 = cx + PAD_W - PAD_W // 2
        return pad[y0 : y0 + PAD_H, x0 : x0 + PAD_W, :].astype(np.float32)

    for fname, (cx, cy), take_clutter in scale_spec.READER_BG_SPECS:
        raw = geo.orient_raw_1600x1200(BACKGROUNDS_DIR / fname)
        glass_patches.append(crop_pad(raw, cx, cy))
        if take_clutter:
            for rx, ry in [(860, 840), (540, 1120), (220, 310), (750, 500), (380, 180)]:
                clutter_patches.append(crop_pad(raw, rx, ry))

    # 老画质 1024x768 空图按 1.5625x 等比放大到 1600x1200，保证向后兼容
    old_1024 = tf.io.decode_jpeg(tf.io.read_file(str(BACKGROUNDS_DIR / scale_spec.LEGACY_BG_NAME)), channels=1)
    old_1600 = tf.image.resize(old_1024, [geo.RAW_H, geo.RAW_W], method="bilinear").numpy()
    glass_patches.append(crop_pad(old_1600, int(round(112 * 1.5625)), int(round(467 * 1.5625))))
    clutter_patches.append(crop_pad(old_1600, 650, 780))

    return np.stack(glass_patches, axis=0), np.stack(clutter_patches, axis=0)


def make_batch_homography(
    ocx: float,
    ocy: float,
    scx: tf.Tensor,
    scy: tf.Tensor,
    angle_rad: tf.Tensor,
    scale_x: tf.Tensor,
    scale_y: tf.Tensor,
    shear_x: tf.Tensor,
    kx: tf.Tensor,
    ky: tf.Tensor,
) -> tf.Tensor:
    cos_a = tf.cos(angle_rad)
    sin_a = tf.sin(angle_rad)
    inv_sx = 1.0 / scale_x
    inv_sy = 1.0 / scale_y

    r00 = cos_a * inv_sx
    r01 = sin_a * inv_sx
    r10 = -sin_a * inv_sy
    r11 = cos_a * inv_sy

    m00 = r00 + shear_x * r10
    m01 = r01 + shear_x * r11
    m10 = r10
    m11 = r11

    D = 1.0 - kx * ocx - ky * ocy
    c0 = kx / D
    c1 = ky / D
    a0 = (m00 + scx * kx) / D
    a1 = (m01 + scx * ky) / D
    a2 = scx - (m00 * ocx + m01 * ocy) / D
    b0 = (m10 + scy * kx) / D
    b1 = (m11 + scy * ky) / D
    b2 = scy - (m10 * ocx + m11 * ocy) / D
    return tf.stack([a0, a1, a2, b0, b1, b2, c0, c1], axis=1)


def make_gpu_batch_synthesizer(
    glass_np: np.ndarray,
    clutter_np: np.ndarray,
    templates_bank_np: np.ndarray,
    dp_bank_np: np.ndarray,
    kg_bank_np: np.ndarray,
    batch_size: int,
):
    """纯 TensorFlow 批量合成器：可直接放进 GPU train_step() 内联运行，零 CPU 瓶颈！"""
    glass_tf = tf.constant(glass_np, dtype=tf.float32)
    clutter_tf = tf.constant(clutter_np, dtype=tf.float32)
    n_banks = templates_bank_np.shape[0]
    tpl_banks = tf.constant(templates_bank_np.reshape(n_banks, 28, ROI_H, ROI_W), dtype=tf.float32)
    dp_banks = tf.constant(dp_bank_np, dtype=tf.float32)
    kg_banks = tf.constant(kg_bank_np, dtype=tf.float32)
    lut_tf = tf.constant(DIGIT_SEG_LUT, dtype=tf.float32)

    n_g = glass_np.shape[0]
    n_c = clutter_np.shape[0]

    def synth_batch():
        B = batch_size

        # 1. 均衡标签（12% 不可读，88% 可读；其中 18% 为 3 位数如 4.00）
        readable = tf.cast(tf.random.uniform([B]) >= 0.12, tf.int32)
        is_3digit = tf.random.uniform([B]) < 0.18
        tens_raw = tf.where(
            is_3digit,
            tf.fill([B], TENS_BLANK_ID),
            tf.random.uniform([B], 0, 10, dtype=tf.int32),
        )
        ones_raw = tf.random.uniform([B], 0, 10, dtype=tf.int32)
        tenths_raw = tf.random.uniform([B], 0, 10, dtype=tf.int32)
        hundredths_raw = tf.random.uniform([B], 0, 10, dtype=tf.int32)

        tens = tf.where(readable == 1, tens_raw, tf.zeros([B], dtype=tf.int32))
        ones = tf.where(readable == 1, ones_raw, tf.zeros([B], dtype=tf.int32))
        tenths = tf.where(readable == 1, tenths_raw, tf.zeros([B], dtype=tf.int32))
        hundredths = tf.where(readable == 1, hundredths_raw, tf.zeros([B], dtype=tf.int32))
        is_read_f = tf.reshape(tf.cast(readable, tf.float32), [B, 1, 1, 1])

        # 2. 48x96 高清七段渲染（每张图独立在细/中/粗三档间混合，或随机选档）
        bank_idx = tf.random.uniform((), 0, n_banks, dtype=tf.int32)
        tpl_cur = tpl_banks[bank_idx]
        dp_cur = dp_banks[bank_idx][None, :, :, None]
        kg_cur = kg_banks[bank_idx][None, :, :, None]

        digits_b4 = tf.stack([tens, ones, tenths, hundredths], axis=1)
        seg_mask = tf.reshape(tf.gather(lut_tf, digits_b4), [B, 28])
        seg_jit = tf.random.uniform([B, 28], 0.78, 1.18)
        seg_w = (seg_mask * seg_jit)[:, :, None, None]

        led_48 = tf.reduce_max(seg_w * tpl_cur[None, ...], axis=1)[..., None] * is_read_f

        dp_on = tf.cast(tf.random.uniform([B, 1, 1, 1]) < 0.45, tf.float32) * is_read_f
        led_48 = tf.maximum(led_48, dp_on * tf.random.uniform([B, 1, 1, 1], 0.12, 0.65) * dp_cur)
        kg_on = tf.cast(tf.random.uniform([B, 1, 1, 1]) < 0.85, tf.float32) * is_read_f
        led_48 = tf.maximum(led_48, kg_on * tf.random.uniform([B, 1, 1, 1], 0.30, 1.10) * kg_cur)

        # 三模式曝光分布：42% 暗室正常 / 18% 暗室高增益过曝白光晕 / 40% 亮光低对比
        mode_u = tf.random.uniform([B, 1, 1, 1])
        is_dark_norm = mode_u < 0.42
        is_overexp = (mode_u >= 0.42) & (mode_u < 0.60)
        is_bright = mode_u >= 0.60

        # 模拟镜头成像的轻微高斯模糊（PSF）+ 钢化玻璃漫反射光晕（过曝帧更强光晕）
        led_psf = tf.nn.conv2d(led_48, _K_PSF, strides=1, padding="SAME")
        led_soft = tf.nn.conv2d(led_psf, _K_BLOOM_SMALL, strides=1, padding="SAME")
        led_halo = tf.nn.conv2d(led_psf, _K_BLOOM_WIDE, strides=1, padding="SAME")

        w_soft = tf.where(
            is_overexp,
            tf.random.uniform([B, 1, 1, 1], 0.35, 0.75),
            tf.random.uniform([B, 1, 1, 1], 0.08, 0.42),
        )
        w_halo = tf.where(
            is_overexp,
            tf.random.uniform([B, 1, 1, 1], 0.25, 0.55),
            tf.random.uniform([B, 1, 1, 1], 0.06, 0.26),
        )
        led_48 = (1.0 - w_soft) * led_psf + w_soft * led_soft + w_halo * led_halo

        # 贴回 96x160 留白画布中心 [24:72, 32:128]
        led = tf.pad(led_48, [[0, 0], [24, 24], [32, 32], [0, 0]])

        mod_x = tf.random.uniform([B, 1, 1, 1], -0.20, 0.20)
        mod_y = tf.random.uniform([B, 1, 1, 1], -0.20, 0.20)
        led = led * tf.clip_by_value(1.0 + mod_x * (_PX - 0.5) * 3.0 + mod_y * (_PY - 0.5) * 3.0, 0.72, 1.28)

        # 3. 真实 1600×1200 空玻璃 / 杂物背景
        g_idx = tf.random.uniform([B], 0, n_g, dtype=tf.int32)
        c_idx = tf.random.uniform([B], 0, n_c, dtype=tf.int32)
        bg_glass = tf.gather(glass_tf, g_idx)
        bg_clut = tf.gather(clutter_tf, c_idx)
        use_clutter = tf.logical_and(tf.equal(readable, 0), tf.random.uniform([B]) < 0.50)
        bg = tf.where(tf.reshape(use_clutter, [B, 1, 1, 1]), bg_clut, bg_glass)

        flip_bg = tf.reshape(tf.random.uniform([B]) < 0.50, [B, 1, 1, 1])
        bg = tf.where(flip_bg, tf.reverse(bg, axis=[2]), bg)

        bg_m0 = tf.maximum(tf.reduce_mean(bg, axis=[1, 2, 3], keepdims=True), 6.0)
        bg_target = tf.where(
            is_bright,
            tf.random.uniform([B, 1, 1, 1], 55.0, 155.0),
            tf.where(
                is_overexp,
                tf.random.uniform([B, 1, 1, 1], 18.0, 75.0),
                tf.random.uniform([B, 1, 1, 1], 4.0, 38.0),
            ),
        )
        bg = tf.clip_by_value(bg * (bg_target / bg_m0) + tf.random.uniform([B, 1, 1, 1], -6.0, 8.0), 0.0, 255.0)

        # 光照渐变 + 局部脚影遮挡 + 随机玻璃反光斑
        gx = tf.random.uniform([B, 1, 1, 1], -0.38, 0.38)
        gy = tf.random.uniform([B, 1, 1, 1], -0.32, 0.28)
        shade = 1.0 + gx * (_PX - 0.5) + gy * (_PY - 0.5)
        occ_on = tf.cast(tf.random.uniform([B, 1, 1, 1]) < 0.68, tf.float32)
        l_cx = tf.random.uniform([B, 1, 1, 1], 0.12, 0.35)
        r_cx = tf.random.uniform([B, 1, 1, 1], 0.65, 0.88)
        f_cy = tf.random.uniform([B, 1, 1, 1], 0.65, 0.92)
        l_drop = tf.random.uniform([B, 1, 1, 1], 0.0, 0.50) * tf.exp(-(((_PX - l_cx) / 0.18) ** 2 + ((_PY - f_cy) / 0.26) ** 2))
        r_drop = tf.random.uniform([B, 1, 1, 1], 0.0, 0.50) * tf.exp(-(((_PX - r_cx) / 0.18) ** 2 + ((_PY - f_cy) / 0.26) ** 2))
        bg = bg * tf.clip_by_value(shade - occ_on * (l_drop + r_drop), 0.28, 1.32)

        gl_on = tf.cast(tf.random.uniform([B, 1, 1, 1]) < 0.30, tf.float32)
        gl_cx = tf.random.uniform([B, 1, 1, 1], 0.15, 0.85)
        gl_cy = tf.random.uniform([B, 1, 1, 1], 0.18, 0.85)
        gl_rad = tf.random.uniform([B, 1, 1, 1], 0.08, 0.22)
        gl_amp = tf.where(
            is_read_f > 0.5,
            tf.random.uniform([B, 1, 1, 1], 10.0, 52.0),
            tf.random.uniform([B, 1, 1, 1], 30.0, 125.0),
        ) * gl_on
        bg = bg + gl_amp * tf.exp(-(((_PX - gl_cx) / gl_rad) ** 2 + ((_PY - gl_cy) / gl_rad) ** 2))

        # LED 叠加（暗室正常 / 过曝白光晕 / 亮光低对比度）
        led_pk0 = tf.reduce_max(led, axis=[1, 2, 3], keepdims=True)
        bg_mean = tf.reduce_mean(bg, axis=[1, 2, 3], keepdims=True)
        target_delta = tf.where(
            is_overexp,
            tf.random.uniform([B, 1, 1, 1], 255.0, 460.0),
            tf.where(
                is_dark_norm,
                tf.random.uniform([B, 1, 1, 1], 95.0, 200.0),
                tf.random.uniform([B, 1, 1, 1], 48.0, tf.maximum(95.0, 235.0 - bg_mean + 20.0)),
            ),
        )
        led = tf.where(led_pk0 > 1e-4, led * (target_delta / (led_pk0 + 1e-5)), led)
        combined = tf.clip_by_value(bg + led, 0.0, 255.0)

        # 4. 覆盖定位网络残余误差的 8 自由度几何增强（留出充足安全裕量）
        dx = tf.random.uniform([B], -11.0, 11.0)
        dy = tf.random.uniform([B], -7.0, 7.0)
        angle = tf.random.uniform([B], -10.5, 10.5) * (math.pi / 180.0)
        scale_x = tf.random.uniform([B], 0.85, 1.15)
        scale_y = scale_x * tf.random.uniform([B], 0.91, 1.09)
        shear_x = tf.random.uniform([B], -0.05, 0.05)
        kx = tf.random.uniform([B], -0.0020, 0.0020)
        ky = tf.random.uniform([B], -0.0030, 0.0030)

        ocx = (ROI_W - 1.0) * 0.5
        ocy = (ROI_H - 1.0) * 0.5
        scx = (PAD_W - 1.0) * 0.5 + dx
        scy = (PAD_H - 1.0) * 0.5 + dy

        transforms = make_batch_homography(ocx, ocy, scx, scy, angle, scale_x, scale_y, shear_x, kx, ky)
        crops = tf.raw_ops.ImageProjectiveTransformV3(
            images=combined,
            transforms=transforms,
            output_shape=tf.constant([ROI_H, ROI_W], dtype=tf.int32),
            fill_value=0.0,
            interpolation="BILINEAR",
            fill_mode="NEAREST",
        )

        # 5. 两档失焦/斜拍模糊 + 传感器噪声
        defoc_u = tf.random.uniform([B, 1, 1, 1])
        defoc1 = tf.nn.conv2d(crops, _K_DEFOCUS_1, strides=1, padding="SAME")
        defoc2 = tf.nn.conv2d(crops, _K_DEFOCUS_2, strides=1, padding="SAME")
        crops = tf.where(
            defoc_u < 0.28,
            0.45 * crops + 0.55 * defoc1,
            tf.where(defoc_u < 0.48, 0.25 * crops + 0.75 * defoc2, crops),
        )

        noise_std = tf.random.uniform([B, 1, 1, 1], 0.8, 7.5)
        crops = tf.clip_by_value(crops + tf.random.normal(tf.shape(crops)) * noise_std, 0.0, 255.0)

        labels = {
            "readable": readable,
            "tens": tens,
            "ones": ones,
            "tenths": tenths,
            "hundredths": hundredths,
        }
        dw = tf.cast(readable, tf.float32)
        rw = tf.where(readable == 1, tf.ones([B], tf.float32), tf.fill([B], INVALID_READABLE_WEIGHT))
        weights = {
            "readable": rw,
            "tens": dw,
            "ones": dw,
            "tenths": dw,
            "hundredths": dw,
        }
        return tf.ensure_shape(crops, [B, ROI_H, ROI_W, 1]), labels, weights

    return synth_batch


def build_reader() -> keras.Model:
    """纯标准端到端 CNN（24 列水平高分辨率，~265 KB INT8，全 TFLite Micro INT8 原生算子）。"""
    image = keras.Input(shape=(ROI_H, ROI_W, 1), name="image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(image)

    x = layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False, name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)

    x = layers.SeparableConv2D(24, 3, strides=1, padding="same", use_bias=False, name="sep_0")(x)
    x = layers.BatchNormalization(name="sep_0_bn")(x)
    x = layers.ReLU(name="sep_0_relu")(x)

    x = layers.SeparableConv2D(36, 3, strides=2, padding="same", use_bias=False, name="sep_1")(x)
    x = layers.BatchNormalization(name="sep_1_bn")(x)
    x = layers.ReLU(name="sep_1_relu")(x)

    x = layers.SeparableConv2D(48, 3, strides=1, padding="same", use_bias=False, name="sep_2")(x)
    x = layers.BatchNormalization(name="sep_2_bn")(x)
    x = layers.ReLU(name="sep_2_relu")(x)

    x = layers.SeparableConv2D(64, 3, strides=1, padding="same", use_bias=False, name="sep_3")(x)
    x = layers.BatchNormalization(name="sep_3_bn")(x)
    x = layers.ReLU(name="sep_3_relu")(x)

    x = layers.MaxPooling2D(pool_size=(2, 1), strides=(2, 1), name="vpool_4")(x)
    x = layers.SeparableConv2D(64, 3, strides=1, padding="same", use_bias=False, name="sep_4")(x)
    x = layers.BatchNormalization(name="sep_4_bn")(x)
    x = layers.ReLU(name="sep_4_relu")(x)

    x = layers.Conv2D(20, 3, strides=(2, 1), padding="same", use_bias=False, name="spatial_proj")(x)
    x = layers.BatchNormalization(name="spatial_proj_bn")(x)
    x = layers.ReLU(name="spatial_proj_relu")(x)

    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(160, use_bias=False, name="shared_dense")(x)
    x = layers.BatchNormalization(name="shared_bn")(x)
    shared = layers.ReLU(name="shared_relu")(x)
    shared = layers.Dropout(0.10, name="shared_dropout")(shared)

    outputs = {
        "readable":   layers.Dense(2,  name="readable")(shared),
        "tens":       layers.Dense(11, name="tens")(shared),
        "ones":       layers.Dense(10, name="ones")(shared),
        "tenths":     layers.Dense(10, name="tenths")(shared),
        "hundredths": layers.Dense(10, name="hundredths")(shared),
    }
    return keras.Model(inputs=image, outputs=outputs, name="scale_reader")


class GPUOnlineSynthTrainer(keras.Model):
    """薄包装训练器：在 train_step() 里直接在 GPU 显存合成 batch，彻底零 CPU 瓶颈！
    推理/保存只导出纯净标准的 Functional `self.core` 模型。
    """

    def __init__(self, core_model: keras.Model, synth_batch_fn):
        super().__init__()
        self.core = core_model
        self.synth_batch_fn = synth_batch_fn
        self.loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")
        self.loss_weights_map = {"readable": 1.2, "tens": 1.0, "ones": 1.0, "tenths": 1.0, "hundredths": 1.0}
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.exact_tracker = keras.metrics.Mean(name="exact_acc")

    @property
    def metrics(self):
        return [self.loss_tracker, self.exact_tracker]

    def _compute_loss_and_exact(self, preds, labels, weights):
        total = tf.constant(0.0, dtype=tf.float32)
        for h in HEAD_NAMES:
            per_ex = self.loss_fn(labels[h], preds[h]) * weights[h]
            denom = tf.maximum(tf.reduce_sum(weights[h]), 1.0)
            total = total + self.loss_weights_map[h] * (tf.reduce_sum(per_ex) / denom)

        pr = tf.argmax(preds["readable"], axis=-1, output_type=tf.int32)
        tr = labels["readable"]
        all4 = tf.ones_like(tr, dtype=tf.bool)
        for h in ("tens", "ones", "tenths", "hundredths"):
            all4 = tf.logical_and(all4, tf.equal(tf.argmax(preds[h], axis=-1, output_type=tf.int32), labels[h]))
        exact = tf.where(tf.equal(tr, 1), tf.logical_and(tf.equal(pr, 1), all4), tf.equal(pr, 0))
        return total, tf.reduce_mean(tf.cast(exact, tf.float32))

    def train_step(self, _dummy):
        x, y, w = self.synth_batch_fn()
        with tf.GradientTape() as tape:
            preds = self.core(x, training=True)
            loss, exact = self._compute_loss_and_exact(preds, y, w)
        grads = tape.gradient(loss, self.core.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.core.trainable_variables))
        self.loss_tracker.update_state(loss)
        self.exact_tracker.update_state(exact)
        return {"loss": self.loss_tracker.result(), "exact_acc": self.exact_tracker.result()}

    def test_step(self, data):
        x, y, w = data
        preds = self.core(x, training=False)
        loss, exact = self._compute_loss_and_exact(preds, y, w)
        self.loss_tracker.update_state(loss)
        self.exact_tracker.update_state(exact)
        return {"loss": self.loss_tracker.result(), "exact_acc": self.exact_tracker.result()}


class SaveBestCoreCallback(keras.callbacks.Callback):
    def __init__(self, core_model: keras.Model, best_path: Path):
        super().__init__()
        self.core_model = core_model
        self.best_path = best_path
        self.best_val_loss = float("inf")

    def on_epoch_end(self, epoch, logs=None):
        vl = float((logs or {}).get("val_loss", float("inf")))
        if vl < self.best_val_loss:
            self.best_val_loss = vl
            self.core_model.save(str(self.best_path))


def generate_preview_image(synth_batch_fn, out_path: Path):
    """生成‘第 1 行真实拉正小图 vs 第 2 行合成训练小图’48x96 并排对照图。"""
    real_tiles = []
    for _name, fname, (cx256, cy256), angle_deg, _cents in scale_spec.REFERENCE_LIT_SPECS:
        p = REFERENCE_DIR / fname
        if not p.exists():
            real_tiles = []
            break
        raw = geo.orient_raw_1600x1200(p)
        crop = geo.rectify_crop_from_raw_1600(
            raw, cx256 * (geo.RAW_W / geo.LOC_W), cy256 * (geo.RAW_H / geo.LOC_H), 1.08, angle_deg
        )
        real_tiles.append(np.pad(crop, ((2, 2), (2, 2), (0, 0)), constant_values=200))

    crops, labels, _ = synth_batch_fn()
    syn_bright, syn_dark = [], []
    captions = []
    for i in range(int(crops.shape[0])):
        if int(labels["readable"][i]) != 1:
            continue
        arr = tf.cast(tf.round(crops[i]), tf.uint8).numpy()
        tile = np.pad(arr, ((2, 2), (2, 2), (0, 0)), constant_values=240)
        lbl = {k: int(v[i]) for k, v in labels.items()}
        if arr.mean() < 45.0 and len(syn_dark) < 1:
            syn_dark.append((tile, lbl))
        elif arr.mean() >= 65.0 and len(syn_bright) < 2:
            syn_bright.append((tile, lbl))
        if len(syn_dark) >= 1 and len(syn_bright) >= 2:
            break

    syn_pair = [syn_bright[0], syn_dark[0], syn_bright[1]]
    syn_row = np.concatenate([t for t, _ in syn_pair], axis=1)
    captions = [lbl for _, lbl in syn_pair]
    print("Synthetic preview labels:", captions)

    if real_tiles:
        grid = np.concatenate([np.concatenate(real_tiles, axis=1), syn_row], axis=0)
        kind = "real-vs-synth preview (Row1=REAL rectified, Row2=SYNTH)"
    else:
        grid = syn_row
        kind = "synthetic preview"
    up = tf.image.resize(grid[None, ...], [grid.shape[0] * 3, grid.shape[1] * 3], method="nearest")[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tf.io.write_file(str(out_path), tf.image.encode_png(tf.cast(up, tf.uint8)))
    print(f"✅ Saved Reader {kind}: {out_path}")


def export_int8(best_model: keras.Model, val_batches: list, out_dir: Path):
    saved_dir = out_dir / "savedmodel"
    tflite_path = out_dir / "reader_int8.tflite"
    best_model.export(str(saved_dir))

    cal_imgs = []
    for bx, _, _ in val_batches:
        arr = bx.numpy()
        for i in range(arr.shape[0]):
            cal_imgs.append(arr[i])
            if len(cal_imgs) >= 320:
                break
        if len(cal_imgs) >= 320:
            break

    def rep_ds():
        for im in cal_imgs:
            yield [im[None, ...].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_ds
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    b = conv.convert()
    tflite_path.write_bytes(b)
    print(f"✅ Exported Reader INT8: {tflite_path} ({len(b) / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--steps-per-epoch", type=int, default=350)
    parser.add_argument("--val-steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    t_banks, dp_banks, kg_banks = build_hd_7seg_banks()
    glass_np, clutter_np = load_real_raw1600_bg_patches()
    print(f"Loaded {len(glass_np)} 1600x1200 empty glass patches & {len(clutter_np)} clutter patches; HD 7-seg banks ready.")

    synth_batch = make_gpu_batch_synthesizer(
        glass_np, clutter_np, t_banks, dp_banks, kg_banks, batch_size=args.batch_size
    )

    if args.preview_only:
        generate_preview_image(synth_batch, PREVIEW_DIR / "reader_real_vs_synth.png")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 固定合成验证集（一次性生成 ~2,048 张缓存在内存里，确保各 epoch 公平对比）
    @tf.function
    def synth_one_val():
        return synth_batch()

    val_batches = [synth_one_val() for _ in range(args.val_steps)]
    val_ds = tf.data.Dataset.from_generator(
        lambda: iter(val_batches),
        output_signature=(
            tf.TensorSpec([args.batch_size, ROI_H, ROI_W, 1], tf.float32),
            {h: tf.TensorSpec([args.batch_size], tf.int32) for h in HEAD_NAMES},
            {h: tf.TensorSpec([args.batch_size], tf.float32) for h in HEAD_NAMES},
        ),
    )

    # 训练数据集仅传标量索引，实际 64 张合成在 GPU train_step() 内完成（零 CPU 瓶颈！）
    dummy_train_ds = tf.data.Dataset.range(args.steps_per_epoch)

    core_model = build_reader()
    print(f"Reader params: {core_model.count_params():,}")

    trainer = GPUOnlineSynthTrainer(core_model, synth_batch)
    trainer.compile(optimizer=keras.optimizers.Adam(learning_rate=args.lr), jit_compile=False)

    best_path = args.out_dir / "reader_best.keras"
    callbacks = [
        SaveBestCoreCallback(core_model, best_path),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, verbose=1),
    ]

    t0 = time.perf_counter()
    trainer.fit(dummy_train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=2)
    print(f"\n✅ Reader finished in {time.perf_counter() - t0:.1f}s ({(time.perf_counter() - t0)/60:.1f} min)")

    best_model = keras.models.load_model(str(best_path), compile=False)
    v_ok = v_total = 0
    for bx, by, _ in val_batches:
        vp = best_model(bx, training=False)
        pr = np.argmax(vp["readable"].numpy(), axis=-1)
        tr = by["readable"].numpy()
        valid_m = tr == 1
        all4 = np.ones_like(valid_m, dtype=bool)
        for h in ("tens", "ones", "tenths", "hundredths"):
            all4 &= np.argmax(vp[h].numpy(), axis=-1) == by[h].numpy()
        e2e = np.where(valid_m, (pr == 1) & all4, pr == 0)
        v_ok += int(e2e.sum())
        v_total += len(e2e)
    print(f"固定合成验证集 ({v_total} 张) 整条完全正确率: {v_ok}/{v_total} ({v_ok / v_total * 100:.2f}%)")

    export_int8(best_model, val_batches, args.out_dir)


if __name__ == "__main__":
    main()
