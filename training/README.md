# 训练、标定与模型转换

安装 [requirements.txt](requirements.txt) 后，即可运行桌面推理测试脚本、自检图生成、转置卷积改写以及两个模型的完整重训。重新导出改写后的定位模型时，建议先输出到临时路径并对比哈希与推理结果。

```bash
python training/replay.py training/assets/reference/lit_dark.jpg --expected-cents 4755
python training/make_fixtures.py /tmp/scale-fixtures
python training/optimize_locator.py models/locator_int8.tflite /tmp/scale-locator-espnn.tflite
```

## 目录与数据分工

训练数据不提前保存为静态图库，而是结合电子秤几何参数与少量空秤背景图在线动态合成：

| 资源 | 路径 | 作用 |
|---|---|---|
| 屏幕几何参数与七段数字渲染 | [scale_spec.py](scale_spec.py) | 记录玻璃高度、顶边到 LED 中心的 `11.1%` 比例、七段字体尺寸与背景图坐标，实时以 4× 超采样生成清晰笔段模板 |
| 图像转正、仿射裁切与姿态解码 | [geometry.py](geometry.py) | 提供相机转正、单应性旋转裁切、热力图监督与推理后处理 |
| 3 张真实亮屏参考图 | [assets/reference/](assets/reference/) | 不同光照与倾角下的真实亮屏照，读数分别为 `16.05`、`47.55`、`34.45 kg`，用于测量屏幕与字体尺寸、`--preview-only` 视觉对照和 `replay.py` 推理测试，不作为训练样本 |
| 6 张熄屏空秤背景图 | [assets/backgrounds/](assets/backgrounds/) | 空玻璃、房间背景与含踩秤脚影的背景图，用作两个模型在线合成样本的背景 |
| 训练产物 | `runs/` | 训练过程保存的 Keras 权重、量化模型与对照预览图，已被 `.gitignore` 忽略 |

### 为什么用几何公式绘制笔段，而不是从实拍照片里抠笔段？

早期方案曾尝试从多张亮屏实拍中抠出 4 位 × 7 段共 28 根真实笔段来拼合数字。但实拍下相邻笔段间距极窄，单根笔段本身已经带有镜头和玻璃造成的光晕扩散；把多根自带光晕的实拍笔段重新拼成新数字时，边缘光晕反复叠加，容易造成 `6 / 8 / 0 / 5` 粘连误认。

最终方案改为：先对照 `assets/reference/` 量出 LED 位置和七段字体尺寸写入 [scale_spec.py](scale_spec.py)，用 4× 超采样几何公式生成边缘锐利、互不侵占的干净笔段，再统一叠加可控的高斯模糊与玻璃散射光晕，最后通过 `--preview-only` 生成实拍/合成并排对照图，肉眼确认合成效果与实拍接近后再开始训练。

## 生成对照预览与从零重训

在仓库根目录执行：

```bash
# 1. 生成定位模型与读数模型的实拍/合成并排对照图，输出到 training/runs/previews/
python training/train_locator.py --preview-only
python training/train_reader.py --preview-only

# 2. 从头训练两个模型并导出 INT8，只使用 assets/backgrounds 与 scale_spec
python training/train_locator.py --epochs 45
python training/train_reader.py --epochs 50 --steps-per-epoch 350 --batch-size 64
```

定位模型训练完成后，再运行一次 [optimize_locator.py](optimize_locator.py) 将导出的 INT8 模型改写为支持 ESP-NN 加速的版本。

## 适配其他电子秤与拍摄环境

换用不同型号的电子秤或新房间机位时，按以下四步重新标定即可：

1. **拍参考图**：在目标机位拍 2–3 张覆盖暗室、亮室和一定倾角的亮屏照片放进 `assets/reference/`，量出秤体高度、顶边到 LED 中心的比例以及四位七段数字的字高、字宽、字距与斜度，更新 [scale_spec.py](scale_spec.py)。
2. **拍空秤背景图**：在同一机位拍 4–6 张包含暗室、亮室和踩秤遮挡的熄屏空秤照片替换 `assets/backgrounds/`，并在 `scale_spec.py` 中更新每张背景图对应的屏幕中心坐标与小角度修正。
3. **肉眼核对合成效果**：先跑 `--preview-only` 打开两张并排对照图，确认合成样本的字号、笔宽、亮暗对比和光晕风格与第 1 行真实参考图接近。
4. **训练、改写与设备端复核**：跑完两个训练脚本与 `optimize_locator.py`，先用 `replay.py` 在电脑上验证识别效果，再刷入 ESP32-S3 跑自检并在暗室、亮室、位移和反光条件下实测。由于设备端 JPEG 解码、整数舍入与推理内核同桌面端可能存在细微数值差异，部署前建议以真机实测为准。
