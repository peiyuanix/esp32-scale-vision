# ESP32-S3 离线电子秤视觉识别

在 **ESP32-S3 + OV5640** 上完全离线运行的两阶段视觉识别方案：从会移动、易被踢歪的普通家用电子秤画面中，先定位屏幕位置与倾角，再回到高清原图旋转校正并读出四位七段数码管数字。

* **容忍秤体位移与歪斜**：81 KB 的 INT8 定位模型基于 CenterNet 思路，在整图缩略图上预测屏幕中心、尺度与 `±30°` 旋转角，不需要把电子秤固定在死位置，也不依赖固定裁切框。
* **基于合成数据的低成本训练**：无需采集和逐张标注海量亮屏数据集，只需用 3 张亮屏照片在 [scale_spec.py](training/scale_spec.py) 中量出屏幕与字体尺寸，配合 6 张熄屏空秤背景图，训练时按批次实时随机合成不同数字、姿态、光照与遮挡。
* **转置卷积等价改写提速**：[optimize_locator.py](training/optimize_locator.py) 将两层 `2×2, stride=2` 的 `TRANSPOSE_CONV` 等价替换为 `1×1 Conv2D + DepthToSpace`，保持 INT8 输出逐字节一致，从而调用 ESP32-S3 的 ESP-NN 加速内核。定位模型单次推理耗时从 **4.86 秒降到 0.60 秒**，现场连续运行时单帧总耗时中位数从 **6.26 秒降到 2.23 秒**。
* **独立离线运行，支持可选 HTTP 上报**：刷入固件即可独立离线运行，通过串口输出确认后的读数，也支持局域网访问 `/trial` 查询。如需保存历史记录或接入 Home Assistant 等服务，编译时加上 `--upload-url` 即可启用标准 HTTP `PUT` 上报。

```mermaid
flowchart LR
    A["1600×1200 原图<br/>旋转为高 1600 × 宽 1200"] --> B["256×192 缩略图<br/>定位模型 · 81 KB"]
    A --> C["按中心、尺度与倾角<br/>回到原图旋转校正 48×96"]
    B --> C
    C --> D["读数模型 · 286 KB<br/>可读性 + 4 位数字"]
    D --> E["连续三帧一致确认<br/>串口 / /trial / 可选 HTTP 上报"]
```

## 实机运行效果

下图为 ESP32-S3 连续多天自动识别的实际记录，通过编译选项 `--upload-url` 接入了一个自建的轻量 HTTP 接收页。表中同时展示固件确认上报的读数，以及同一帧在单片机上旋转校正后实际送入读数模型的 `48×96` 灰度小图：

![ESP32-S3 实机连续多天称重记录](docs/images/live_weigh_ins.png)

## 合成训练样本与实拍对照

训练数据不提前保存为静态图库，而是由 [scale_spec.py](training/scale_spec.py) 按测得的字体与屏幕尺寸实时绘制清晰的七段笔段，叠加到 [assets/backgrounds/](training/assets/backgrounds/) 的 6 张熄屏空秤背景图上，再施加模糊、光晕、噪声与几何扰动在线合成。[assets/reference/](training/assets/reference/) 中的 3 张真实亮屏照分别对应 `16.05`、`47.55`、`34.45 kg`，仅用于测量尺寸、生成对照图和做推理测试，不作为训练样本。

| 定位模型 · 缩略图中心 64×64 放大 | 读数模型 · 48×96 校正裁切图 |
|---|---|
| ![定位模型实拍与合成对照](docs/images/locator_real_vs_synth.png) | ![读数模型实拍与合成对照](docs/images/reader_real_vs_synth.png) |
| 第 1 行是 3 张真实亮屏参考图，第 2 行是在线合成样本，白十字标示屏幕中心 | 第 1 行是原图校正后的真实亮屏 `1605` / `4755` / `3445`，第 2 行是在线合成样本，故意加入 `±10.5°` 残余倾角、平移与透视扰动以应对定位模型的裁切误差 |

## 1 分钟在电脑上运行推理示例

在仓库根目录用 Python 3.11 安装依赖，即可直接运行仓库自带的两个 INT8 模型识别真实亮屏参考图和自检图。参数 `--expected-cents` 的单位为百分之一公斤，例如 `47.55 kg` 写作 `4755`：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r training/requirements.txt

# 识别真实亮屏参考图：亮室位移 / 暗室 / 亮室倾斜
python training/replay.py training/assets/reference/lit_bright_shifted.jpg --expected-cents 1605
python training/replay.py training/assets/reference/lit_dark.jpg --expected-cents 4755
python training/replay.py training/assets/reference/lit_bright_tilted.jpg --expected-cents 3445

# 识别程序生成的自检图
python training/replay.py firmware/fixtures/dark.jpg --expected-cents 4765
python training/replay.py firmware/fixtures/tilt.jpg --expected-cents 3445
```

复现转置卷积等价改写：

```bash
python training/optimize_locator.py models/locator_int8.tflite /tmp/locator_espnn.tflite
```

## 仓库结构

| 目录 | 内容 |
|---|---|
| [training/](training/) | 屏幕几何参数与七段数字渲染 `scale_spec.py`、图像转正与裁切解码 `geometry.py`、定位与读数训练脚本、转置卷积改写脚本、桌面推理测试脚本，以及参考图与背景图 |
| [models/](models/) | 固件使用的 81 KB 定位模型、286 KB 读数模型和 74 KB 改写前定位模型 |
| [firmware/](firmware/) | ESP32-S3 + OV5640 离线推理固件、板卡引脚配置、编译/配网/OTA/调试工具、自检图与单元测试 |
| [docs/](docs/) | 工作流与 HTTP 上报协议、模型与训练设计、研发演进复盘与编译烧录手册 |

## 延伸阅读

- [完整工作流与 HTTP 上报协议](docs/workflow.md)：拍照、两阶段推理、读数稳定判断、本地查询与可选 HTTP 上报格式。
- [两个模型与训练设计](docs/models.md)：网络结构、合成器设计、INT8 输出限幅与转置卷积改写原理。
- [训练与复现说明](training/README.md)：生成实拍/合成对照图、从零重训与适配其他电子秤的步骤。
- [研发历程与踩坑记录](docs/history.md)：从整图直读、固定裁切到两阶段高清识别与算子提速的演进复盘。
- [编译、刷机与验证](docs/operations.md)：ESP32-S3 N16R8 + OV5640 的编译、烧录、自检和本地验证。

## 许可证

本项目基于 [MIT License](LICENSE) 开源。
