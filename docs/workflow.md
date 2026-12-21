# 从一张照片到一次稳定读数

> 尺寸约定：OV5640 输出的原始 JPEG 为宽 1600 × 高 1200 的横图，解码后按安装方向旋转为高 1600 × 宽 1200 的竖图。下文所有缩略图、裁切图和特征图尺寸统一按 **高 × 宽** 书写，如 `256×192`、`48×96`、`64×48`。

## 1. 拍照与下采样

ESP32 将原始 JPEG 解码为灰度图并旋转为高 1600 × 宽 1200，再做面积下采样得到 `256×192` 整图缩略图，送入定位模型。

电子秤屏幕在整张画面里占比很小，缩略图上整排 4 位数字大约只占高 4 像素、宽 9 像素——足以判断屏幕位置、尺度和倾角，但无法分辨具体笔画。因此第二阶段根据定位模型给出的中心、尺度和倾角，回到高 1600 × 宽 1200 原图做裁切。

## 2. 定位屏幕并校正裁切

定位模型输出两张 `64×48` 特征图：
- **1 通道热力图**：每个网格表示该位置是否为亮屏中心；
- **5 通道几何回归输出**：网格内 `y / x` 偏移、相对尺度变化，以及旋转角的 `sin` 和 `cos`。

固件取热力图最高点做 sigmoid，超过阈值 `0.30` 即读取同一格的几何参数，通过 `atan2` 计算旋转角并换算回高 1600 × 宽 1200 原图坐标。随后按该中心、尺度和角度做一次双线性仿射采样，旋转校正并裁出 `48×96` 灰度小图，量化为 4,608 字节 INT8 张量送入读数模型。

## 3. 识别数字

读数模型直接输入整张 `48×96` 小图，并行输出五个分类结果：可读性二分类、十位 11 分类（含空白以支持三位数），以及个位、十分位、百分位各 10 分类。固件按位拼出百分之一公斤整数，并以五个分类概率的最小值作为整条读数的置信度。当前规则要求读数大于零且置信度至少 `0.60`。

当某一帧定位偶发漏检、分数掉到 `0.30` 以下时，如果上一帧在 5 秒内满足定位分数 `>= 0.60` 且读数置信度 `>= 0.90`，固件会复用上一帧的屏幕位置重新裁切当前帧。只有读数模型依然达到 `>= 0.90` 置信度且读数完全一致时才接受该帧，且这种位置复用最多只跨一帧。

## 4. 稳定判断与结果输出

出现有效读数，或上次已知屏幕区域的局部亮度明显升高时，固件开启一次称重事件。当连续 3 帧得到完全相同的有效读数，且首尾时间跨度至少 `1` 秒时，固件将当前帧标记为正式读数（`measurement_report = true`）。同一次事件只正式报告一次，中途读数变化或识别失败则重新计数。

结果支持两种相互独立的输出方式：

### 方式 A：纯离线模式

默认构建不依赖任何外部服务器：

- 连续三帧一致确认读数时，通过 USB 串口输出 `Weigh-in: XX.XX kg (event=..., frame=...)`；
- 局域网内随时可通过设备的 `GET /trial` 接口查询最新读数、定位分数、各阶段耗时与内存余量。

### 方式 B：可选 HTTP 上报接口

编译时指定 `--upload-url` 即可启用。固件在 Flash 的 FFat 文件系统中维护离线重试队列，若文件系统不可用则回退到 PSRAM 内存，由后台任务向接收端发送 HTTP `PUT` 请求：

- **请求路径**：`PUT <upload-url>/api/frames/<boot>-<frame>`
- **认证 Header**：配置环境变量 `SCALE_UPLOAD_TOKEN` 时附带 `Authorization: Bearer <token>`
- **元数据 Header**：`X-Frame-Metadata`，值为单行 JSON。示例结构如下：

```json
{
  "device_id": "scale-cam-01",
  "model_version": "locator-espnn-reader-int8",
  "frame_kind": "weighing",
  "uptime_ms": 184320,
  "frame_number": 42,
  "event_id": "a1b2c3-1",
  "reading_kg": 65.55,
  "locator_score": 0.991,
  "locator_pose": { "x": 233.4, "y": 462.5, "scale": 1.08, "angle_rad": 0.0812, "accepted": true },
  "reader_input_present": true,
  "reader_confidence": 0.987,
  "reader_heads": {
    "hundredths": { "class": 5, "confidence": 0.9961 },
    "tens": { "class": 6, "confidence": 0.9942 },
    "ones": { "class": 5, "confidence": 0.9950 },
    "readable": { "class": 1, "confidence": 0.9991 },
    "tenths": { "class": 5, "confidence": 0.9870 }
  },
  "stable": true,
  "measurement_report": true,
  "performance": {
    "heap_free_bytes": 162400,
    "psram_free_bytes": 4120000,
    "stage_ms": { "capture": 120, "jpeg_decode": 185, "preprocess": 42, "locator": 602, "rectify": 18, "reader": 310, "total": 1277 }
  }
}
```

  其中 `frame_kind` 取值为 `before`、`weighing`、`idle` 或 `manual`；非事件帧不含 `event_id`；复用上一帧位置裁切的帧会额外附带 `reused_pose`；无有效读数时 `reading_kg` 为 `null`。
- **请求体**：
  - 当 `reader_input_present` 为 `true` 时，使用 `Content-Type: multipart/form-data`，包含 `frame`（原始 `1600×1200` JPEG）和 `reader_input`（4,608 字节 INT8 灰度小图，可用 [reader_input_png.py](../firmware/tools/reader_input_png.py) 还原为 PNG）；
  - 当 `reader_input_present` 为 `false` 时，使用 `Content-Type: image/jpeg`，请求体直接为原始 JPEG。
- **重试策略**：接收端返回 `200` 或 `201` 即确认出队；返回 `409`、`413`、`415` 或 `422` 视为拒收并停止重试；网络失败或其他状态码留在本地队列中定时重试。

## 相关源码

- [固件解码、定位、裁切、稳定判断与上报](../firmware/scale_camera/trial.cpp)
- [桌面两阶段 INT8 推理测试](../training/replay.py)
- [图像转正与仿射裁切实现](../training/geometry.py)
