# 模型文件

| 文件 | 大小 | 用途 |
|---|---|---|
| `locator_espnn_int8.tflite` | 81 KB | 固件实际使用的定位模型，两层 `2×2` 转置卷积已等价改写为 `1×1 Conv2D + DepthToSpace` 以启用 ESP-NN 加速 |
| `locator_int8.tflite` | 74 KB | 转置卷积改写前的定位模型，用于复现改写和对比推理结果 |
| `reader_int8.tflite` | 286 KB | 固件实际使用的五头读数模型 |

两个模型的结构、输入输出与训练方式见 [模型与训练设计](../docs/models.md)。在本目录执行 `shasum -a 256 -c SHA256SUMS` 可校验三份文件；运行 [optimize_locator.py](../training/optimize_locator.py) 可从 `locator_int8.tflite` 重新生成逐字节一致的 `locator_espnn_int8.tflite`。
