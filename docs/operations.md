# 编译、刷机与验证

本固件面向 **ESP32-S3 N16R8**（16 MB Flash、8 MB OPI PSRAM）和 **OV5640** 开发。更换开发板或摄像头模组时，请先核对 [board_pins.h](../firmware/scale_camera/board_pins.h) 以及 Flash / PSRAM 配置。以下命令默认在 macOS / Linux 的仓库根目录执行。

## 1. 安装 Arduino Core

```bash
arduino-cli core update-index --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core install esp32:esp32@3.3.12 --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli board list
```

## 2. 编译与首次烧录

默认编译的是**纯离线固件**。首次运行会生成本地设备配置与随机凭据到 `firmware/local_config.h`；该文件已被 `.gitignore` 忽略，请勿提交或对外分发包含本地凭据的编译镜像：

```bash
# 编译离线推理固件
python3 firmware/tools/build.py

# 编译并经 USB 直接烧录
python3 firmware/tools/build.py --usb-port /dev/ttyUSB0
```

如需将称重读数与照片推送到自己的 HTTP 接收端，编译时附加 `--upload-url`，并可按需通过环境变量 `SCALE_UPLOAD_TOKEN` 设置 Bearer Token，协议格式见 [workflow.md](workflow.md#4-稳定判断与结果输出)：

```bash
SCALE_UPLOAD_TOKEN="your_token_here" \
  python3 firmware/tools/build.py --upload-url http://192.168.1.10:61428 --usb-port /dev/ttyUSB0
```

首次刷机后经串口配置 Wi-Fi，输入密码时终端不会回显：

```bash
python3 firmware/tools/provision.py /dev/ttyUSB0
```

## 3. 设备自检、调试与 OTA

```bash
python3 firmware/tools/camera.py status
python3 firmware/tools/camera.py selftest
python3 firmware/tools/camera.py enable
python3 firmware/tools/camera.py sample
python3 firmware/tools/camera.py trial
```

设备自检默认嵌入仓库自带的两张程序合成图，期望读数分别为 `4765` 和 `3445`（单位百分之一公斤），确认 `fixture_pass == 2` 后再开启自动模式。也可以在编译时传两次 `--fixture 图像.jpg 期望整数` 替换为自定义的 `1600×1200` 自检图。如果局域网内 mDNS 不可用，在子命令前加 `--host DEVICE_IP`。

后续更新固件时重新运行 `build.py`，再经 OTA 无线升级：

```bash
python3 firmware/tools/ota.py --host DEVICE_IP
```

如需构建不含推理的纯拍照恢复镜像，运行 `python3 firmware/tools/build.py --recovery`。

## 4. 本地验证

```bash
# 校验模型文件 SHA256
(cd models && shasum -a 256 -c SHA256SUMS)

# 运行固件工具单元测试
python3 -m unittest discover -s firmware/tests -v

# 桌面推理测试（需先安装 training/requirements.txt）
python training/replay.py firmware/fixtures/dark.jpg --expected-cents 4765
python training/replay.py firmware/fixtures/tilt.jpg --expected-cents 3445
python training/replay.py training/assets/reference/lit_bright_shifted.jpg --expected-cents 1605
python training/replay.py training/assets/reference/lit_dark.jpg --expected-cents 4755
python training/replay.py training/assets/reference/lit_bright_tilted.jpg --expected-cents 3445

# 生成定位模型与读数模型的实拍/合成并排对照图
python training/train_locator.py --preview-only
python training/train_reader.py --preview-only
```
