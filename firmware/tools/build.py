"""Build inference firmware or a camera-only recovery image for the ESP32-S3."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

FIRMWARE = Path(__file__).resolve().parents[1]
ROOT = FIRMWARE.parent
BOARD = (
    "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,"
    "PartitionScheme=app3M_fat9M_16MB,FlashMode=dio,CDCOnBoot=default,UploadSpeed=460800"
)


def write_assets(stage, fixtures):
    assets = {
        "poseModelBytes": ROOT / "models/locator_espnn_int8.tflite",
        "readerModelBytes": ROOT / "models/reader_int8.tflite",
        "fixtureDark": fixtures[0][0],
        "fixtureTilt": fixtures[1][0],
    }
    with (stage / "trial_assets.h").open("w", encoding="ascii") as header:
        header.write("#pragma once\n")
        values = ", ".join(str(cents) for _, cents in fixtures)
        header.write(f"static constexpr int fixtureExpectedCents[] = {{{values}}};\n")
        for symbol, path in assets.items():
            data = path.read_bytes()
            if symbol.startswith("fixture") and not (
                data.startswith(bytes.fromhex("ffd8")) and data.endswith(bytes.fromhex("ffd9"))
            ):
                raise SystemExit(f"Expected a complete 1600×1200 JPEG fixture: {path}")
            print(f"{symbol}: {len(data)} bytes, SHA-256 {hashlib.sha256(data).hexdigest()}", flush=True)
            header.write(f"alignas(16) static const unsigned char {symbol}[] = {{\n")
            for offset in range(0, len(data), 24):
                header.write("  " + ", ".join(f"0x{byte:02x}" for byte in data[offset:offset + 24]) + ",\n")
            header.write("};\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upload-url",
        help="Optional plain HTTP base URL to receive PUT /api/frames/<id> reports (omit for standalone mode)",
    )
    parser.add_argument("--recovery", action="store_true", help="Build camera firmware without inference")
    parser.add_argument("--fixture", nargs=2, metavar=("JPEG", "CENTS"), action="append",
                        help="Optional custom self-test example, supplied twice (e.g. photo.jpg 4765)")
    parser.add_argument("--usb-port", help="After building, flash to this exact serial port")
    args = parser.parse_args()

    fixtures = [(FIRMWARE / "fixtures/dark.jpg", 4765), (FIRMWARE / "fixtures/tilt.jpg", 3445)]
    if args.fixture:
        if args.recovery or len(args.fixture) != 2:
            parser.error("Supply exactly two --fixture options for the inference build.")
        try:
            fixtures = [(Path(image), int(cents)) for image, cents in args.fixture]
        except ValueError:
            parser.error("Fixture CENTS must be an integer.")
        if any(not 0 <= cents <= 9999 for _, cents in fixtures):
            parser.error("Fixture CENTS must be in 0..9999.")

    upload_url = ""
    upload_token = ""
    if not args.recovery and args.upload_url:
        parsed = urlsplit(args.upload_url)
        if parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password or (
            parsed.path not in ("", "/") or parsed.query or parsed.fragment
        ):
            parser.error("--upload-url must be a plain HTTP base URL on the trusted LAN, e.g. http://host:61428")
        upload_url = args.upload_url.rstrip("/")
        upload_token = os.environ.get("SCALE_UPLOAD_TOKEN", "").strip()
        if upload_token and (not upload_token.isascii() or any(ch.isspace() for ch in upload_token)):
            parser.error("SCALE_UPLOAD_TOKEN must be ASCII with no whitespace.")

    variant = "recovery" if args.recovery else "inference"
    stage = FIRMWARE / "build" / "stage" / variant / "scale_camera"
    output = FIRMWARE / "build" / variant
    stage.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(FIRMWARE / "tools/init_config.py")], check=True)
    for name in ("board_pins.h", "scale_camera.ino", "trial.cpp", "trial.h"):
        shutil.copy2(FIRMWARE / "scale_camera" / name, stage / name)
    shutil.copy2(FIRMWARE / "local_config.h", stage / "local_config.h")
    if not args.recovery:
        write_assets(stage, fixtures)
        secret_path = stage / "trial_secrets.h"
        with os.fdopen(os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as settings:
            settings.write(f"#pragma once\n#define TRIAL_UPLOAD_URL {json.dumps(upload_url)}\n")
            settings.write(f"#define TRIAL_UPLOAD_TOKEN {json.dumps(upload_token)}\n")
    subprocess.run(["arduino-cli", "compile", "--fqbn", BOARD, "--build-path", str(output), str(stage)],
                   check=True)
    print(f"Firmware: {output / 'scale_camera.ino.bin'}", flush=True)
    if args.usb_port:
        subprocess.run(["arduino-cli", "upload", "--fqbn", BOARD, "--input-dir", str(output),
                        "-p", args.usb_port], check=True)


if __name__ == "__main__":
    main()
