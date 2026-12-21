"""Run the two INT8 models on a JPEG and print their separate results."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from geometry import (
    LOC_H, LOC_W, decode_centernet_pose, orient_raw_1600x1200, rectify_crop_from_raw_1600,
)

MODELS = Path(__file__).resolve().parents[1] / "models"


def run_int8(interpreter, image):
    runner = interpreter.get_signature_runner()
    scale, zero = runner.get_input_details()["image"]["quantization"]
    quantized = np.clip(np.rint(image[None] / scale) + zero, -128, 127).astype(np.int8)
    outputs = runner(image=quantized)
    decoded = {}
    for name, details in runner.get_output_details().items():
        scale, zero = details["quantization"]
        decoded[name] = (outputs[name][0].astype(np.float32) - zero) * scale
    return decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jpeg", type=Path, help="1600×1200 JPEG with the firmware camera orientation")
    parser.add_argument("--locator", type=Path, default=MODELS / "locator_espnn_int8.tflite")
    parser.add_argument("--crop", type=Path, help="Write the grayscale Reader input as a PNG")
    parser.add_argument("--expected-cents", type=int, help="Fail if the decoded weight differs")
    args = parser.parse_args()

    image = orient_raw_1600x1200(args.jpeg)
    if image.shape != (1600, 1200, 1):
        parser.error(f"Expected a 1600×1200 camera JPEG, got a rotated tensor of shape {image.shape}.")
    locator = tf.lite.Interpreter(model_path=str(args.locator))
    small = tf.image.resize(image, [LOC_H, LOC_W], method="area").numpy()
    first = run_int8(locator, small)
    found, score, x, y, scale, angle = decode_centernet_pose(
        np.concatenate([first["hm"], first["pose"]], axis=-1), threshold=0.30
    )
    result = {"locator_score": score, "locator_accepted": found, "reading_kg": None}
    cents = None
    if found:
        result["pose"] = {"x": x, "y": y, "scale": scale, "angle_deg": angle}
        crop = rectify_crop_from_raw_1600(image, x, y, scale, angle)
        if args.crop:
            tf.io.write_file(str(args.crop), tf.io.encode_png(crop))
        reader = tf.lite.Interpreter(model_path=str(MODELS / "reader_int8.tflite"))
        heads = {name: int(np.argmax(logits)) for name, logits in run_int8(reader, crop).items()}
        result["reader_heads"] = heads
        if heads["readable"]:
            tens = 0 if heads["tens"] == 10 else heads["tens"]
            cents = tens * 1000 + heads["ones"] * 100 + heads["tenths"] * 10 + heads["hundredths"]
            result["reading_kg"] = cents / 100
    print(json.dumps(result, indent=2))
    if args.expected_cents is not None and cents != args.expected_cents:
        raise SystemExit(f"Expected {args.expected_cents} cents of a kilogram, got {cents}.")


if __name__ == "__main__":
    main()
