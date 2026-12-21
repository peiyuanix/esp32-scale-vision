"""Preview a saved 96x48 INT8 reader input buffer as a grayscale PNG."""
import argparse
from pathlib import Path

from image_utils import png_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="96×48 raw INT8 Reader input")
    parser.add_argument("output", type=Path, help="output PNG")
    args = parser.parse_args()

    data = args.input.read_bytes()
    if len(data) != 96 * 48:
        parser.error(f"expected 4608 bytes, got {len(data)}")
    # The model uses scale 1 and zero point -128. XOR flips the sign bit,
    # mapping the two's-complement bytes to their original grayscale values.
    grayscale = bytes(value ^ 0x80 for value in data)
    args.output.write_bytes(png_bytes(96, 48, grayscale))


if __name__ == "__main__":
    main()
