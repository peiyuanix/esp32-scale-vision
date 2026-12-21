import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from image_utils import parse_pgm, png_bytes


class PipelineTests(unittest.TestCase):
    def test_pgm_binary_whitespace(self):
        self.assertEqual(parse_pgm(b"P5\n2 2\n255\n\x20\n\x00\xff"), (2, 2, b"\x20\n\x00\xff"))

    def test_png(self):
        self.assertTrue(png_bytes(2, 2, b"\x20\n\x00\xff").startswith(b"\x89PNG"))

    def test_reader_input_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "reader.bin"
            out = Path(tmp) / "reader.png"
            raw.write_bytes(bytes([0x80] * (96 * 48)))
            subprocess.run([sys.executable, str(TOOLS / "reader_input_png.py"), str(raw), str(out)], check=True)
            self.assertTrue(out.read_bytes().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
