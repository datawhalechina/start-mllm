"""纯标准库裁剪也应返回原图像素，而非 PNG 滤波后的差值。"""

import base64
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

_PROJ = Path(__file__).resolve().parents[1]
if str(_PROJ) not in sys.path:
    sys.path.insert(0, str(_PROJ))

import run_docqa_benchmark as bench


def png(scanlines, *, color=2, interlace=0):
    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    header = struct.pack(">IIBBBBB", 3, 5, 8, color, 0, 0, interlace)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b""))


class PngCropTests(unittest.TestCase):
    def test_crop_reconstructs_pixels_outside_the_box_first(self):
        # 3 × 5 RGB，每行首字节是滤波类型。第 3 行的 Up 依赖裁剪框上方的 Sub 行。
        raw = bytes([
            0, 10, 20, 30, 60, 80, 100, 75, 95, 120,
            1, 5, 10, 15, 15, 5, 10, 50, 55, 70,
            2, 255, 1, 8, 10, 250, 250, 60, 200, 8,
            3, 15, 8, 2, 2, 99, 1, 30, 11, 9,
            4, 20, 12, 250, 1, 22, 13, 3, 5, 10,
        ])
        # 经独立解码核对的右下 2 × 3 像素。输出每行使用滤波类型 0。
        expected = bytes([
            0, 30, 9, 19, 130, 14, 103,
            0, 25, 110, 17, 107, 73, 69,
            0, 38, 132, 26, 110, 115, 79,
        ])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"PIL": None}):
            path = Path(tmp) / "table.png"
            path.write_bytes(png(raw))
            url = bench.crop_png_normalized(path, [1 / 3, 0.4, 1, 1])
            result = base64.b64decode(url.split(",")[1])
            self.assertEqual(struct.unpack_from(">II", result, 16), (2, 3))
            # 读取 IHDR 后的 IDAT 数据。
            size, tag = struct.unpack_from(">I4s", result, 33)
            self.assertEqual(tag, b"IDAT")
            self.assertEqual(zlib.decompress(result[41:41 + size]), expected)

    def test_unsupported_png_is_not_treated_as_unfiltered_rgba(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"PIL": None}):
            path = Path(tmp) / "page.png"
            for data in (png(bytes(20), color=0), png(bytes(50), interlace=1), png(b"\x05" + bytes(49))):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "PNG"):
                    bench.crop_png_normalized(path, [0, 0, 1, 1])

    def test_rounding_keeps_the_last_rgba_pixel_inside_the_image(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"PIL": None}):
            path = Path(tmp) / "tiny.png"
            row = bytes([1, 10, 20, 30, 80, 1, 2, 3, 4, 1, 2, 3, 4])
            path.write_bytes(png(row * 5, color=6))
            url = bench.crop_png_normalized(path, [0.95, 0.95, 1, 1])
            result = base64.b64decode(url.split(",")[1])
            self.assertEqual(struct.unpack_from(">II", result, 16), (1, 1))
            size = struct.unpack_from(">I", result, 33)[0]
            self.assertEqual(zlib.decompress(result[41:41 + size]), bytes([0, 12, 24, 36, 88]))
