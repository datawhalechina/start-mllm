"""Standard-library RGB PNG drawing for readable synthetic teaching samples."""
import struct
import zlib
from pathlib import Path

# Original 5x7 bitmap glyphs: each slash separates a five-pixel row.
GLYPHS = {
    "A": "01110/10001/10001/11111/10001/10001/10001",
    "B": "11110/10001/10001/11110/10001/10001/11110",
    "C": "01111/10000/10000/10000/10000/10000/01111",
    "D": "11110/10001/10001/10001/10001/10001/11110",
    "E": "11111/10000/10000/11110/10000/10000/11111",
    "F": "11111/10000/10000/11110/10000/10000/10000",
    "G": "01111/10000/10000/10111/10001/10001/01111",
    "H": "10001/10001/10001/11111/10001/10001/10001",
    "I": "11111/00100/00100/00100/00100/00100/11111",
    "J": "00111/00010/00010/00010/10010/10010/01100",
    "K": "10001/10010/10100/11000/10100/10010/10001",
    "L": "10000/10000/10000/10000/10000/10000/11111",
    "M": "10001/11011/10101/10101/10001/10001/10001",
    "N": "10001/11001/11001/10101/10011/10011/10001",
    "O": "01110/10001/10001/10001/10001/10001/01110",
    "P": "11110/10001/10001/11110/10000/10000/10000",
    "Q": "01110/10001/10001/10001/10101/10010/01101",
    "R": "11110/10001/10001/11110/10100/10010/10001",
    "S": "01111/10000/10000/01110/00001/00001/11110",
    "T": "11111/00100/00100/00100/00100/00100/00100",
    "U": "10001/10001/10001/10001/10001/10001/01110",
    "V": "10001/10001/10001/10001/10001/01010/00100",
    "W": "10001/10001/10001/10101/10101/11011/10001",
    "X": "10001/10001/01010/00100/01010/10001/10001",
    "Y": "10001/10001/01010/00100/00100/00100/00100",
    "Z": "11111/00001/00010/00100/01000/10000/11111",
    "0": "01110/10001/10011/10101/11001/10001/01110",
    "1": "00100/01100/00100/00100/00100/00100/01110",
    "2": "01110/10001/00001/00010/00100/01000/11111",
    "3": "11110/00001/00001/01110/00001/00001/11110",
    "4": "00010/00110/01010/10010/11111/00010/00010",
    "5": "11111/10000/10000/11110/00001/00001/11110",
    "6": "01110/10000/10000/11110/10001/10001/01110",
    "7": "11111/00001/00010/00100/01000/01000/01000",
    "8": "01110/10001/10001/01110/10001/10001/01110",
    "9": "01110/10001/10001/01111/00001/00001/01110",
    " ": "00000/00000/00000/00000/00000/00000/00000",
    ".": "00000/00000/00000/00000/00000/00110/00110",
    "-": "00000/00000/00000/11111/00000/00000/00000",
    "_": "00000/00000/00000/00000/00000/00000/11111",
    ":": "00000/00110/00110/00000/00110/00110/00000",
    "%": "11001/11010/00100/00100/01000/10110/00110",
}
INK = (32, 46, 62)
BLUE = (54, 112, 205)


class Canvas:
    def __init__(self, width, height, background=(255, 255, 255)):
        if width <= 0 or height <= 0:
            raise ValueError("Canvas dimensions must be positive")
        self.width, self.height = width, height
        self.pixels = bytearray(bytes(background) * width * height)

    def rect(self, x, y, width, height, color):
        if min(x, y, width, height) < 0 or x + width > self.width or y + height > self.height:
            raise ValueError("Rectangle exceeds canvas")
        row = bytes(color) * width
        for j in range(y, y + height):
            offset = 3 * (j * self.width + x)
            self.pixels[offset:offset + len(row)] = row

    def text(self, x, y, value, scale=3, color=INK):
        if scale <= 0:
            raise ValueError("Text scale must be positive")
        if x + len(value) * 6 * scale > self.width or y + 7 * scale > self.height:
            raise ValueError("Text exceeds canvas")
        for i, char in enumerate(value.upper()):
            for row, bits in enumerate(GLYPHS[char].split("/")):
                for col, bit in enumerate(bits):
                    if bit == "1":
                        self.rect(x + (i * 6 + col) * scale, y + row * scale, scale, scale, color)

    def png(self):
        def chunk(kind, data):
            return struct.pack("!I", len(data)) + kind + data + struct.pack("!I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        stride = self.width * 3
        raw = b"".join(b"\0" + self.pixels[y:y + stride] for y in range(0, len(self.pixels), stride))
        header = struct.pack("!2I5B", self.width, self.height, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def save_new(path, png):
    path = Path(path)
    if path.is_symlink():
        print(f"Skipped existing symlink: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as output:
            output.write(png)
    except FileExistsError:
        print(f"Skipped existing path: {path}")


def save_solid_png(path, width, height, r, g, b):
    """Retained for the file-preservation and PNG-encoding regression tests."""
    save_new(path, Canvas(width, height, (r, g, b)).png())


def render_receipt(quantity=2, *, offset=0, hide_total=False):
    """复用原小票版式。金额全程使用整数分，税额按分四舍五入。"""
    if quantity not in (2, 3):
        raise ValueError("教学小票支持 2 或 3 件商品")

    def money(cents):
        return f"{cents // 100}.{cents % 100:02d}"

    subtotal = 2764 * quantity
    tax = (subtotal * 6 + 50) // 100
    lines = [
        "DEMO STORE", "2025-03-01", "ITEM    QTY  PRICE", f"BOX       {quantity}  27.64",
        f"SUBTOTAL    {money(subtotal)}", f"TAX 6%       {money(tax)}",
    ]
    if not hide_total:
        lines.append(f"TOTAL CNY   {money(subtotal + tax)}")
    canvas = Canvas(920, 680, (249, 250, 252))
    canvas.text(30, 25, "SYNTHETIC TEACHING SAMPLE", 2)
    canvas.rect(180 + offset, 75, 560, 550, (255, 253, 244))
    for i, line in enumerate(lines):
        canvas.text(220 + offset, 110 + i * 65, line, 3)
    return canvas.png()


def render_sample(kind):
    if kind == "receipt":
        return render_receipt()
    canvas = Canvas(920, 680, (249, 250, 252))
    canvas.text(30, 25, "SYNTHETIC TEACHING SAMPLE", 2)
    if kind == "error":
        canvas.rect(50, 100, 820, 420, (255, 235, 235))
        canvas.text(90, 150, "DB ERROR", 6, (160, 30, 30))
        canvas.text(90, 245, "E_DB_CONNECT", 5)
        canvas.text(90, 335, "DATABASE CONNECTION FAILED", 4)
        canvas.text(90, 405, "SERVICE: DEMO-DB", 3)
    elif kind in ("ui", "ui_changed"):
        canvas.rect(50, 85, 820, 95, BLUE)
        canvas.text(85, 115, "TASKS", 5, (255, 255, 255))
        canvas.text(690, 120, "ADD", 4, (255, 255, 255))
        for i, title in enumerate(["REVIEW DATA", "RUN TESTS", "CHECK OUTPUT"]):
            y = 225 + i * 110
            canvas.rect(50, y, 820, 80, (227, 235, 246))
            canvas.text(85, y + 28, title, 3)
            canvas.rect(700, y + 15, 135, 50, BLUE)
            label = "DONE" if kind == "ui_changed" and i == 0 else "OPEN"
            canvas.text(720, y + 29, label, 3, (255, 255, 255))
    elif kind == "chart":
        canvas.text(90, 90, "DEMO SALES - UNITS", 4)
        canvas.rect(100, 160, 3, 390, INK)
        canvas.rect(100, 547, 710, 3, INK)
        for i, value in enumerate([10, 20, 30, 40]):
            x, height = 180 + i * 160, value * 8
            canvas.rect(x, 547 - height, 85, height, BLUE)
            canvas.text(x, 510 - height, str(value), 3)
            canvas.text(x + 10, 575, f"Q{i + 1}", 3)
    elif kind == "product":
        canvas.text(120, 105, "DESK ORGANIZER", 5)
        canvas.rect(140, 250, 640, 240, BLUE)
        for i in range(3):
            canvas.rect(160 + i * 205, 270, 185, 170, (194, 220, 250))
        canvas.text(150, 550, "3 COMPARTMENTS", 4)
    else:
        raise ValueError(f"Unknown sample kind: {kind}")
    return canvas.png()


def generate_samples(directory, kinds):
    for kind in kinds:
        save_new(Path(directory) / f"sample_{kind}.png", render_sample(kind))
