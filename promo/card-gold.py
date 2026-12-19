"""Rebuild card.png with Python 3, Pillow, NumPy, Inter and JetBrains Mono NL.
Set FONT_DIR to the directory containing the static font files if needed.
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONTS = Path(os.environ.get("FONT_DIR", Path.home() / "Library/Fonts"))
W, H = 2560, 1440
WHITE, GRAY, GOLD = "#faf7f1", "#d0cac3", "#ffaf00"
S = 4  # Supersample type and curves independently of the photograph.


def background():
    y, x = np.ogrid[:H, :W]
    glow = np.exp(-((x - 1020) / 870)**2 - ((y - 730) / 700)**2)
    grain = np.random.default_rng(35).normal(0, 1.15, (H, W))
    rgb = np.array([10, 9, 9]) + glow[:, :, None] * [12, 9, 7] + grain[:, :, None]
    canvas = Image.fromarray(rgb.round().clip(0, 255).astype("uint8"))
    photo = Image.open(HERE / "spark-firefly-raw.png").convert("RGB")
    assert photo.size == (1536, 1024)
    # Fade the studio backdrop into the card along the left and lower edges.
    y, x = np.ogrid[:photo.height, :photo.width]

    def smooth(t):
        t = t.clip(0, 1)
        return t * t * (3 - 2 * t)

    alpha = smooth(x / 235) * smooth((1000 - y) / 158)
    canvas.paste(photo, (1128, 0), Image.fromarray((255 * alpha).astype("uint8")))
    return canvas


card = background()
pen = ImageDraw.Draw(card)


def text(left, baseline, value, size, weight=500, color=WHITE, tracking=0,
         *, width=None, center=False, italic=False, mono=False):
    """Align the visible left edge and the font baseline, even after tracking."""
    face = "JetBrainsMonoNL-Regular.ttf" if mono else f"Inter-{weight}.ttf"
    font = ImageFont.truetype(str(FONTS / face), round(size * S))
    margin = round(size * S * 1.25)
    layer = Image.new("L", (round(font.getlength(value) + len(value) * max(tracking, 0) * S) +
                            2 * margin, 2 * margin))
    draw = ImageDraw.Draw(layer)
    x = margin
    for ch in value:
        draw.text((round(x), margin), ch, font=font, anchor="ls", fill=255)
        x += font.getlength(ch) + tracking * S
    if italic:
        layer = layer.transform(layer.size, Image.Transform.AFFINE,
                                (1, .2, -.2 * margin, 0, 1, 0), Image.Resampling.BICUBIC)
    bounds = layer.getbbox()
    layer = layer.crop(bounds)
    w = width or round(layer.width / S)
    h = round(layer.height / S)
    layer = layer.resize((w, h), Image.Resampling.LANCZOS)
    x = round(left - w / 2 if center else left)
    y = baseline + round((bounds[1] - margin) / S)
    assert 0 <= x and x + w <= W and 0 <= y and y + h <= H, value
    card.paste(color, (x, y, x+w, y+h), layer)
    return x + w


def glimmer(cx, cy, rx, ry, color):
    # Four curved rays meeting in a narrow waist.
    mask = Image.new("L", (2 * rx * S, 2 * ry * S))
    points = []
    for a in np.linspace(0, 2 * np.pi, 400):
        points.append((round(rx * S * (1 + np.cos(a)**3)),
                       round(ry * S * (1 + np.sin(a)**3))))
    ImageDraw.Draw(mask).polygon(points, 255)
    mask = mask.resize((2 * rx, 2 * ry), Image.Resampling.LANCZOS)
    card.paste(color, (cx-rx, cy-ry, cx+rx, cy+ry), mask)


glimmer(173, 148, 65, 69, GOLD)
glimmer(240, 104, 29, 31, "#ffda51")
glimmer(238, 188, 19, 21, "#ff7d13")
end = text(310, 149, "Muse Glimmer 1.5", 86, 700, tracking=-3.6)
pen.rectangle((end + 36, 95, end + 37, 148), "#88775f")
text(end + 69, 135, "Community recipe", 34, 500, "#ffca58", -.55)
text(312, 207, "30B dense · Meta's NVFP4 · vision", 40, 500, GRAY, -.7)

text(110, 385, "ONE", 144, 800, GOLD, -5.5, width=281)
text(439, 385, "DGX SPARK", 144, 800, tracking=-5.5, width=795)
text(106, 811, "40", 478, 800, tracking=-29, width=566)
text(729, 617, "tok/s", 101, 500, GRAY, -3, width=223)
text(730, 774, "DECODE", 138, 800, tracking=-6, width=542)

text(111, 930, "2×", 51, 700, GOLD, -1.6)
text(183, 930, "the prefill of llama.cpp, on FP4 tensor cores", 48, 500, tracking=-1.05)
text(1896, 930, "Dense, and still quick.", 38, 600, "#ffe4b9", -.8, center=True, italic=True)

pen.rectangle((110, 1002, 2449, 1003), "#716355")
pen.rectangle((110, 1306, 2449, 1307), "#5e554d")
for rule in (798, 1365, 1905):
    pen.rectangle((rule, 1066, rule + 1, 1235), "#534b45")

end = text(110, 1151, "1.1k", 92, 700, tracking=-4)
end = text(end + 30, 1151, "→", 86, 600, GOLD)
end = text(end + 30, 1151, "2.1k", 92, 700, tracking=-4)
text(end + 20, 1151, "tok/s", 44, 500, GRAY, -1)
for left, number, unit in [(856, "134", "tok/s"), (1423, "1.3", "s")]:
    end = text(left, 1151, number, 104, 700, tracking=-4)
    text(end + 20, 1151, unit, 44, 500, GRAY, -1)
text(1963, 1151, "Images in", 100, 700, tracking=-4)
for left, label in [
    (110, "Prefill at 27K, llama.cpp vs this"),
    (856, "4 concurrent requests, total"),
    (1423, "Agent loop: wait per step"),
    (1963, "Vision projector included"),
]:
    text(left, 1228, label, 33, 500, GRAY, -.65)

footer = ("SGLang day-0 (PR #59492) · Meta NVFP4 · cuDNN FP4 GEMM · DFlash-2 drafter · Docker Compose | "
          "Decode: temperature 0 · effort xhigh · 512 output tokens | "
          "github.com/dedene/Muse-Glimmer-1.5-30B-DGX-Spark")
text(110, 1380, footer, 20.5, color=GRAY, width=2340, mono=True)
card.save(HERE / "card.png")
