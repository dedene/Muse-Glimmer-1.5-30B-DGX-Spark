"""Rebuild card.png with Python 3, Pillow, NumPy, Inter and JetBrains Mono NL.
Set FONT_DIR to the directory containing the static font files if needed.
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONTS = Path(os.environ.get("FONT_DIR", Path.home() / "Library/Fonts"))
W, H = 2560, 1440
WHITE, GRAY = "#f4f5ff", "#b9bdd9"
ACCENT = ("#4f95ff", "#9173ff")
VERSION = ("#55a3ff", "#9994ff")
S = 4  # Supersample type and curves independently of the photograph.


def background():
    y, x = np.ogrid[:H, :W]
    glow = np.exp(-((x - 1190) / 860)**2 - ((y - 710) / 470)**2)
    grain = np.random.default_rng(35).normal(0, .55, (H, W))
    rgb = np.array([7, 7, 32]) + glow[:, :, None] * [7, 7, 27] + grain[:, :, None]
    canvas = Image.fromarray(rgb.round().clip(0, 255).astype("uint8"))
    photo = Image.open(HERE / "spark-glimmer-raw.png").convert("RGB")
    assert photo.size == (1536, 1024)
    # Fade the studio backdrop into the card along the left and lower edges.
    y, x = np.ogrid[:photo.height, :photo.width]

    def smooth(t):
        t = t.clip(0, 1)
        return t * t * (3 - 2 * t)

    alpha = smooth(x / 235) * smooth((990 - y) / 152)
    canvas.paste(photo, (1128, 0), Image.fromarray((255 * alpha).astype("uint8")))
    return canvas


card = background()
pen = ImageDraw.Draw(card)


def paint(mask, x, y, color):
    """Fill the visible pixels with a solid color or a left-to-right gradient."""
    if isinstance(color, tuple):
        start, stop = map(ImageColor.getrgb, color)
        ramp = np.linspace(start, stop, mask.width).round().astype("uint8")
        color = Image.fromarray(ramp[None, :, :]).resize(mask.size)
    card.paste(color, (x, y, x + mask.width, y + mask.height), mask)


def text(left, baseline, value, size, weight=500, color=WHITE, tracking=0,
         *, width=None, center=False, italic=False, mono=False):
    """Align the visible left edge and the font baseline, even after tracking."""
    style = "regular" if weight == 400 else weight
    face = "JetBrainsMonoNL-Regular.ttf" if mono else f"Inter-{style}.ttf"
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
    paint(layer, x, y, color)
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
    paint(mask, cx - rx, cy - ry, color)


glimmer(173, 148, 65, 69, ACCENT)
glimmer(240, 104, 29, 31, "#88b4ff")
glimmer(238, 188, 19, 21, "#986eff")
end = text(310, 149, "Muse Glimmer", 86, 500, tracking=-2.4)
end = text(end + 23, 149, "1.5", 86, 500, VERSION, -2.4)
pen.rectangle((end + 36, 95, end + 37, 148), "#555783")
text(end + 69, 135, "Community recipe", 34, 500, "#a6b6ff", -.4)
text(312, 207, "30B dense · Meta's NVFP4 · vision", 40, 400, GRAY, -.5)

text(110, 385, "ONE", 144, 500, ACCENT, -3, width=281)
text(439, 385, "DGX SPARK", 144, 500, tracking=-3, width=795)
text(106, 811, "40", 478, 600, tracking=-22, width=566)
text(729, 617, "tok/s", 101, 400, GRAY, -2, width=223)
text(730, 774, "DECODE", 138, 500, tracking=-3, width=542)

text(111, 930, "2×", 51, 600, ACCENT, -1.6)
text(183, 930, "the prefill of llama.cpp, on FP4 tensor cores", 48, 400, tracking=-.7)
text(1896, 930, "Dense, and still quick.", 38, 500, WHITE, -.6, center=True, italic=True)

pen.rectangle((110, 1002, 2449, 1003), "#42467b")
pen.rectangle((110, 1306, 2449, 1307), "#30345c")
for rule in (798, 1365, 1905):
    pen.rectangle((rule, 1066, rule + 1, 1235), "#383c6c")

end = text(110, 1151, "1.1k", 92, 500, tracking=-3)
end = text(end + 30, 1151, "→", 86, 500, ACCENT)
end = text(end + 30, 1151, "2.1k", 92, 500, tracking=-3)
text(end + 20, 1151, "tok/s", 44, 400, GRAY, -1)
for left, number, unit in [(856, "134", "tok/s"), (1423, "1.3", "s")]:
    end = text(left, 1151, number, 104, 500, tracking=-3)
    text(end + 20, 1151, unit, 44, 400, GRAY, -1)
text(1963, 1151, "Images in", 100, 500, tracking=-3)
for left, label in [
    (110, "Prefill at 27K, llama.cpp vs this"),
    (856, "4 streams together"),
    (1423, "Agent loop: wait per step"),
    (1963, "Vision projector included"),
]:
    text(left, 1228, label, 33, 400, GRAY, -.3)

footer = ("SGLang day-0 (PR #59492) · Meta NVFP4 · cuDNN FP4 GEMM · DFlash-2 drafter · Docker Compose | "
          "Decode: temperature 0 · effort xhigh · 512 output tokens | "
          "github.com/dedene/Muse-Glimmer-1.5-30B-DGX-Spark")
text(110, 1380, footer, 20.5, color=GRAY, width=2340, mono=True)
card.save(HERE / "card.png")
