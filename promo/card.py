"""Rebuild card.png with Python 3, Pillow, NumPy, Geist and Geist Mono (static TTFs from
github.com/vercel/geist-font, OFL). Set FONT_DIR to the directory with the .ttf files if they are not installed.
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONTS = Path(os.environ.get("FONT_DIR", Path.home() / "Library/Fonts"))
W, H = 2560, 1440
M = 110  # Outer margin.
WHITE, GRAY, MUTED = "#f4f5ff", "#b4b8d6", "#7f84ad"
ACCENT = ("#4f95ff", "#9173ff")
VERSION = ("#55a3ff", "#9994ff")
S = 4  # Supersample type and shapes independently of the photograph.
WEIGHTS = {300: "Light", 400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold"}


def smooth(t):
    t = t.clip(0, 1)
    return t * t * (3 - 2 * t)


def background():
    y, x = np.ogrid[:H, :W]

    def orb(cx, cy, rx, ry):
        return np.exp(-((x - cx) / rx)**2 - ((y - cy) / ry)**2)[:, :, None]

    # Deep navy with a soft mesh: violet behind the headline, blue under the stats, a warm-free center glow.
    rgb = (np.array([6, 6, 26], float)
           + orb(1190, 710, 860, 470) * [7, 7, 27]
           + orb(260, 260, 900, 620) * [14, 6, 34]
           + orb(700, 1350, 1100, 420) * [4, 10, 34])
    rgb += np.random.default_rng(35).normal(0, .55, (H, W))[:, :, None]
    canvas = Image.fromarray(rgb.round().clip(0, 255).astype("uint8"))
    photo = Image.open(HERE / "spark-glimmer-raw.png").convert("RGB")
    assert photo.size == (1536, 1024)
    # Fade the studio backdrop into the card along the left and lower edges.
    py, px = np.ogrid[:photo.height, :photo.width]
    alpha = smooth(px / 235) * smooth((990 - py) / 152)
    canvas.paste(photo, (1128, 0), Image.fromarray((255 * alpha).astype("uint8")))
    return canvas.convert("RGBA")


card = background()


def overlay(draw_fn):
    """Draw translucent shapes supersampled on their own layer, then composite them."""
    layer = Image.new("RGBA", (W * S, H * S))
    draw_fn(ImageDraw.Draw(layer))
    card.alpha_composite(layer.resize((W, H), Image.Resampling.LANCZOS))


def paint(mask, x, y, color):
    """Fill the visible pixels with a solid color or a left-to-right gradient."""
    if isinstance(color, tuple):
        start, stop = map(ImageColor.getrgb, color)
        ramp = np.linspace(start, stop, mask.width).round().astype("uint8")
        fill = Image.fromarray(ramp[None, :, :]).resize(mask.size).convert("RGBA")
    else:
        fill = Image.new("RGBA", mask.size, color)
    fill.putalpha(mask)
    card.alpha_composite(fill, (x, y))


def text(left, baseline, value, size, weight=400, color=WHITE, tracking=0,
         *, center=False, right=False, italic=False, mono=False, measure=False):
    """Align the visible left edge and the font baseline, even after tracking. Returns the right edge."""
    style = WEIGHTS[weight] + ("Italic" if italic else "")
    style = "Italic" if style == "RegularItalic" else style
    face = f"GeistMono-{WEIGHTS[weight]}.ttf" if mono else f"Geist-{style}.ttf"
    font = ImageFont.truetype(str(FONTS / face), round(size * S))
    margin = round(size * S * 1.25)
    layer = Image.new("L", (round(font.getlength(value) + len(value) * max(tracking, 0) * S) +
                            2 * margin, 2 * margin))
    draw = ImageDraw.Draw(layer)
    x = margin
    for ch in value:
        draw.text((round(x), margin), ch, font=font, anchor="ls", fill=255)
        x += font.getlength(ch) + tracking * S
    bounds = layer.getbbox()
    layer = layer.crop(bounds)
    w, h = round(layer.width / S), round(layer.height / S)
    if measure:
        return w
    layer = layer.resize((w, h), Image.Resampling.LANCZOS)
    x = round(left - w / 2 if center else left - w if right else left)
    y = baseline + round((bounds[1] - margin) / S)
    assert 0 <= x and x + w <= W and 0 <= y and y + h <= H, value
    paint(layer, x, y, color)
    return x + w


def glimmer(cx, cy, rx, ry, color):
    # Four curved rays meeting in a narrow waist.
    mask = Image.new("L", (2 * rx * S, 2 * ry * S))
    points = [(round(rx * S * (1 + np.cos(a)**3)), round(ry * S * (1 + np.sin(a)**3)))
              for a in np.linspace(0, 2 * np.pi, 400)]
    ImageDraw.Draw(mask).polygon(points, 255)
    paint(mask.resize((2 * rx, 2 * ry), Image.Resampling.LANCZOS), cx - rx, cy - ry, color)


def pill(left, center_y, label, size=22, tracking=4.4):
    """Eyebrow tag: tiny uppercase label in a hairline glass pill."""
    w = text(0, 0, label, size, 500, tracking=tracking, measure=True)
    pad_x, height = 30, round(size * 2.35)
    box = (left, center_y - height // 2, left + w + 2 * pad_x, center_y + height // 2)

    def draw(d):
        d.rounded_rectangle([v * S for v in box], radius=height * S // 2,
                            fill=(160, 170, 255, 16), outline=(190, 200, 255, 58), width=round(1.4 * S))
    overlay(draw)
    text(left + pad_x, center_y + round(size * .36), label, size, 500, "#b9c4ff", tracking)
    return box[2]


def plate(box, radius=44, bezel=9):
    """Double bezel: a hairline glass shell holding a darker core with a lit top edge."""
    x0, y0, x1, y1 = box
    inner = (x0 + bezel, y0 + bezel, x1 - bezel, y1 - bezel)

    def draw(d):
        d.rounded_rectangle([v * S for v in box], radius=radius * S,
                            fill=(150, 160, 255, 12), outline=(200, 205, 255, 34), width=round(1.2 * S))
        d.rounded_rectangle([v * S for v in inner], radius=(radius - bezel) * S, fill=(9, 10, 38, 214))
        # Inner highlight: a short lit arc along the core's top edge, fading out to the sides.
        ix0, iy0, ix1, _ = inner
        for i in range(48):
            t = i / 47
            a = round(46 * (1 - abs(2 * t - 1))**1.6)
            xa = ix0 + (radius - bezel) + t * (ix1 - ix0 - 2 * (radius - bezel))
            d.line([(xa * S, (iy0 + .8) * S), ((xa + (ix1 - ix0) / 47) * S, (iy0 + .8) * S)],
                   fill=(220, 225, 255, a), width=round(1.1 * S))
    overlay(draw)
    return inner


# Header: mark, wordmark, eyebrow tag, sub line.
glimmer(M + 63, 146, 63, 67, ACCENT)
glimmer(M + 128, 104, 28, 30, "#88b4ff")
glimmer(M + 126, 186, 18, 20, "#986eff")
end = text(310, 149, "Muse Glimmer", 84, 500, tracking=-2.6)
end = text(end + 22, 149, "1.5", 84, 500, VERSION, -2.6)
pill(end + 40, 121, "COMMUNITY RECIPE")
text(312, 208, "30B dense · Meta's NVFP4 · vision", 38, 400, GRAY, -.3)

# Headline and hero number.
end = text(M, 390, "ONE", 146, 600, ACCENT, -5)
text(end + 40, 390, "DGX SPARK", 146, 600, tracking=-5)
end = text(M - 6, 812, "38", 486, 600, tracking=-26)
text(end + 52, 620, "tok/s", 100, 300, GRAY, -2)
text(end + 50, 774, "DECODE", 136, 600, tracking=-2)

# Claim and hero tagline.
end = text(M, 930, "2×", 50, 600, ACCENT, -1)
text(end + 16, 930, "the prefill of llama.cpp, on FP4 tensor cores", 48, 400, tracking=-.6)
text(1896, 930, "Dense, and still quick.", 37, 400, "#dfe2ff", -.4, center=True, italic=True)

# Stats on glass plates: the prefill story gets the wide plate.
widths, gap, top, bottom = [650, 560, 470, 588], 24, 1008, 1300
x = M
stats = [
    (["1.1k", "→", "2.1k"], "tok/s", "Prefill at 27K, llama.cpp vs this"),
    (["117–138"], "tok/s", "4 streams together"),
    (["1.3"], "s", "Agent loop: wait per step"),
    (["Vision"], "", "Reads images and screenshots"),
]
for width, (parts, unit, label) in zip(widths, stats):
    ix0, iy0, ix1, iy1 = plate((x, top, x + width, bottom))
    left, base = ix0 + 42, iy0 + 142
    for part in parts:
        if part == "→":
            left = text(left + 22, base - 6, part, 72, 300, ACCENT) + 22
        else:
            left = text(left, base, part, 98 if part != "Vision" else 96, 500, tracking=-3)
    if unit:
        text(left + 16, base, unit, 40, 400, GRAY, -.6)
    text(ix0 + 44, iy0 + 222, label, 31, 400, GRAY, -.1)
    x += width + gap

footer = ("SGLang day-0 (PR #59492) · Meta NVFP4 · cuDNN FP4 GEMM · DFlash-2 drafter · Docker Compose  │  "
          "Decode: temperature 0 · effort xhigh · 512 output tokens  │  "
          "github.com/dedene/Muse-Glimmer-1.5-30B-DGX-Spark")
text(M, 1378, footer, 18.8, 400, MUTED, mono=True)
card.convert("RGB").save(HERE / "card.png")
