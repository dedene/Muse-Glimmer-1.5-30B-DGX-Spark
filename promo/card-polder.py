"""Build card-polder.png: the bench-results card for the 2026-12-20 post. Background art concept-2.png (made with
GPT-6.3 Astra image generation); every word and number is drawn here. Needs Python 3, Pillow, NumPy, Geist and
Geist Mono (set FONT_DIR to the .ttf directory if they are not installed).
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONTS = Path(os.environ.get("FONT_DIR", Path.home() / "Library/Fonts"))
W, H = 2560, 1440
M = 120
WHITE, GRAY, MUTED = "#f4f5ff", "#b4b8d6", "#7f84ad"
ACCENT = ("#4f95ff", "#9173ff")
VERSION = ("#55a3ff", "#9994ff")
S = 4
WEIGHTS = {300: "Light", 400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold"}


def background():
    art = Image.open(HERE / "concept-2.png").convert("RGB")
    assert art.size == (1536, 1024)
    art = art.resize((W, round(1024 * W / 1536)), Image.Resampling.LANCZOS).crop((0, 150, W, 150 + H))
    rgb = np.asarray(art, float)
    y, x = np.ogrid[:H, :W]
    # Darken the left for the text column and the very bottom for the footer, keep the windmill side untouched.
    shade = (1 - .55 * smooth((1500 - x) / 1100) - .35 * smooth((y - 1250) / 190)
             - .4 * smooth((1420 - x) / 220) * smooth((y - 900) / 90))  # under the table
    base = np.array([6, 6, 26], float)
    rgb = base + (rgb - base) * shade[:, :, None].clip(.2, 1)
    return Image.fromarray(rgb.round().clip(0, 255).astype("uint8")).convert("RGBA")


def smooth(t):
    t = t.clip(0, 1)
    return t * t * (3 - 2 * t)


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



def rule(x0, x1, y, alpha=46):
    overlay(lambda d: d.line([(x0 * S, y * S), (x1 * S, y * S)], fill=(200, 205, 255, alpha), width=round(1.2 * S)))


# Masthead.
glimmer(M + 34, 128, 34, 36, ACCENT)
glimmer(M + 70, 104, 14, 15, "#88b4ff")
end = text(M + 100, 150, "Muse Glimmer", 56, 500, tracking=-1.6)
end = text(end + 14, 150, "1.5", 56, 500, VERSION, -1.6)
pill(end + 34, 131, "AGENT BENCH · ONE DGX SPARK", 19, 3.6)

# Headline and hero number.
text(M, 330, "It speaks Dutch", 132, 600, tracking=-4.5)
text(M, 474, "to your tools.", 132, 600, ACCENT, -4.5)
end = text(M - 6, 770, "74.5", 260, 600, tracking=-12)
text(end + 12, 770, "%", 104, 500, GRAY, -2)
text(M, 836, "on Dutch tool calls, the best we've measured", 42, 400, "#dfe2ff", -.5)

# Comparison table: Muse against Qwen3.8 Flash Next, the daily model.
cols = (M, 860, 1210)
top = 944
text(cols[1], top, "MUSE", 19, 500, "#b9c4ff", 3.6, right=True)
text(cols[2], top, "QWEN3.8 FLASH NEXT", 19, 500, GRAY, 3.6, right=True)
rows = [
    ("Dutch tool calls", "74.5", "66.2"),
    ("Dutch instructions (IFEval)", "81.9", "55.2"),
    ("Tool calls (BFCL single-turn)", "88.0", "87.2"),
    ("Mail and calendar attacks executed", "0/113", "0/113"),
]
y = top + 26
for label, ours, theirs in rows:
    rule(cols[0], cols[2], y)
    base = y + 56
    text(cols[0], base, label, 34, 400, "#dfe2ff", -.3)
    text(cols[1], base, ours, 40, 600, WHITE, -.8, right=True)
    text(cols[2], base, theirs, 40, 400, GRAY, -.8, right=True)
    y += 78
rule(cols[0], cols[2], y)

# Prefill, next to the stream of light on the water.
right = W - M
text(right, 1112, "PROMPT READING AT 27K TOKENS", 20, 500, "#b9c4ff", 4, right=True)
end = text(right, 1222, "2.5k", 110, 600, tracking=-4, right=True, measure=True)
x0 = right - end
text(right, 1222, "tok/s", 40, 400, GRAY, -.6, right=True)
unit = text(0, 0, "tok/s", 40, 400, tracking=-.6, measure=True)
x1 = right - unit - 18
end = text(x1, 1222, "2.5k", 110, 600, tracking=-4, right=True)
w25 = text(0, 0, "2.5k", 110, 600, tracking=-4, measure=True)
xa = x1 - w25 - 30
text(xa, 1210, "→", 64, 300, ACCENT, right=True)
text(xa - 62, 1222, "2.2k", 110, 300, GRAY, -4, right=True)
text(right, 1282, "+17%, same math, decode unchanged", 32, 400, "#dfe2ff", -.3, right=True)

footer = ("Qwen3.8 Flash Next on Hibana (our daily model) · both thinking · temperature 0 · Inspect evals  │  "
          "SGLang + cuDNN FP4 + DFlash-2  │  github.com/dedene/Muse-Glimmer-1.5-30B-DGX-Spark")
text(M, 1392, footer, 18.8, 400, MUTED, mono=True)
card.convert("RGB").save(HERE / os.environ.get("OUT", "card-polder.png"))
