#!/usr/bin/env python3
"""Adds controller-button glyphs to Voland's shared font (Noto Sans, SIL OFL
1.1 - modification allowed), at the private-use code points titles print.

Titles write button prompts ("[A] Help") as private-use characters of the
system's extended font. Without those glyphs Super Smash Bros. Ultimate
shows its missing-glyph box for every button. The shapes here are Voland's
own: plain discs, pills and crosses, with Noto Sans letters cut out.

Code points: U+E000-E003 and U+E0E0-E0E3 were read out of SSBU's own text
("[E000] to charge", "[E002], or [E003] to jump", "[E0E3] Edit"), as were
the U+E092/E093 arrows ("[E092] Jump [E093] Speed"). The rest of
U+E0E0-E0F0 is the table Switch homebrew prints its key hints with.

    tools/fonts/add-button-glyphs.py platform/web/public/fonts/NotoSans-Regular.ttf

Idempotent: glyphs already present are left alone. Needs fontTools.
"""
import math
import sys

from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

CENTER_Y = 357           # half the cap height: glyphs sit on the line like capitals
RADIUS = 430
RING = 64                # outline thickness of the hollow set
SIDE = 40                # side bearing
KAPPA_STEPS = 8          # quadratic arcs per disc

ABXY = "ABXY"
SHOULDERS = ("L", "R", "ZL", "ZR", "SL", "SR")


def disc(pen, cx, cy, r, clockwise=True):
    """A circle as KAPPA_STEPS quadratic arcs (TrueType outer contours run clockwise)."""
    step = 2 * math.pi / KAPPA_STEPS * (-1 if clockwise else 1)
    off = r / math.cos(math.pi / KAPPA_STEPS)
    at = lambda a, d: (round(cx + d * math.cos(a)), round(cy + d * math.sin(a)))
    pen.moveTo(at(0, r))
    for i in range(KAPPA_STEPS):
        pen.qCurveTo(at((i + 0.5) * step, off), at((i + 1) * step, r))
    pen.closePath()


def polygon(pen, points, clockwise=True):
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]))
    if (area < 0) != clockwise:
        points = points[::-1]
    pen.moveTo(points[0])
    for p in points[1:]:
        pen.lineTo(p)
    pen.closePath()


def pill(pen, left, bottom, right, top, r):
    """A rounded rectangle, clockwise."""
    pen.moveTo((left + r, top))
    pen.lineTo((right - r, top))
    pen.qCurveTo((right, top), (right, top - r))
    pen.lineTo((right, bottom + r))
    pen.qCurveTo((right, bottom), (right - r, bottom))
    pen.lineTo((left + r, bottom))
    pen.qCurveTo((left, bottom), (left, bottom + r))
    pen.lineTo((left, top - r))
    pen.qCurveTo((left, top), (left + r, top))
    pen.closePath()


def cross_points(cx, cy, arm, half):
    return [(cx - half, cy + arm), (cx + half, cy + arm), (cx + half, cy + half), (cx + arm, cy + half),
            (cx + arm, cy - half), (cx + half, cy - half), (cx + half, cy - arm), (cx - half, cy - arm),
            (cx - half, cy - half), (cx - arm, cy - half), (cx - arm, cy + half), (cx - half, cy + half)]


class Builder:
    def __init__(self, font):
        self.font = font
        self.glyphs = font.getGlyphSet()
        self.cmap = font.getBestCmap()

    def text(self, pen, text, cx, cy, scale, cut):
        """Letters centered on (cx, cy): drawn, or cut out of the shape beneath."""
        names = [self.cmap[ord(ch)] for ch in text]
        width = sum(self.glyphs[n].width for n in names) * scale
        x = cx - width / 2
        y = cy - self.font["OS/2"].sCapHeight * scale / 2
        for name in names:
            out = ReverseContourPen(pen) if cut else pen
            recording = DecomposingRecordingPen(self.glyphs)
            self.glyphs[name].draw(recording)
            recording.replay(TransformPen(out, (scale, 0, 0, scale, x, y)))
            x += self.glyphs[name].width * scale

    def face(self, letter, hollow):
        pen, cx = TTGlyphPen(None), SIDE + RADIUS
        disc(pen, cx, CENTER_Y, RADIUS)
        if hollow:
            disc(pen, cx, CENTER_Y, RADIUS - RING, clockwise=False)
        self.text(pen, letter, cx, CENTER_Y, 0.8, cut=not hollow)
        return pen.glyph(), 2 * (SIDE + RADIUS)

    def shoulder(self, letters):
        width = 620 if len(letters) == 1 else 860
        pen = TTGlyphPen(None)
        pill(pen, SIDE, CENTER_Y - 330, SIDE + width, CENTER_Y + 330, 150)
        self.text(pen, letters, SIDE + width / 2, CENTER_Y, 0.7, cut=True)
        return pen.glyph(), width + 2 * SIDE

    def dpad(self, direction=None):
        """The d-pad cross; with a direction, the other arms are hollow."""
        pen, cx = TTGlyphPen(None), SIDE + RADIUS
        arm, half = RADIUS - 10, 150
        polygon(pen, cross_points(cx, CENTER_Y, arm, half))
        if direction:
            polygon(pen, cross_points(cx, CENTER_Y, arm - RING, half - RING), clockwise=False)
            dx, dy = direction
            # the pressed arm, filled again inside its hollow
            inner, tip = half - RING, arm - RING
            polygon(pen, [(cx + dx * a + dy * b, CENTER_Y + dy * a + dx * b)
                          for a, b in ((half, -inner), (half, inner), (tip, inner), (tip, -inner))])
        return pen.glyph(), 2 * (SIDE + RADIUS)

    def sign(self, plus):
        pen, cx = TTGlyphPen(None), SIDE + RADIUS
        disc(pen, cx, CENTER_Y, RADIUS)
        bar, half = 250, 52
        if plus:
            polygon(pen, cross_points(cx, CENTER_Y, bar, half), clockwise=False)
        else:
            polygon(pen, [(cx - bar, CENTER_Y + half), (cx + bar, CENTER_Y + half),
                          (cx + bar, CENTER_Y - half), (cx - bar, CENTER_Y - half)], clockwise=False)
        return pen.glyph(), 2 * (SIDE + RADIUS)

    def arrow(self, up):
        pen, s = TTGlyphPen(None), 1 if up else -1
        w = 520
        polygon(pen, [(SIDE, CENTER_Y - s * 230), (SIDE + w, CENTER_Y - s * 230), (SIDE + w / 2, CENTER_Y + s * 260)])
        return pen.glyph(), w + 2 * SIDE


def wanted(builder):
    """(code point, glyph name, (glyph, advance)) for every glyph of the set."""
    out = []
    for i, letter in enumerate(ABXY):
        out.append((0xE000 + i, f"button{letter}", builder.face(letter, hollow=False)))
        out.append((0xE0A0 + i, f"button{letter}.hollow", builder.face(letter, hollow=True)))
        out.append((0xE0E0 + i, f"button{letter}", None))
    for i, letters in enumerate(SHOULDERS):
        out.append((0xE0E4 + i, f"button{letters}", builder.shoulder(letters)))
        out.append((0xE0A4 + i, f"button{letters}", None))
    out.append((0xE0EA, "buttonDpad", builder.dpad()))
    for i, (name, d) in enumerate((("Up", (0, 1)), ("Down", (0, -1)), ("Left", (-1, 0)), ("Right", (1, 0)))):
        out.append((0xE0EB + i, f"buttonDpad{name}", builder.dpad(d)))
    out.append((0xE0EF, "buttonPlus", builder.sign(True)))
    out.append((0xE0F0, "buttonMinus", builder.sign(False)))
    out.append((0xE092, "arrowUpSolid", builder.arrow(True)))
    out.append((0xE093, "arrowDownSolid", builder.arrow(False)))
    return out


def main(path):
    font = TTFont(path)
    glyf, hmtx = font["glyf"], font["hmtx"]
    have = font.getBestCmap()
    todo = [(c, n, g) for c, n, g in wanted(Builder(font)) if c not in have]
    order = list(font.getGlyphOrder())
    drawn = {}
    for _, name, shape in todo:
        if shape is not None and name not in order:
            order.append(name)
            drawn[name] = shape
    font.setGlyphOrder(order)
    glyf.setGlyphOrder(order)
    for name, (glyph, advance) in drawn.items():
        glyf[name] = glyph
        glyph.recalcBounds(glyf)
        hmtx[name] = (round(advance), glyph.xMin)
    for codepoint, name, _ in todo:
        for table in font["cmap"].tables:
            if table.isUnicode():
                table.cmap[codepoint] = name
    if todo:
        font.save(path)
    print(f"{path}: added {', '.join(f'U+{c:04X}' for c, _, _ in todo) if todo else 'nothing (already present)'}")


if __name__ == "__main__":
    main(sys.argv[1])
