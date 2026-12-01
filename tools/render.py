#!/usr/bin/env python3
"""Paint the entry picture: a ginger kitten peeking over the rim of a knitted teacup.

Everything is drawn procedurally with Pillow + numpy -- no source photographs and
no model weights.  The picture is composed in a 1024-unit design space, painted at
3x that resolution, then downscaled with LANCZOS so every stroke edge lands soft.

    python3 tools/render.py           # writes entry.png + preview_300.png

Only this script needs Pillow/numpy; the entry program (main.py) just emits the
bytes this script produced.
"""

import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

# ---------------------------------------------------------------- canvas setup

SS = 3                      # supersample factor
FINAL = 1024                # delivered size
S = FINAL * SS              # painting size
SEED = 20261201

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def u(v):
    """Design units (1024 space) -> painting pixels."""
    return v * SS


def blank():
    return Image.new("RGBA", (S, S), (0, 0, 0, 0))


def maskimg(v=0):
    return Image.new("L", (S, S), v)


def blur(img, r):
    return img.filter(ImageFilter.GaussianBlur(u(r)))


def lerp(a, b, t):
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return a + (b - a) * t


def mix(c1, c2, t):
    return (
        int(round(lerp(c1[0], c2[0], t))),
        int(round(lerp(c1[1], c2[1], t))),
        int(round(lerp(c1[2], c2[2], t))),
    )


def jitter_color(c, rng, amt=7, warm=0.0):
    return (
        max(0, min(255, int(c[0] + rng.uniform(-amt, amt) + warm))),
        max(0, min(255, int(c[1] + rng.uniform(-amt, amt)))),
        max(0, min(255, int(c[2] + rng.uniform(-amt, amt) - warm))),
    )


def grad(fn, n=320):
    """Build a smooth RGB field cheaply at low res, then upscale."""
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32)
    x = (xs + 0.5) / n * 1024.0
    y = (ys + 0.5) / n * 1024.0
    rgb = fn(x, y)
    arr = np.clip(np.dstack(rgb), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB").resize((S, S), Image.BICUBIC)


def solid(color):
    return Image.new("RGB", (S, S), color)


def paint(canvas, rgb, m, opacity=1.0):
    """Composite an RGB field onto the canvas through mask `m`."""
    if opacity < 1.0:
        m = m.point(lambda v, o=opacity: int(v * o))
    layer = rgb.copy()
    layer.putalpha(m)
    canvas.alpha_composite(layer)


def clip(layer, m):
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), m))
    return layer


# ------------------------------------------------------------------- geometry

def blob(cx, cy, rx, ry, radial=None, n=260, rot=0.0):
    """Closed polygon from a polar radius function -- organic silhouettes."""
    pts = []
    ca, sa = math.cos(rot), math.sin(rot)
    for i in range(n):
        t = 2.0 * math.pi * i / n
        m = 1.0 if radial is None else radial(t)
        dx = rx * math.cos(t) * m
        dy = ry * math.sin(t) * m
        pts.append((u(cx + dx * ca - dy * sa), u(cy + dx * sa + dy * ca)))
    return pts


def bez(p0, p1, p2, n=40):
    out = []
    for i in range(n + 1):
        t = i / n
        k = 1.0 - t
        out.append((
            k * k * p0[0] + 2 * k * t * p1[0] + t * t * p2[0],
            k * k * p0[1] + 2 * k * t * p1[1] + t * t * p2[1],
        ))
    return out


def stroke(d, pts, w0, w1, color, alpha=255, caps=True):
    """A tapered painterly stroke along `pts` (design units)."""
    n = len(pts) - 1
    if n < 1:
        return
    col = (color[0], color[1], color[2], alpha)
    for i in range(n):
        t = i / n
        w = u(lerp(w0, w1, t))
        wi = max(1, int(round(w)))
        a = (u(pts[i][0]), u(pts[i][1]))
        b = (u(pts[i + 1][0]), u(pts[i + 1][1]))
        d.line([a, b], fill=col, width=wi)
        if caps and wi > 2:
            r = wi / 2.0
            d.ellipse([a[0] - r, a[1] - r, a[0] + r, a[1] + r], fill=col)


def hair(d, x, y, ang, length, w, color, alpha=255, curl=0.0, segs=5):
    """One slightly curving fur strand."""
    pts = [(x, y)]
    cx, cy, a = x, y, ang
    step = length / segs
    for _ in range(segs):
        a += curl
        cx += math.cos(a) * step
        cy += math.sin(a) * step
        pts.append((cx, cy))
    stroke(d, pts, w, w * 0.18, color, alpha)


# ------------------------------------------------------------------- palette

BG_TOP = (247, 228, 213)
BG_BOT = (222, 192, 182)
BG_WARM = (255, 243, 226)

FUR_SHADOW = (150, 85, 56)
FUR_MID = (226, 146, 86)
FUR_LIGHT = (246, 190, 131)
FUR_HI = (255, 228, 189)
CREAM = (252, 238, 220)
CREAM_SH = (214, 184, 166)
STRIPE = (154, 88, 52)

EYE_DARK = (18, 54, 62)
IRIS_DEEP = (26, 104, 116)
IRIS_MID = (62, 166, 171)
IRIS_LIGHT = (150, 222, 214)

NOSE = (240, 158, 158)
NOSE_DEEP = (206, 115, 122)
BLUSH = (240, 150, 140)

CUP_DARK = (118, 138, 156)
CUP_LIGHT = (221, 232, 234)

# head / face layout (design units)
HX, HY = 506.0, 392.0
HRX, HRY = 252.0, 234.0
TILT = math.radians(-8.0)

EYE_DX, EYE_Y = 80.0, 420.0
EYE_RX, EYE_RY = 66.0, 71.0
NOSE_X, NOSE_Y = 506.0, 524.0

CUP_CX, CUP_RIM_Y = 506.0, 774.0
CUP_RX, CUP_RY = 318.0, 72.0
CUP_BOT_Y = 1046.0

LIGHT = (-0.62, -0.78)      # light comes from the upper left


def head_radial(t):
    """Chubby kitten skull: slightly flat top, full cheeks."""
    s = math.sin(t)
    c = math.cos(t)
    m = 1.0
    m += 0.050 * max(0.0, s) ** 1.3 * (0.55 + 0.45 * abs(c))   # cheek fullness
    m -= 0.035 * max(0.0, -s) ** 2.0                           # flatter crown
    m += 0.012 * math.cos(3 * t)
    return m


def rot_about(x, y, cx, cy, ang):
    dx, dy = x - cx, y - cy
    ca, sa = math.cos(ang), math.sin(ang)
    return (cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)


def shade(x, y, cx, cy, rx, ry):
    """Soft key light from the upper left -> 0 shadow .. 1 lit.

    Deliberately not a physical sphere: a true lambert falls to black right at
    the silhouette, which draws a dark ring around the head and kills the fluff.
    """
    nx = (x - cx) / rx
    ny = (y - cy) / ry
    d2 = min(1.0, nx * nx + ny * ny)
    dot = nx * LIGHT[0] + ny * LIGHT[1]          # +1 facing the light
    lam = 0.5 + 0.5 * dot
    rim = max(0.0, dot) * d2 ** 2                 # warm light grazing the edge
    v = 0.05 + 0.80 * lam + 0.10 * (1.0 - d2) + 0.22 * rim
    return max(0.0, min(1.0, v))


# ------------------------------------------------------------------ elements

def paint_background(canvas, rng):
    def f(x, y):
        v = y / 1024.0
        r = BG_TOP[0] + (BG_BOT[0] - BG_TOP[0]) * v
        g = BG_TOP[1] + (BG_BOT[1] - BG_TOP[1]) * v
        b = BG_TOP[2] + (BG_BOT[2] - BG_TOP[2]) * v
        # warm glow behind the kitten's head, upper left
        d = np.sqrt((x - 360.0) ** 2 + (y - 300.0) ** 2) / 720.0
        gl = np.clip(1.0 - d, 0.0, 1.0) ** 1.6
        r = r + (BG_WARM[0] - r) * gl * 0.95
        g = g + (BG_WARM[1] - g) * gl * 0.95
        b = b + (BG_WARM[2] - b) * gl * 0.95
        return r, g, b

    paint(canvas, grad(f), maskimg(255))

    # out-of-focus bokeh: a few warm discs, heavily blurred
    bl = blank()
    d = ImageDraw.Draw(bl)
    for _ in range(9):
        bx = rng.choice([rng.uniform(20, 210), rng.uniform(810, 1004)])
        by = rng.uniform(20, 520)
        br = rng.uniform(44, 96)
        a = int(rng.uniform(12, 26))
        c = mix((255, 248, 232), (250, 222, 204), rng.random())
        d.ellipse([u(bx - br), u(by - br), u(bx + br), u(by + br)], fill=c + (a,))
    canvas.alpha_composite(blur(bl, 30))


def cup_half_width(y):
    """Cup silhouette half-width at a given height."""
    t = (y - CUP_RIM_Y) / (CUP_BOT_Y - CUP_RIM_Y)
    t = max(0.0, min(1.0, t))
    # gentle belly then tuck in to the base
    return CUP_RX * (1.0 - 0.26 * t ** 1.5) * (1.0 - 0.10 * t ** 4)


def cup_body_polygon():
    """The cup runs off the bottom edge of the frame, so no base is drawn."""
    pts = []
    ys = [CUP_RIM_Y + (1070.0 - CUP_RIM_Y) * i / 40.0 for i in range(41)]
    for y in ys:                      # left wall, top -> bottom
        pts.append((CUP_CX - cup_half_width(y), y))
    for y in reversed(ys):            # right wall, bottom -> top
        pts.append((CUP_CX + cup_half_width(y), y))
    # front lip of the rim
    for i in range(41):
        a = -math.pi * i / 40.0
        pts.append((CUP_CX + CUP_RX * math.cos(a), CUP_RIM_Y - CUP_RY * math.sin(a)))
    return [(u(x), u(y)) for x, y in pts]


def glaze(x, y):
    """Glazed ceramic: a soft specular band on the left, bounce light right."""
    nx = (x - CUP_CX) / CUP_RX
    ny = (y - CUP_RIM_Y) / 300.0
    v = 0.56 - 0.50 * nx
    v = v + 0.30 * np.exp(-(((nx + 0.46) / 0.26) ** 2))      # key highlight
    v = v + 0.26 * np.exp(-(((nx - 0.93) / 0.13) ** 2))      # rim bounce
    v = v - 0.26 * np.clip(ny, 0.0, 2.0) ** 1.2              # falls off downward
    v = np.clip(v, 0.0, 1.0)
    r = CUP_DARK[0] + (CUP_LIGHT[0] - CUP_DARK[0]) * v
    g = CUP_DARK[1] + (CUP_LIGHT[1] - CUP_DARK[1]) * v
    b = CUP_DARK[2] + (CUP_LIGHT[2] - CUP_DARK[2]) * v
    warm = 20.0 * np.clip(ny - 0.2, 0.0, 1.0)                # warmth off the table
    return r + warm, g + warm * 0.55, b - warm * 0.2


def paint_cup_back(canvas):
    """The far side of the rim, visible behind the kitten."""
    m = maskimg()
    d = ImageDraw.Draw(m)
    outer = [(u(CUP_CX + CUP_RX * 0.998 * math.cos(math.pi * i / 60.0)),
              u(CUP_RIM_Y - CUP_RY * 1.04 * math.sin(math.pi * i / 60.0)))
             for i in range(61)]
    inner = [(u(CUP_CX + (CUP_RX - 32.0) * math.cos(math.pi * i / 60.0)),
              u(CUP_RIM_Y - (CUP_RY - 16.0) * math.sin(math.pi * i / 60.0)))
             for i in range(60, -1, -1)]
    d.polygon(outer + inner, fill=255)
    m = blur(m, 0.8)
    paint(canvas, grad(lambda x, y: glaze(x, y - 40.0)), m)

    # thin bright line where the glaze catches the light on the far lip
    bl = blank()
    dd = ImageDraw.Draw(bl)
    arc = [(CUP_CX + (CUP_RX - 16.0) * math.cos(math.pi * i / 60.0),
            CUP_RIM_Y - (CUP_RY - 5.0) * math.sin(math.pi * i / 60.0))
           for i in range(61)]
    stroke(dd, arc, 5.0, 5.0, mix(CUP_LIGHT, (255, 255, 255), 0.55), 150)
    canvas.alpha_composite(clip(blur(bl, 1.4), m))


def handle_mask():
    """A ring of ceramic on the right, minus whatever the cup body covers."""
    hx, hy, rx, ry, th = 802.0, 886.0, 98.0, 110.0, 36.0
    ring = maskimg()
    dr = ImageDraw.Draw(ring)
    dr.ellipse([u(hx - rx), u(hy - ry), u(hx + rx), u(hy + ry)], fill=255)
    dr.ellipse([u(hx - rx + th), u(hy - ry + th), u(hx + rx - th), u(hy + ry - th)],
               fill=0)
    cut = maskimg()
    ImageDraw.Draw(cut).rectangle([0, 0, u(hx - rx * 0.30), S], fill=255)
    ring = ImageChops.subtract(ring, cut)
    return blur(ring, 1.0)


def paint_cup_front(canvas, rng):
    body = maskimg()
    ImageDraw.Draw(body).polygon(cup_body_polygon(), fill=255)
    body = blur(body, 0.8)

    cl = blank()                       # the cup is nearer the lens: paint it on
    ceramic = grad(glaze)              # its own layer and take the edge off

    # handle first, so the body's edge sits over the join
    hm = handle_mask()
    paint(cl, grad(lambda x, y: glaze(x - 150.0, y - 180.0)), hm)
    hl = blank()
    ImageDraw.Draw(hl).arc([u(802 - 98 + 9), u(886 - 110 + 9), u(802 + 98 - 9),
                            u(886 + 110 - 9)], -70, 30,
                           fill=(255, 255, 255, 130), width=u(6))
    cl.alpha_composite(clip(blur(hl, 2.2), hm))

    paint(cl, ceramic, body)

    # the glaze's long vertical highlight and the cool bounce down the right edge
    sp = maskimg()
    ImageDraw.Draw(sp).ellipse([u(CUP_CX - 196), u(CUP_RIM_Y + 36),
                                u(CUP_CX - 116), u(CUP_RIM_Y + 290)], fill=255)
    paint(cl, solid((255, 255, 255)), clip_mask_blur(sp, body, 13.0), 0.40)
    sp = maskimg()
    ImageDraw.Draw(sp).ellipse([u(CUP_CX + 232), u(CUP_RIM_Y + 54),
                                u(CUP_CX + 322), u(CUP_RIM_Y + 300)], fill=255)
    paint(cl, solid(mix(CUP_LIGHT, (255, 236, 214), 0.5)),
          clip_mask_blur(sp, body, 17.0), 0.34)

    # shadow the kitten casts down into the cup
    sh = maskimg()
    ImageDraw.Draw(sh).ellipse([u(CUP_CX - 300), u(CUP_RIM_Y + 30),
                                u(CUP_CX + 300), u(CUP_RIM_Y + 210)], fill=130)
    paint(cl, solid(mix(CUP_DARK, (44, 56, 70), 0.45)),
          clip_mask_blur(sh, body, 24.0), 0.34)

    # front lip: a band of brighter glaze with a crisp light line on top
    rimmask = maskimg()
    dr = ImageDraw.Draw(rimmask)
    top = [(u(CUP_CX + CUP_RX * 1.012 * math.cos(math.pi * i / 70.0)),
            u(CUP_RIM_Y - CUP_RY * 1.05 * math.sin(math.pi * i / 70.0)))
           for i in range(71)]
    bot = [(u(CUP_CX + CUP_RX * 0.90 * math.cos(-math.pi * i / 70.0)),
            u(CUP_RIM_Y - CUP_RY * 0.90 * math.sin(-math.pi * i / 70.0) + 25.0))
           for i in range(70, -1, -1)]
    dr.polygon(top + bot, fill=255)
    rimmask = blur(rimmask, 0.8)
    paint(cl, grad(lambda x, y: glaze(x, y - 150.0)), rimmask)

    bl = blank()
    dd = ImageDraw.Draw(bl)
    arc = [(CUP_CX + (CUP_RX - 5.0) * math.cos(-math.pi * i / 70.0),
            CUP_RIM_Y - (CUP_RY - 3.0) * math.sin(-math.pi * i / 70.0))
           for i in range(71)]
    stroke(dd, arc, 6.0, 6.0, (255, 255, 255), 170)
    cl.alpha_composite(clip(blur(bl, 1.6), rimmask))

    canvas.alpha_composite(blur(cl, 0.7))
    return body, rimmask


def paint_chest(canvas, rng):
    """Fluffy cream chest between chin and cup rim."""
    CX, CY, CRX, CRY = 506.0, 690.0, 238.0, 152.0
    m = maskimg()
    ImageDraw.Draw(m).polygon(
        blob(CX, CY, CRX, CRY, lambda t: 1.0 + 0.05 * math.cos(2 * t)), fill=255)

    def f(x, y):
        v = np.clip(0.95 - (y - 540.0) / 330.0 - (x - 420.0) / 1500.0, 0.0, 1.0)
        r = CREAM_SH[0] + (CREAM[0] - CREAM_SH[0]) * v
        g = CREAM_SH[1] + (CREAM[1] - CREAM_SH[1]) * v
        b = CREAM_SH[2] + (CREAM[2] - CREAM_SH[2]) * v
        return r, g, b

    paint(canvas, grad(f), m)

    bl = blank()
    d = ImageDraw.Draw(bl)
    for _ in range(2600):
        t = rng.uniform(0, 2 * math.pi)
        r = math.sqrt(rng.random())
        x = CX + CRX * r * math.cos(t)
        y = CY + CRY * r * math.sin(t)
        if y > 760:
            continue
        ang = math.atan2(y - 520.0, x - CX) + rng.uniform(-0.5, 0.5)
        lf = np.clip(0.95 - (y - 540.0) / 330.0 - (x - 420.0) / 1500.0, 0.0, 1.0)
        base = mix(CREAM_SH, (255, 253, 247), float(lf))
        c = jitter_color(base, rng, 8)
        hair(d, x, y, ang, rng.uniform(16, 34), rng.uniform(1.6, 3.4), c,
             int(rng.uniform(70, 150)), curl=rng.uniform(-0.09, 0.09))
    # ginger bib markings at the shoulders
    for _ in range(520):
        side = -1 if rng.random() < 0.5 else 1
        x = CX + side * rng.uniform(140, 238)
        y = rng.uniform(600, 756)
        ang = math.atan2(y - 520.0, x - CX) + rng.uniform(-0.4, 0.4)
        c = jitter_color(mix(FUR_LIGHT, FUR_MID, rng.random()), rng, 8)
        hair(d, x, y, ang, rng.uniform(18, 36), rng.uniform(2.0, 3.6), c,
             int(rng.uniform(50, 120)), curl=rng.uniform(-0.08, 0.08))
    canvas.alpha_composite(clip(bl, m))

    # fluff escaping the silhouette
    bl = blank()
    d = ImageDraw.Draw(bl)
    for _ in range(1500):
        t = rng.uniform(-math.pi, 0.5)
        rr = 1.0 + rng.uniform(-0.06, 0.02)
        x = CX + CRX * rr * math.cos(t)
        y = CY + CRY * rr * math.sin(t)
        if y > 766:
            continue
        ang = math.atan2(y - CY, (x - CX) * 1.3) + rng.uniform(-0.35, 0.35)
        c = jitter_color(mix(CREAM, (255, 255, 252), rng.random()), rng, 6)
        hair(d, x, y, ang, rng.uniform(7, 20), rng.uniform(1.4, 2.6), c,
             int(rng.uniform(45, 125)), curl=rng.uniform(-0.12, 0.12))
    canvas.alpha_composite(bl)


def ear_polygon(side):
    """side=-1 viewer-left (perked up), side=+1 viewer-right (tip flopped over)."""
    if side < 0:
        pts = (bez((294, 304), (252, 216), (266, 120), 26)
               + bez((266, 120), (350, 164), (458, 198), 26)
               + bez((458, 198), (374, 262), (294, 304), 14))
    else:
        # not a mirror image: a touch smaller and tipped further out
        pts = (bez((718, 302), (756, 216), (750, 134), 26)
               + bez((750, 134), (668, 172), (554, 202), 26)
               + bez((554, 202), (642, 260), (718, 302), 14))
    return pts


def paint_ears(canvas, rng):
    for side in (-1, 1):
        # the ears rotate with the skull, which is what makes the tilt read
        pts = [rot_about(x, y, HX, HY, TILT) for x, y in ear_polygon(side)]
        m = maskimg()
        ImageDraw.Draw(m).polygon([(u(x), u(y)) for x, y in pts], fill=255)
        m = blur(m, 1.6)

        def f(x, y, side=side):
            nx = (x - HX) / (HRX * 1.55)
            ny = (y - (HY - 70.0)) / (HRY * 1.60)
            lam = 0.5 + 0.5 * (nx * LIGHT[0] + ny * LIGHT[1])
            v = np.clip(0.04 + 0.86 * lam, 0.0, 1.0)
            r = FUR_SHADOW[0] + (FUR_HI[0] - FUR_SHADOW[0]) * v
            g = FUR_SHADOW[1] + (FUR_HI[1] - FUR_SHADOW[1]) * v
            b = FUR_SHADOW[2] + (FUR_HI[2] - FUR_SHADOW[2]) * v
            return r, g, b

        paint(canvas, grad(f), m)

        # inner ear
        inner = maskimg()
        if side < 0:
            ip = bez((312, 286), (280, 212), (290, 144), 20) + \
                 bez((290, 144), (352, 182), (432, 208), 20) + \
                 bez((432, 208), (372, 250), (312, 286), 10)
        else:
            ip = bez((704, 284), (730, 212), (726, 156), 20) + \
                 bez((726, 156), (664, 190), (582, 212), 20) + \
                 bez((582, 212), (646, 250), (704, 284), 10)
        ip = [rot_about(x, y, HX, HY, TILT) for x, y in ip]
        ImageDraw.Draw(inner).polygon([(u(x), u(y)) for x, y in ip], fill=255)
        inner = blur(inner, 3.0)
        paint(canvas, grad(lambda x, y: (
            np.full_like(x, 228.0) - 0.014 * y,
            np.full_like(x, 170.0) - 0.030 * y,
            np.full_like(x, 166.0) - 0.022 * y)), inner, 0.80)

        # ear fuzz
        bl = blank()
        d = ImageDraw.Draw(bl)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        for _ in range(1400):
            x = rng.uniform(x0, x1)
            y = rng.uniform(y0, y1)
            ang = (math.atan2(y - (HY - 40.0), x - HX) + rng.uniform(-0.5, 0.5)
                   - (0.4 if side > 0 else 0.0))
            nx = (x - HX) / (HRX * 1.55)
            ny = (y - (HY - 70.0)) / (HRY * 1.60)
            v = max(0.0, min(1.0, 0.04 + 0.86 * (0.5 + 0.5 * (nx * LIGHT[0] + ny * LIGHT[1]))))
            c = jitter_color(mix(FUR_SHADOW, FUR_HI, v), rng, 9)
            hair(d, x, y, ang + math.pi, rng.uniform(10, 28), rng.uniform(1.5, 3.0),
                 c, int(rng.uniform(55, 130)), curl=rng.uniform(-0.1, 0.1))
        canvas.alpha_composite(clip(bl, m))

        # tufts past the edge
        bl = blank()
        d = ImageDraw.Draw(bl)
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        for _ in range(1800):
            i = rng.randrange(len(pts) - 1)
            t = rng.random()
            x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t
            y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t
            nx, ny = x - mx, y - my
            n = math.hypot(nx, ny) or 1.0
            ang = math.atan2(ny / n, nx / n) + rng.uniform(-0.55, 0.55)
            x -= nx / n * rng.uniform(0.0, 9.0)
            y -= ny / n * rng.uniform(0.0, 9.0)
            c = jitter_color(mix(FUR_LIGHT, FUR_HI, rng.random()), rng, 8)
            hair(d, x, y, ang, rng.uniform(7, 21), rng.uniform(1.3, 2.4), c,
                 int(rng.uniform(60, 165)), curl=rng.uniform(-0.12, 0.12))
        canvas.alpha_composite(bl)


def paint_head(canvas, rng):
    m = maskimg()
    # a slightly irregular outline keeps the skull from reading as a pasted disc
    wob = [rng.uniform(-0.014, 0.010) for _ in range(9)]

    def hr(t):
        w = sum(wob[k] * math.sin((k + 2) * t + k * 1.7) for k in range(9))
        return head_radial(t) * (1.0 + w)

    ImageDraw.Draw(m).polygon(blob(HX, HY, HRX, HRY, hr, rot=TILT), fill=255)
    m = blur(m, 2.6)        # the base fill must not show an edge of its own

    def f(x, y):
        nx = (x - HX) / HRX
        ny = (y - HY) / HRY
        d2 = np.clip(nx * nx + ny * ny, 0.0, 1.0)
        dot = nx * LIGHT[0] + ny * LIGHT[1]
        lam = 0.5 + 0.5 * dot
        rim = np.clip(dot, 0.0, 1.0) * d2 ** 2
        v = np.clip(0.05 + 0.80 * lam + 0.10 * (1.0 - d2) + 0.22 * rim, 0.0, 1.0)
        r = FUR_SHADOW[0] + (FUR_HI[0] - FUR_SHADOW[0]) * v
        g = FUR_SHADOW[1] + (FUR_HI[1] - FUR_SHADOW[1]) * v
        b = FUR_SHADOW[2] + (FUR_HI[2] - FUR_SHADOW[2]) * v
        return r, g, b

    paint(canvas, grad(f), m)

    bl = blank()
    d = ImageDraw.Draw(bl)
    # body fur: strokes flowing outward from the brow
    for _ in range(5200):
        t = rng.uniform(0, 2 * math.pi)
        r = math.sqrt(rng.random())
        x = HX + HRX * 1.0 * r * math.cos(t)
        y = HY + HRY * 1.0 * r * math.sin(t)
        ang = math.atan2(y - (HY - 140.0), (x - HX) * 0.85) + rng.uniform(-0.38, 0.38)
        lf = shade(x, y, HX, HY, HRX, HRY)
        base = mix(FUR_SHADOW, FUR_HI, lf)
        c = jitter_color(base, rng, 9, warm=rng.uniform(-3, 7))
        hair(d, x, y, ang, rng.uniform(16, 38), rng.uniform(1.6, 3.6), c,
             int(rng.uniform(55, 135)), curl=rng.uniform(-0.1, 0.1))
    # cream muzzle / brow / chin lightening
    for cx0, cy0, rx0, ry0, n0 in ((506, 540, 152, 104, 1900),
                                   (506, 352, 128, 66, 700)):
        for _ in range(n0):
            t = rng.uniform(0, 2 * math.pi)
            r = math.sqrt(rng.random())
            x = cx0 + rx0 * r * math.cos(t)
            y = cy0 + ry0 * r * math.sin(t)
            ang = math.atan2(y - (cy0 - 90.0), (x - cx0) * 0.7) + rng.uniform(-0.5, 0.5)
            c = jitter_color(mix(CREAM, (255, 255, 250), rng.random()), rng, 7)
            hair(d, x, y, ang, rng.uniform(12, 28), rng.uniform(1.6, 3.2), c,
                 int(rng.uniform(45, 135)), curl=rng.uniform(-0.1, 0.1))
    # tabby markings: a soft "M" on the brow and a few tapered temple bars
    marks = [
        # the classic "M" on the crown, kept short and soft
        ((506, 226), (506, 268), (506, 310), 1.25),
        ((452, 230), (446, 270), (458, 308), 1.15),
        ((560, 230), (566, 270), (554, 308), 1.15),
        ((404, 252), (392, 288), (408, 326), 1.00),
        ((608, 252), (620, 288), (604, 326), 1.00),
        # temple and cheek bars sweeping back
        ((306, 356), (352, 360), (396, 376), 0.75),
        ((706, 356), (660, 360), (616, 376), 0.75),
        ((300, 424), (344, 432), (382, 450), 0.70),
        ((712, 424), (668, 432), (630, 450), 0.70),
        ((314, 494), (356, 502), (392, 518), 0.55),
        ((698, 494), (656, 502), (620, 518), 0.55),
    ]
    # painted as soft tapered bands rather than clumps of hair, which at this
    # scale only ever looked like smudges of dirt
    bands = blank()
    db = ImageDraw.Draw(bands)
    for p0, p1, p2, amp in marks:
        path = bez(p0, p1, p2, 20)
        c = mix(STRIPE, FUR_MID, 0.30)
        stroke(db, path, 15.0, 4.0, c, int(62 * min(1.0, amp)))
        stroke(db, path[: len(path) // 2], 11.0, 8.0, c, int(34 * min(1.0, amp)))
    bl.alpha_composite(blur(bands, 4.2))
    canvas.alpha_composite(clip(bl, m))

    # silhouette fluff
    bl = blank()
    d = ImageDraw.Draw(bl)
    for _ in range(6000):
        t = rng.uniform(0, 2 * math.pi)
        mm = hr(t) * (1.0 + rng.uniform(-0.10, 0.015))
        x, y = rot_about(HX + HRX * math.cos(t) * mm, HY + HRY * math.sin(t) * mm,
                         HX, HY, TILT)
        ang = math.atan2((y - HY) / HRY, (x - HX) / HRX) + rng.uniform(-0.42, 0.42)
        lf = shade(x, y, HX, HY, HRX, HRY)
        c = jitter_color(mix(FUR_SHADOW, FUR_HI, lf), rng, 9)
        ln = rng.uniform(14, 42) * (0.6 if y > 580 else 1.0)
        hair(d, x, y, ang, ln, rng.uniform(1.4, 3.0), c,
             int(rng.uniform(70, 185)), curl=rng.uniform(-0.14, 0.14))

    # rim light: the key grazes the upper-left fur and lifts it off the ground
    for _ in range(2200):
        t = rng.uniform(math.pi * 0.92, math.pi * 1.86)
        mm = hr(t) * (1.0 + rng.uniform(-0.06, 0.01))
        x, y = rot_about(HX + HRX * math.cos(t) * mm, HY + HRY * math.sin(t) * mm,
                         HX, HY, TILT)
        ang = math.atan2((y - HY) / HRY, (x - HX) / HRX) + rng.uniform(-0.35, 0.35)
        g = math.sin((t - math.pi * 0.92) / (math.pi * 0.94) * math.pi) ** 0.7
        c = jitter_color(mix(FUR_HI, (255, 252, 244), 0.55), rng, 6)
        hair(d, x, y, ang, rng.uniform(12, 30), rng.uniform(1.2, 2.4), c,
             int(rng.uniform(40, 120) * g), curl=rng.uniform(-0.12, 0.12))
    canvas.alpha_composite(bl)
    return m


def paint_face(canvas, rng, headmask):
    # --- eyes.  The whole face group is painted level and the finished layer is
    # rotated by TILT, so the tilt stays consistent across every feature.
    for side in (-1, 1):
        ex, ey = HX + side * EYE_DX, EYE_Y

        # socket shadow
        sm = maskimg()
        ImageDraw.Draw(sm).ellipse([u(ex - EYE_RX * 1.3), u(ey - EYE_RY * 1.28),
                                    u(ex + EYE_RX * 1.3), u(ey + EYE_RY * 1.2)], fill=90)
        paint(canvas, solid(mix(FUR_SHADOW, (120, 70, 52), 0.4)), blur(sm, 9), 0.55)

        # eyeball
        em = maskimg()
        ImageDraw.Draw(em).polygon(
            blob(ex, ey, EYE_RX, EYE_RY, lambda t: 1.0 - 0.05 * max(0.0, -math.sin(t))),
            fill=255)
        paint(canvas, solid((34, 28, 30)), em)

        im = maskimg()
        ImageDraw.Draw(im).ellipse([u(ex - EYE_RX * 0.955), u(ey - EYE_RY * 0.955),
                                    u(ex + EYE_RX * 0.955), u(ey + EYE_RY * 0.955)],
                                   fill=255)
        im = blur(im, 0.6)

        def f(x, y, ex=ex, ey=ey):
            r0 = np.sqrt(((x - ex) / (EYE_RX * 0.93)) ** 2
                         + ((y - ey) / (EYE_RY * 0.93)) ** 2)
            v = np.clip(1.0 - r0 ** 1.5, 0.0, 1.0)
            vy = np.clip((y - (ey - EYE_RY)) / (2 * EYE_RY), 0.0, 1.0)
            a = np.clip(v * 0.55 + vy * 0.75, 0.0, 1.0)
            r = IRIS_DEEP[0] + (IRIS_LIGHT[0] - IRIS_DEEP[0]) * a
            g = IRIS_DEEP[1] + (IRIS_LIGHT[1] - IRIS_DEEP[1]) * a
            b = IRIS_DEEP[2] + (IRIS_LIGHT[2] - IRIS_DEEP[2]) * a
            mid = np.clip(1.0 - abs(a - 0.55) * 2.4, 0.0, 1.0)
            r = r + (IRIS_MID[0] - r) * mid * 0.5
            g = g + (IRIS_MID[1] - g) * mid * 0.5
            b = b + (IRIS_MID[2] - b) * mid * 0.5
            return r, g, b

        paint(canvas, grad(f), im)

        # iris fibres
        bl = blank()
        d = ImageDraw.Draw(bl)
        for _ in range(260):
            a = rng.uniform(0, 2 * math.pi)
            r0 = rng.uniform(0.34, 0.92)
            x0 = ex + EYE_RX * 0.9 * r0 * math.cos(a)
            y0 = ey + EYE_RY * 0.9 * r0 * math.sin(a)
            c = mix(IRIS_LIGHT, IRIS_DEEP, rng.random())
            hair(d, x0, y0, a, rng.uniform(5, 13), rng.uniform(1.0, 2.0), c,
                 int(rng.uniform(30, 85)))
        canvas.alpha_composite(clip(bl, im))

        # limbal ring
        lm = maskimg()
        dl = ImageDraw.Draw(lm)
        dl.ellipse([u(ex - EYE_RX * 0.94), u(ey - EYE_RY * 0.94),
                    u(ex + EYE_RX * 0.94), u(ey + EYE_RY * 0.94)], fill=255)
        dl.ellipse([u(ex - EYE_RX * 0.74), u(ey - EYE_RY * 0.74),
                    u(ex + EYE_RX * 0.74), u(ey + EYE_RY * 0.74)], fill=0)
        paint(canvas, solid(EYE_DARK), blur(lm, 2.2), 0.52)

        # pupil
        pm = maskimg()
        ImageDraw.Draw(pm).ellipse([u(ex - 32), u(ey - 39), u(ex + 32), u(ey + 39)],
                                   fill=255)
        paint(canvas, solid((20, 24, 28)), blur(pm, 0.8))

        # catchlights
        hl = blank()
        dh = ImageDraw.Draw(hl)
        dh.ellipse([u(ex - 34), u(ey - 42), u(ex - 6), u(ey - 14)],
                   fill=(255, 255, 255, 250))
        dh.ellipse([u(ex + 8), u(ey + 14), u(ex + 24), u(ey + 30)],
                   fill=(255, 255, 255, 140))
        canvas.alpha_composite(blur(hl, 0.8))
        gl = blank()
        ImageDraw.Draw(gl).ellipse([u(ex - 40), u(ey - 48), u(ex + 2), u(ey - 6)],
                                   fill=(255, 255, 255, 70))
        canvas.alpha_composite(clip(blur(gl, 4.0), em))
        # reflected bounce at the bottom of the iris
        bm = maskimg()
        ImageDraw.Draw(bm).ellipse([u(ex - 30), u(ey + 10), u(ex + 30), u(ey + 46)],
                                   fill=120)
        paint(canvas, solid(IRIS_LIGHT), clip_mask_blur(bm, im, 5.0), 0.55)

        # upper lid + lashes
        lid = blank()
        dd = ImageDraw.Draw(lid)
        stroke(dd, bez((ex - EYE_RX * 1.02, ey - EYE_RY * 0.34),
                       (ex - EYE_RX * 0.1, ey - EYE_RY * 1.30),
                       (ex + EYE_RX * 1.0, ey - EYE_RY * 0.42), 26),
               7.5, 5.5, (74, 48, 44), 220)
        for k in range(2):
            lx = ex + side * (EYE_RX * (0.66 + 0.20 * k))
            ly = ey - EYE_RY * (0.70 - 0.16 * k)
            stroke(dd, bez((lx, ly), (lx + side * 6, ly - 6),
                           (lx + side * 11, ly - 9), 8),
                   3.0, 1.0, (92, 62, 54), 135)
        canvas.alpha_composite(lid)

    # --- muzzle pads: two soft mounds so the mouth has something to sit on
    for side in (-1, 1):
        px = NOSE_X + side * 40
        pm = maskimg()
        ImageDraw.Draw(pm).ellipse([u(px - 62), u(NOSE_Y + 4), u(px + 62),
                                    u(NOSE_Y + 76)], fill=255)
        paint(canvas, solid((255, 250, 240)), clip_mask_blur(pm, headmask, 11.0), 0.42)
        sm = maskimg()
        ImageDraw.Draw(sm).ellipse([u(px - 58), u(NOSE_Y + 44), u(px + 58),
                                    u(NOSE_Y + 96)], fill=120)
        paint(canvas, solid(mix(FUR_SHADOW, CREAM_SH, 0.5)),
              clip_mask_blur(sm, headmask, 13.0), 0.30)

    # --- nose
    nm = maskimg()
    npts = (bez((NOSE_X - 28, NOSE_Y - 13), (NOSE_X, NOSE_Y - 26), (NOSE_X + 28, NOSE_Y - 13), 16)
            + bez((NOSE_X + 28, NOSE_Y - 13), (NOSE_X + 19, NOSE_Y + 16), (NOSE_X, NOSE_Y + 21), 16)
            + bez((NOSE_X, NOSE_Y + 21), (NOSE_X - 19, NOSE_Y + 16), (NOSE_X - 28, NOSE_Y - 13), 16))
    ImageDraw.Draw(nm).polygon([(u(x), u(y)) for x, y in npts], fill=255)
    nm = blur(nm, 0.7)
    paint(canvas, grad(lambda x, y: (
        NOSE[0] + (NOSE_DEEP[0] - NOSE[0]) * np.clip((y - 540.0) / 36.0, 0, 1),
        NOSE[1] + (NOSE_DEEP[1] - NOSE[1]) * np.clip((y - 540.0) / 36.0, 0, 1),
        NOSE[2] + (NOSE_DEEP[2] - NOSE[2]) * np.clip((y - 540.0) / 36.0, 0, 1))), nm)
    hl = blank()
    ImageDraw.Draw(hl).ellipse([u(NOSE_X - 17), u(NOSE_Y - 12), u(NOSE_X - 2),
                                u(NOSE_Y - 1)], fill=(255, 246, 241, 190))
    canvas.alpha_composite(clip(blur(hl, 1.8), nm))

    # --- mouth
    ml = blank()
    dm = ImageDraw.Draw(ml)
    stroke(dm, bez((NOSE_X, NOSE_Y + 18), (NOSE_X, NOSE_Y + 30), (NOSE_X, NOSE_Y + 36), 8),
           3.6, 3.0, (136, 90, 80), 190)
    stroke(dm, bez((NOSE_X - 1, NOSE_Y + 35), (NOSE_X - 18, NOSE_Y + 54),
                   (NOSE_X - 37, NOSE_Y + 25), 16), 4.2, 2.4, (136, 90, 80), 205)
    stroke(dm, bez((NOSE_X + 1, NOSE_Y + 35), (NOSE_X + 18, NOSE_Y + 54),
                   (NOSE_X + 37, NOSE_Y + 25), 16), 4.2, 2.4, (136, 90, 80), 205)
    canvas.alpha_composite(blur(ml, 0.7))

    # --- blush
    for side in (-1, 1):
        bx = 506 + side * 182
        bm = maskimg()
        ImageDraw.Draw(bm).ellipse([u(bx - 74), u(500 - 40), u(bx + 74), u(500 + 40)],
                                   fill=255)
        paint(canvas, solid(BLUSH), clip_mask_blur(bm, headmask, 18.0), 0.33)

    # --- whiskers
    wl = blank()
    dw = ImageDraw.Draw(wl)
    for side in (-1, 1):
        for k in range(3):
            sx = 506 + side * 56
            sy = 540 + k * 11 - 8
            ex2 = 506 + side * (214 + k * 18)
            ey2 = sy + (k - 1.1) * 40
            cx = (sx + ex2) / 2
            cy = (sy + ey2) / 2 - 24 + k * 8
            stroke(dw, bez((sx, sy), (cx, cy), (ex2, ey2), 26), 3.4, 1.0,
                   (255, 253, 247), int(185 - k * 22))
    canvas.alpha_composite(blur(wl, 0.8))


def clip_mask_blur(m, limit, r):
    return ImageChops.multiply(blur(m, r), limit)


def paw_polygon(cx, cy, w, h):
    """A front paw draped over the rim: domed wrist, three toe lobes beneath."""
    hw, hh = w / 2.0, h / 2.0
    pts = bez((cx - hw, cy + hh * 0.1), (cx - hw * 0.92, cy - hh * 1.28),
              (cx, cy - hh * 1.0), 20)
    pts += bez((cx, cy - hh * 1.0), (cx + hw * 0.92, cy - hh * 1.28),
               (cx + hw, cy + hh * 0.1), 20)
    d = w / 3.15
    r = w / 6.6
    for k in (1, 0, -1):
        xk = cx + k * d
        pts += bez((xk + r, cy + hh * 0.08), (xk + r * 0.9, cy + hh * 1.12),
                   (xk, cy + hh * 1.18), 12)
        pts += bez((xk, cy + hh * 1.18), (xk - r * 0.9, cy + hh * 1.12),
                   (xk - r, cy + hh * 0.08), 12)
    return [(u(x), u(y)) for x, y in pts]


def paint_paws(canvas, rng, rimmask):
    for cx, cy, rx, ry in ((364.0, 764.0, 62.0, 40.0), (646.0, 770.0, 60.0, 39.0)):
        m = maskimg()
        ImageDraw.Draw(m).polygon(paw_polygon(cx, cy, rx * 2.0, ry * 2.0), fill=255)
        m = blur(m, 0.7)

        def f(x, y, cx=cx, cy=cy):
            v = np.clip(0.95 - (y - (cy - ry)) / 110.0 - (x - (cx - rx)) / 420.0, 0.0, 1.0)
            r = CREAM_SH[0] + (255 - CREAM_SH[0]) * v
            g = CREAM_SH[1] + (254 - CREAM_SH[1]) * v
            b = CREAM_SH[2] + (250 - CREAM_SH[2]) * v
            return r, g, b

        # soft shadow the paw casts on the rim
        sh = maskimg()
        ImageDraw.Draw(sh).ellipse([u(cx - rx * 1.05), u(cy - ry * 0.2),
                                    u(cx + rx * 1.05), u(cy + ry * 1.5)], fill=110)
        paint(canvas, solid((96, 112, 104)), clip_mask_blur(sh, rimmask, 7.0), 0.5)

        paint(canvas, grad(f), m)

        bl = blank()
        d = ImageDraw.Draw(bl)
        for _ in range(900):
            t = rng.uniform(0, 2 * math.pi)
            r = math.sqrt(rng.random())
            x = cx + rx * r * math.cos(t)
            y = cy + ry * r * math.sin(t)
            ang = math.atan2(y - (cy - 70.0), (x - cx) * 0.8) + rng.uniform(-0.4, 0.4)
            v = max(0.0, min(1.0, 0.95 - (y - (cy - ry)) / 110.0 - (x - (cx - rx)) / 420.0))
            c = jitter_color(mix(CREAM_SH, (255, 254, 250), v), rng, 7)
            hair(d, x, y, ang, rng.uniform(9, 20), rng.uniform(1.4, 2.6), c,
                 int(rng.uniform(55, 140)), curl=rng.uniform(-0.1, 0.1))
        # creases between the toes
        for k in (-1, 1):
            tx = cx + k * rx * 0.32
            stroke(d, bez((tx, cy - ry * 0.05), (tx + k * 2, cy + ry * 0.5),
                          (tx + k * 4, cy + ry * 0.98), 10), 4.2, 2.4,
                   mix(CREAM_SH, (190, 162, 148), 0.7), 165)
        canvas.alpha_composite(clip(bl, m))

        # fluff over the rim edge
        bl = blank()
        d = ImageDraw.Draw(bl)
        for _ in range(420):
            t = rng.uniform(math.pi * 0.95, math.pi * 2.05)
            x = cx + rx * math.cos(t) * (1.0 + rng.uniform(-0.03, 0.01))
            y = cy + ry * math.sin(t) * (1.0 + rng.uniform(-0.03, 0.01))
            ang = math.atan2((y - cy) / ry, (x - cx) / rx) + rng.uniform(-0.4, 0.4)
            c = jitter_color((255, 252, 246), rng, 6)
            hair(d, x, y, ang, rng.uniform(8, 20), rng.uniform(1.3, 2.3), c,
                 int(rng.uniform(70, 170)), curl=rng.uniform(-0.12, 0.12))
        canvas.alpha_composite(bl)


def paint_occlusion(canvas, headmask):
    """Soft shadows where forms meet: chin on chest, chest into the cup."""
    sh = maskimg()
    d = ImageDraw.Draw(sh)
    d.ellipse([u(312), u(548), u(700), u(700)], fill=140)
    paint(canvas, solid((150, 96, 76)), blur(sh, 20.0), 0.40)

    # warm light bouncing back up off the cup onto the chin
    bo = maskimg()
    ImageDraw.Draw(bo).ellipse([u(368), u(636), u(648), u(748)], fill=140)
    paint(canvas, solid((255, 226, 192)), blur(bo, 22.0), 0.26)


def finish(canvas, rng):
    img = canvas.convert("RGB")

    # bloom
    a = np.asarray(img).astype(np.float32)
    bright = np.clip((a - 196.0) / 59.0, 0.0, 1.0)
    bm = Image.fromarray((bright * 255).astype(np.uint8), "RGB")
    bm = bm.filter(ImageFilter.GaussianBlur(u(9)))
    img = ImageChops.screen(img, Image.eval(bm, lambda v: int(v * 0.26)))

    # vignette + warm grade, computed small and upscaled
    n = 256
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32)
    nx = (xs + 0.5) / n * 2 - 1
    ny = (ys + 0.5) / n * 2 - 1
    r = np.sqrt(nx * nx + ny * ny) / 1.414
    v = np.clip(1.0 - 0.25 * r ** 2.2, 0.0, 1.0)
    vig = Image.fromarray((np.dstack([v, v * 0.998, v * 0.99]) * 255)
                          .astype(np.uint8), "RGB").resize(img.size, Image.BICUBIC)
    img = ImageChops.multiply(img, vig)

    small = img.resize((FINAL, FINAL), Image.LANCZOS)

    a = np.asarray(small).astype(np.float32) / 255.0
    # gentle filmic S-curve, slight warm lift
    a = np.clip(a, 0, 1)
    a = a * a * (3 - 2 * a) * 0.42 + a * 0.58
    a[..., 0] = np.clip(a[..., 0] * 1.018 + 0.006, 0, 1)
    a[..., 2] = np.clip(a[..., 2] * 0.985, 0, 1)
    # saturation nudge
    lum = (a * np.array([0.299, 0.587, 0.114], dtype=np.float32)).sum(-1, keepdims=True)
    a = np.clip(lum + (a - lum) * 1.16, 0, 1)

    out = Image.fromarray((a * 255 + 0.5).astype(np.uint8), "RGB")
    return out


def save_png(img, path, limit=1048576):
    img.save(path, "PNG", optimize=True)
    size = os.path.getsize(path)
    if size <= limit:
        return size
    # fall back to an adaptive palette if the true-colour file is too fat
    for colors in (256, 192, 128):
        q = img.convert("P", palette=Image.ADAPTIVE, colors=colors,
                        dither=Image.FLOYDSTEINBERG)
        q.save(path, "PNG", optimize=True)
        size = os.path.getsize(path)
        if size <= limit:
            break
    return size


def render():
    rng = random.Random(SEED)
    canvas = Image.new("RGBA", (S, S), (0, 0, 0, 255))
    paint_background(canvas, rng)
    paint_cup_back(canvas)
    paint_ears(canvas, rng)
    paint_chest(canvas, rng)
    headmask = paint_head(canvas, rng)
    paint_occlusion(canvas, headmask)
    face = blank()
    paint_face(face, rng, headmask)
    canvas.alpha_composite(face.rotate(-math.degrees(TILT), Image.BICUBIC,
                                       center=(u(HX), u(HY))))
    body, rimmask = paint_cup_front(canvas, rng)
    paint_paws(canvas, rng, rimmask)
    return finish(canvas, rng)


def main():
    out = render()
    path = os.path.join(ROOT, "entry.png")
    size = save_png(out, path)
    out.resize((300, 300), Image.LANCZOS).save(os.path.join(ROOT, "preview_300.png"))
    print("entry.png  %dx%d  %d bytes" % (out.width, out.height, size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
