"""
The pygame drawing of the environment, a top-down city drawn from procedural sprites.

Every sprite is drawn once with PIL, supersampled at large sizes and pixel-snapped at small ones, then cached as a
pygame surface keyed by size, colour, heading and state. Numbers on the map use the 3x5 pixel digits below. The static
map (asphalt, hedges, buildings, stations, panel frame) is one cached background. A frame is one background blit plus
cached sprite and text blits.
"""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from gymnasium.error import DependencyNotInstalled

try:
    import pygame
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
except ImportError as e:
    raise DependencyNotInstalled(f'{e.name} is not installed, run `pip install "multi-taxi[render]"`') from e

SS = 4
FONT = str(Path(__file__).parent / 'NK57Monospace-ExtraBold.otf')  # by Ray Larabie, CC0 1.0
INF = float('inf')

TAXI_RGB = {'yellow': (250, 196, 42), 'red': (232, 70, 76), 'white': (244, 243, 238), 'green': (60, 186, 84),
            'cyan': (40, 200, 220), 'blue': (64, 112, 232), 'magenta': (196, 82, 216)}
FUEL_RGB = {'F': (240, 112, 40), 'G': (30, 144, 230)}
ASPHALT = (84, 89, 99)
SIDEWALK = (206, 202, 192)
CURB = (232, 229, 221)
FORECOURT = (222, 224, 226)
HEDGE = (70, 138, 70)
HEDGE_LIGHT = (104, 172, 92)
GRASS = (132, 182, 104)
OUTLINE = (30, 34, 44)
GLASS = (54, 70, 92)
SKIN = (240, 196, 158)
PANEL = (34, 39, 50)
PANEL_ROW = (44, 50, 63)
PANEL_TEXT = (226, 230, 238)
PANEL_DIM = (140, 148, 164)
RED = (226, 60, 60)
ROOFS = [(196, 104, 82), (122, 140, 166), (206, 172, 104), (150, 120, 160), (112, 150, 120)]
WALLS = [(240, 230, 210), (226, 230, 236), (244, 236, 222), (236, 226, 232), (232, 236, 226)]

HEADINGS = ('north', 'east', 'south', 'west')
ROTATE = {'north': None, 'east': Image.Transpose.ROTATE_270, 'south': Image.Transpose.ROTATE_180,
          'west': Image.Transpose.ROTATE_90}


# ------------------------------------------------------------------ colour helpers
def shade(c, f):
    """f < 1 darkens towards black, f > 1 lightens towards white."""
    if f < 1:
        return tuple(int(v * f) for v in c[:3])
    return tuple(int(v + (255 - v) * (f - 1)) for v in c[:3])


def desat(c, k):
    g = 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
    return tuple(int(v * (1 - k) + g * k) for v in c[:3])


def ink(c):
    return OUTLINE if (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) > 150 else (255, 255, 255)


def rgba(c, a=255):
    return (*c[:3], a)


# ------------------------------------------------------------------ drawing helpers
class Pen:
    """Draws on a supersampled RGBA image in coordinates of `unit` final pixels."""

    def __init__(self, w, h, unit=1.0, ss=SS, mode='RGBA'):
        self.w, self.h, self.k, self.ss = w, h, unit * ss, ss
        self.img = Image.new(mode, (round(w * ss), round(h * ss)), (0, 0, 0, 0) if mode == 'RGBA' else (0, 0, 0))
        self.d = ImageDraw.Draw(self.img)
        self.blend = ImageDraw.Draw(self.img, 'RGBA')  # slower, only for translucent fills

    def final(self, size):
        if self.ss == 1:
            return self.img
        if self.img.mode == 'RGB':
            return self.img.resize(size, Image.Resampling.BOX)
        return downsample(self.img, size)

    def _d(self, fill):
        return self.blend if fill is not None and len(fill) == 4 and fill[3] < 255 else self.d

    def _w(self, w):
        return max(1, round(w * self.k)) if w else 0

    def rect(self, x0, y0, x1, y1, fill=None, r=0, outline=None, w=0):
        k = self.k
        box = [x0 * k, y0 * k, x1 * k, y1 * k]
        rr = min(r * k, (box[2] - box[0]) / 2 - 0.5, (box[3] - box[1]) / 2 - 0.5)
        if rr >= 1:
            self._d(fill).rounded_rectangle(box, rr, fill=fill, outline=outline, width=self._w(w))
        else:
            self._d(fill).rectangle(box, fill=fill, outline=outline, width=self._w(w))

    def ellipse(self, cx, cy, rx, ry, fill=None, outline=None, w=0):
        k = self.k
        self._d(fill).ellipse([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k], fill=fill, outline=outline,
                       width=self._w(w))

    def poly(self, pts, fill=None, outline=None, w=0):
        self._d(fill).polygon([(x * self.k, y * self.k) for x, y in pts], fill=fill, outline=outline, width=self._w(w))

    def line(self, pts, fill, w):
        self._d(fill).line([(x * self.k, y * self.k) for x, y in pts], fill=fill, width=self._w(w), joint='curve')
        r = w * self.k / 2  # round caps, skipped when the line is a pixel or two wide
        if r < 1.5:
            return
        for x, y in (pts[0], pts[-1]):
            self._d(fill).ellipse([x * self.k - r, y * self.k - r, x * self.k + r, y * self.k + r], fill=fill)

    def arc(self, cx, cy, r, start, end, fill, w):
        k = self.k
        self.d.arc([(cx - r) * k, (cy - r) * k, (cx + r) * k, (cy + r) * k], start, end, fill=fill,
                   width=self._w(w))

    def layer(self):
        p = Pen.__new__(Pen)
        p.w, p.h, p.k, p.ss = self.w, self.h, self.k, self.ss
        p.img = Image.new('RGBA', self.img.size, (0, 0, 0, 0))
        p.d = p.blend = ImageDraw.Draw(p.img)
        return p

    def over(self, other):
        if self.img.mode == 'RGB':
            self.img.paste(other.img, (0, 0), other.img)
        else:
            self.img.alpha_composite(other.img)


def shadow_of(img, dx, dy, blur, alpha):
    """A soft drop shadow of an RGBA image's alpha, offset by (dx, dy) supersampled pixels."""
    a = img.getchannel('A').point(lambda v: int(v * alpha))
    sh = Image.new('RGBA', img.size, (16, 20, 28, 0))
    sh.putalpha(a)
    if blur:
        sh = sh.filter(ImageFilter.BoxBlur(blur))
    out = Image.new('RGBA', img.size, (0, 0, 0, 0))
    out.paste(sh, (int(dx), int(dy)))
    return out


def downsample(img, size):
    return img.convert('RGBa').resize(size, Image.Resampling.BOX).convert('RGBA')


def to_surface(img):
    return pygame.image.frombytes(img.tobytes(), img.size, 'RGBA')


@lru_cache(None)
def font(px):
    return ImageFont.truetype(FONT, round(0.9 * px))  # its capitals are taller than the layout expects


def put_text(img, text, cx, cy, px, color):
    """Text rendered at final resolution (hinted, crisper than supersampling) centred on (cx, cy)."""
    ImageDraw.Draw(img).text((cx, cy), text, font=font(px), fill=rgba(color), anchor='mm')


# ------------------------------------------------------------------ pixel digits
DIGITS = {  # 3x5 glyphs, drawn by hand for this renderer
    '0': ('111', '101', '101', '101', '111'), '1': ('010', '110', '010', '010', '111'),
    '2': ('111', '001', '111', '100', '111'), '3': ('111', '001', '011', '001', '111'),
    '4': ('101', '101', '111', '001', '001'), '5': ('111', '100', '111', '001', '111'),
    '6': ('111', '100', '111', '101', '111'), '7': ('111', '001', '001', '010', '010'),
    '8': ('111', '101', '111', '101', '111'), '9': ('111', '101', '111', '001', '111'),
}


def digit_scale(h):
    """The integer scale for digits in a box of height h, about 60% of its height, or 0 when they do not fit."""
    return max(1, min(round(h * 0.62 / 5), (h - 4) // 5)) if h >= 7 else 0


def digits_width(text, k):
    return (4 * len(text) - 1) * k


def put_digits(img, text, cx, cy, k, color):
    """Pixel digits at scale k, centred on (cx, cy) and snapped to whole pixels."""
    w, h = digits_width(text, k), 5 * k
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    d = ImageDraw.Draw(img)
    for i, ch in enumerate(text):
        for r, row in enumerate(DIGITS[ch]):
            for c, bit in enumerate(row):
                if bit == '1':
                    x, y = x0 + (4 * i + c) * k, y0 + r * k
                    d.rectangle([x, y, x + k - 1, y + k - 1], fill=rgba(color))


# ------------------------------------------------------------------ taxis
SMALL = 24  # below this many pixels a sprite is drawn pixel-snapped instead of supersampled


def fit_k(text, w, h, round_box=False):
    """The largest digit scale whose text fits a w x h box with a 1 px margin, 0 if none. Circles need more margin."""
    if round_box:
        k = max(1, int(h * 0.62 // 5)) if h >= 9 else 0
    else:
        k = digit_scale(h)
    limit = w * 0.72 if round_box else w - 2
    while k and digits_width(text, k) > limit:
        k -= 1
    return k


def car_pen(s, body, L, W, kind):
    """A north-facing car in a box of s pixels. kind is on, off, dead, crash or ghost."""
    p = Pen(s, s, s)
    top, bot, left, right = 0.5 - L / 2, 0.5 + L / 2, 0.5 - W / 2, 0.5 + W / 2
    y = lambda f: top + f * L  # noqa: E731  position along the car, 0 front, 1 rear
    x = lambda f: left + f * W  # noqa: E731
    lw = 0.012
    if kind in ('dead', 'crash', 'ghost'):
        body = shade(desat(body, 0.6), 0.66)
    dark = shade(body, 0.72)
    for f in (0.2, 0.78):  # wheels
        for x0 in (left - 0.028, right - 0.05):
            p.rect(x0, y(f) - 0.07 * L, x0 + 0.078, y(f) + 0.07 * L, fill=(26, 28, 32), r=0.02)
    p.rect(left, top, right, bot, fill=dark, r=0.3 * W, outline=OUTLINE, w=lw)  # body with darker sills
    p.rect(x(0.09), y(0.015), x(0.91), y(0.985), fill=body, r=0.26 * W)
    p.line([(0.5, y(0.06)), (0.5, y(0.24))], shade(body, 1.18), 0.012)  # hood crease
    p.poly([(x(0.16), y(0.27)), (x(0.84), y(0.27)), (x(0.9), y(0.41)), (x(0.1), y(0.41))], fill=GLASS)
    p.poly([(x(0.24), y(0.29)), (x(0.40), y(0.29)), (x(0.30), y(0.38)), (x(0.18), y(0.38))],
           fill=(120, 144, 170))
    p.rect(x(0.12), y(0.41), x(0.88), y(0.74), fill=shade(body, 1.14), r=0.08, outline=shade(body, 0.85), w=0.008)
    p.poly([(x(0.12), y(0.74)), (x(0.88), y(0.74)), (x(0.82), y(0.84)), (x(0.18), y(0.84))], fill=GLASS)
    for a, b in ((0.03, 0.12), (0.88, 0.97)):  # side windows
        p.rect(x(a), y(0.43), x(b), y(0.72), fill=GLASS, r=0.01)
    for xm in (left - 0.03, right - 0.0):  # mirrors
        p.ellipse(xm + 0.015, y(0.33), 0.025, 0.018, fill=body, outline=OUTLINE, w=0.008)
    # taxi roof sign (the upright ID badge covers it when there is room for digits)
    p.rect(x(0.22), y(0.52), x(0.78), y(0.63), fill=(255, 248, 220), r=0.02, outline=OUTLINE, w=0.008)
    head = (255, 246, 196) if kind in ('on', 'off') else (200, 200, 190)
    for a in (0.1, 0.9):
        p.ellipse(x(a), y(0.035), 0.05, 0.022, fill=head, outline=OUTLINE, w=0.006)
        p.rect(x(a) - 0.045, y(0.965), x(a) + 0.045, y(0.99), fill=(200, 30, 40), r=0.01)
    if kind == 'crash':  # crumpled bonnet, cracked windscreen
        p.line([(x(0.12), top + 0.05), (x(0.3), y(0.12)), (x(0.5), y(0.05)), (x(0.7), y(0.14)), (x(0.88), top + 0.05)],
               OUTLINE, 0.016)
        for (a, b), (c, d) in (((0.5, 0.33), (0.3, 0.29)), ((0.5, 0.33), (0.62, 0.4)), ((0.5, 0.33), (0.76, 0.3)),
                               ((0.5, 0.33), (0.4, 0.41))):
            p.line([(x(a), y(b)), (x(c), y(d))], (230, 236, 244), 0.008)
    return p.img


def small_car(s, body, L, kind):
    """The same car as pixel art for small slots, so it stays crisp instead of blurring."""
    if kind in ('dead', 'crash', 'ghost'):
        body = shade(desat(body, 0.6), 0.66)
    n = min(s, max(6, round(s * L)))
    w = min(s, max(4, round(n * 0.58)))
    x0, y0 = (s - w) // 2, (s - n) // 2
    img = Image.new('RGBA', (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if s < 6:  # no room for details that leave some of the body showing, only a windscreen at the front
        d.rectangle([0, 0, s - 1, s - 1], fill=rgba(body))
        if s > 1:
            img.putpixel((s // 2, 0), rgba(GLASS))
        return img
    wheel = (26, 28, 32, 255)
    for f in (0.18, 0.72):
        yy = y0 + round(f * n)
        d.rectangle([x0 - 1, yy, x0 + w, yy + max(1, n // 7) - 1], fill=wheel)
    d.rectangle([x0, y0, x0 + w - 1, y0 + n - 1], fill=rgba(body), outline=rgba(OUTLINE))
    for cx, cy in ((x0, y0), (x0 + w - 1, y0), (x0, y0 + n - 1), (x0 + w - 1, y0 + n - 1)):
        img.putpixel((cx, cy), (0, 0, 0, 0))
    ws = y0 + max(2, round(0.26 * n))
    d.rectangle([x0 + 1, ws, x0 + w - 2, ws + max(0, n // 9)], fill=rgba(GLASS))  # windscreen
    d.rectangle([x0 + 1, y0 + round(0.78 * n), x0 + w - 2, y0 + round(0.78 * n)], fill=rgba(GLASS))  # rear window
    head = (255, 246, 196, 255) if kind in ('on', 'off') else (200, 200, 190, 255)
    img.putpixel((x0 + 1, y0 + 1), head)
    img.putpixel((x0 + w - 2, y0 + 1), head)
    img.putpixel((x0 + 1, y0 + n - 2), (210, 30, 40, 255))
    img.putpixel((x0 + w - 2, y0 + n - 2), (210, 30, 40, 255))
    return img


def cone_img(s, L, W, ss):
    """Soft headlight beams ahead of a north-facing car."""
    p = Pen(s, s, s, ss)
    top, left, right = 0.5 - L / 2, 0.5 - W / 2, 0.5 + W / 2
    for i, a in enumerate((26, 22, 18)):
        spread = 0.04 + 0.03 * i
        p.poly([(left + 0.02, top + 0.02), (right - 0.02, top + 0.02), (right + spread, top - 0.1 + 0.02 * i),
                (left - spread, top - 0.1 + 0.02 * i)], fill=(255, 244, 190, a))
    return p.img.filter(ImageFilter.BoxBlur(0.015 * s * ss))


@lru_cache(None)
def car_sprite(s, color, heading, kind, L, beams=True):
    small = s < SMALL
    W = L * 0.56
    body = TAXI_RGB[color]
    car = small_car(s, body, L, kind) if small else car_pen(s, body, L, W, kind)
    ss = 1 if small else SS
    cones = cone_img(s, L, W, ss) if kind == 'on' and beams and not small else None
    if kind == 'crash':
        car = car.rotate(-24 if HEADINGS.index(heading) % 2 else 22,
                         Image.Resampling.NEAREST if small else Image.Resampling.BICUBIC)
    if ROTATE[heading] is not None:
        car = car.transpose(ROTATE[heading])
        cones = cones.transpose(ROTATE[heading]) if cones else None
    if kind == 'ghost':
        car.putalpha(car.getchannel('A').point(lambda v: int(v * 0.3)))
        return to_surface(car if small else downsample(car, (s, s)))
    if small:
        out = shadow_of(car, 1, 1, 0, 0.35)
    else:
        out = shadow_of(car, 0.035 * s * SS, 0.045 * s * SS, 0.03 * s * SS, 0.5)
    if cones:
        out.alpha_composite(cones)
    out.alpha_composite(car)
    return to_surface(out if small else downsample(out, (s, s)))


def roof_center(heading, kind, L):
    """Where the roof sign sits, as a fraction of the slot."""
    if kind == 'crash':
        return 0.5, 0.5
    d = 0.065 * L
    return {'north': (0.5, 0.5 + d), 'south': (0.5, 0.5 - d), 'east': (0.5 - d, 0.5), 'west': (0.5 + d, 0.5)}[heading]


@lru_cache(None)
def badge_sprite(h, text, dead):
    """The upright taxi ID on its roof sign, in pixel digits."""
    k = digit_scale(h)
    if not k:
        return None
    w = max(h, digits_width(text, k) + 2 * k + 3)
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    fill = (60, 62, 70) if dead else (255, 250, 228)
    ImageDraw.Draw(img).rounded_rectangle([0, 0, w - 1, h - 1], max(1, h // 4), fill=rgba(fill), outline=rgba(OUTLINE))
    put_digits(img, text, w / 2, h / 2, k, (255, 255, 255) if dead else OUTLINE)
    return to_surface(img)


def disc(d, fill):
    """A filled circle of diameter d, supersampled when large, pixel-snapped when small, a square below 3 px."""
    if d < 3:  # an outline would leave no pixel for the fill
        return Image.new('RGBA', (d, d), rgba(fill))
    ss = 1 if d < 12 else SS
    p = Pen(d, d, d, ss)
    if ss == 1:
        p.d.ellipse([0, 0, d - 1, d - 1], fill=rgba(fill), outline=rgba(OUTLINE))
        return p.img
    p.ellipse(0.5, 0.5, 0.47, 0.47, fill=rgba(fill), outline=rgba(OUTLINE), w=0.08)
    return p.final((d, d))


@lru_cache(None)
def chip_sprite(d, text, color):
    """A round passenger chip in the passenger's colour with its ID."""
    img = disc(d, color)
    k = fit_k(text, d - 1, d, True)
    if k:
        put_digits(img, text, d / 2, d / 2, k, ink(color))
    return to_surface(img)


@lru_cache(None)
def body_spot(s, heading, kind, L):
    """The pixel nearest to the middle of a car's slot that shows the taxi's color."""
    a, b = (np.frombuffer(pygame.image.tobytes(car_sprite(s, color, heading, kind, L), 'RGBA'), np.uint8)
            .reshape(s, s, 4).astype(int) for color in ('red', 'blue'))
    shows = np.abs(a - b)[..., :3].sum(-1) * a[..., 3]
    y, x = np.nonzero(shows * 2 >= shows.max())
    i = np.argmin((2 * x + 1 - s) ** 2 + (2 * y + 1 - s) ** 2)
    return int(x[i]), int(y[i])


def digits_area(badge, text):
    """Where the digits of an ID badge are."""
    k = digit_scale(badge.h)
    area = pygame.Rect(0, 0, digits_width(text, k), 5 * k)
    area.topleft = badge.x + int(round((badge.w - area.w) / 2)), badge.y + int(round((badge.h - area.h) / 2))
    return area


def fit(options, area, own, claims):
    """
    The one of `options`, pairs of a rect and a detail, that costs least, moved to its cheapest place in `area` with at
    least three quarters in `own`. A place costs the sum of the `claims` it touches, pairs of a rect and its cost, and
    one of TAKEN or more is no place. Of equals the earlier option wins, then the place nearest to its rect.
    """
    rects, best, lowest = [rect for rect, _ in claims], None, TAKEN
    for home, detail in options:
        (w, h), part = home.size, home.clip(own)
        if area.contains(home) and 4 * part.w * part.h >= 3 * w * h and home.collidelist(rects) < 0:
            return home, detail
        # every place that leaves at most a quarter of the width and height outside `own`
        x = np.arange(max(area.x, own.x - w // 4), min(area.right, own.right + w // 4) - w + 1)
        y = np.arange(max(area.y, own.y - h // 4), min(area.bottom, own.bottom + h // 4) - h + 1)
        if not len(x) or not len(y):
            continue
        cost = np.zeros((len(y), len(x)), np.int64)
        for i in pygame.Rect(x[0], y[0], len(x) + w - 1, len(y) + h - 1).collidelistall(rects):
            rect, claim = claims[i]
            cost[max(0, rect.y - h + 1 - y[0]):max(0, rect.bottom - y[0]),
                 max(0, rect.x - w + 1 - x[0]):max(0, rect.right - x[0])] += claim
        wide = np.minimum(x + w, own.right) - np.maximum(x, own.x)
        high = np.minimum(y + h, own.bottom) - np.maximum(y, own.y)
        cost[4 * high[:, None] * wide < 3 * w * h] = TAKEN
        if cost.min() < lowest:
            lowest = cost.min()
            rows, cols = np.nonzero(cost == lowest)
            i = (abs(x[cols] - home.x) + abs(y[rows] - home.y)).argmin()
            best = pygame.Rect(x[cols[i]], y[rows[i]], w, h), detail
            if not lowest:
                break
    return best


def chip_options(slot, n):
    """Rows of n rider chips at the top of a slot, from the approved size down to 1 px, then in narrower rows."""
    x, y, s = slot.x, slot.y, slot.w
    sizes = [(d, min(n, s // d)) for d in range(min(s, max(4, round(min(s * 0.21, s * 0.62 / n)))), 0, -1)]
    for d, per_row in sizes + [(1, k) for k in range(min(n, s) - 1, 0, -1)]:
        w = per_row * d
        yield pygame.Rect(round(x + (s - w) / 2), y + round(s * 0.005), w, math.ceil(n / per_row) * d), (d, per_row, n)


def own_space(zone, slots, s, slot):
    """A taxi's slot, stretched to the edges of the zone that no other slot lies towards."""
    (xs, ys), (x, y) = zip(*slots), slot
    left, top = zone.left if x == min(xs) else x, zone.top if y == min(ys) else y
    return pygame.Rect(left, top, (zone.right if x == max(xs) else x + s) - left,
                       (zone.bottom if y == max(ys) else y + s) - top)


def tray_width(h, n):
    """The width of a stuck tray of height h holding n riders."""
    gap = max(1, h // 8)
    return h + n * (h - gap) + gap


@lru_cache(None)
def stuck_sprite(h, riders):
    """Passengers trapped in a dead taxi, as chips in a dark tray behind a padlock. riders is ((id, colour), ...)."""
    gap = max(1, h // 8)
    d = h - 2 * gap
    w = tray_width(h, len(riders))
    ss = 1 if h < 12 else SS
    p = Pen(w, h, h, ss)
    if ss == 1:
        p.d.rounded_rectangle([0, 0, w - 1, h - 1], max(1, h // 3), fill=(52, 20, 24, 240), outline=(255, 255, 255))
    else:
        p.rect(0.03, 0.03, w / h - 0.03, 0.97, fill=(52, 20, 24, 240), r=0.3, outline=(255, 255, 255), w=0.07)
        # padlock shackle and body
        p.arc(0.5, 0.42, 0.17, 180, 360, (255, 255, 255), 0.08)
        p.line([(0.33, 0.42), (0.33, 0.5)], (255, 255, 255), 0.08)
        p.line([(0.67, 0.42), (0.67, 0.5)], (255, 255, 255), 0.08)
        p.rect(0.24, 0.47, 0.76, 0.8, fill=(255, 210, 80), r=0.06)
        p.rect(0.47, 0.56, 0.53, 0.7, fill=(52, 20, 24))
    img = p.final((w, h))
    if ss == 1:  # a 3 px padlock
        lx, ly = h // 2 - 1, h // 2 - 1
        ImageDraw.Draw(img).rectangle([lx, ly, lx + 2, ly + 2], fill=(255, 210, 80, 255))
    out = to_surface(img)
    for i, (pid, color) in enumerate(riders):
        out.blit(chip_sprite(d, str(pid), TAXI_RGB[color]), (h + i * (d + gap), gap))
    return out


@lru_cache(None)
def icon_sprite(d, what):
    """Status icons off (engine off), fuel (out of fuel), steps (out of steps), crash, lock, F and G (fuel type)."""
    bg = {'off': (70, 74, 84), 'fuel': (40, 44, 54), 'steps': (40, 44, 54), 'crash': (40, 44, 54),
          'lock': (52, 20, 24), 'F': FUEL_RGB['F'], 'G': FUEL_RGB['G']}[what]
    ss = 1 if d < 9 else SS
    p = Pen(d, d, d, ss)
    if ss == 1:  # pixel symbols, so no status can pass for a passenger chip
        dr, e = p.d, d - 1
        if what == 'off':  # hollow grey ring
            dr.ellipse([0, 0, e, e], fill=(40, 44, 54, 255), outline=(190, 196, 210, 255))
        elif what == 'fuel':  # red X on dark
            dr.rectangle([0, 0, e, e], fill=(30, 30, 36, 255))
            dr.line([(0, 0), (e, e)], fill=rgba(RED), width=max(1, d // 4))
            dr.line([(0, e), (e, 0)], fill=rgba(RED), width=max(1, d // 4))
        elif what == 'steps':  # orange hourglass on dark
            dr.rectangle([0, 0, e, e], fill=(30, 30, 36, 255))
            dr.polygon([(0, 0), (e, 0), (0, e), (e, e)], fill=(255, 160, 40, 255))
        elif what == 'crash':
            dr.rectangle([0, 0, e, e], fill=(255, 140, 40, 255))
        else:
            dr.rectangle([0, 0, e, e], fill=rgba(bg), outline=(255, 210, 80, 255))
        return to_surface(p.img)
    p.ellipse(0.5, 0.5, 0.47, 0.47, fill=bg, outline=(255, 255, 255), w=0.08)
    wcol = (255, 255, 255)
    if what == 'off':
        p.arc(0.5, 0.54, 0.24, -50, 230, wcol, 0.09)
        p.line([(0.5, 0.2), (0.5, 0.5)], wcol, 0.09)
    elif what == 'fuel':
        p.poly([(0.5, 0.17), (0.71, 0.52), (0.29, 0.52)], fill=wcol)
        p.ellipse(0.5, 0.58, 0.215, 0.215, fill=wcol)
        p.line([(0.22, 0.78), (0.78, 0.22)], RED, 0.11)
    elif what == 'steps':
        p.poly([(0.3, 0.2), (0.7, 0.2), (0.5, 0.5), (0.7, 0.8), (0.3, 0.8), (0.5, 0.5)], fill=(255, 160, 40))
    elif what == 'crash':
        pts = []
        for i in range(16):
            r = 0.36 if i % 2 == 0 else 0.18
            a = math.pi * i / 8
            pts.append((0.5 + r * math.cos(a), 0.5 + r * math.sin(a)))
        p.poly(pts, fill=(255, 150, 40))
    elif what == 'lock':
        p.arc(0.5, 0.42, 0.16, 180, 360, wcol, 0.08)
        p.line([(0.34, 0.42), (0.34, 0.5)], wcol, 0.08)
        p.line([(0.66, 0.42), (0.66, 0.5)], wcol, 0.08)
        p.rect(0.26, 0.47, 0.74, 0.78, fill=(255, 210, 80), r=0.06)
    img = p.final((d, d))
    if what in 'FG' and int(d * 0.66) >= 7:
        put_text(img, what, d / 2, d / 2, int(d * 0.66), wcol)
    return to_surface(img)


@lru_cache(None)
def fuel_bar_sprite(w, h, fuel_type, filled):
    """A fuel gauge in the fuel type's colour. An empty tank is dark red inside an outline of the type's colour."""
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    r = h // 2
    d.rounded_rectangle([0, 0, w - 1, h - 1], r, fill=(26, 30, 38, 235))
    if filled > 0:
        d.rounded_rectangle([0, 0, max(h, filled) - 1, h - 1], r, fill=rgba(FUEL_RGB[fuel_type]))
    else:
        d.rounded_rectangle([0, 0, w - 1, h - 1], r, fill=(110, 20, 26, 255), outline=rgba(FUEL_RGB[fuel_type]),
                            width=max(1, h // 4))
        if h <= 2:  # the outline would cover the whole bar, so it stays at the ends, or goes when they do not fit
            end = 1 if w > 2 else 0
            d.rectangle([end, 0, w - 1 - end, h - 1], fill=(110, 20, 26, 255))
    return to_surface(img)


def gauge(w, fuel, max_fuel):
    """The filled pixels of a w px fuel gauge. Any fuel left fills at least one."""
    return min(w, max(1, round(w * fuel / max_fuel))) if fuel > 0 else 0


@lru_cache(512)  # one pill per number, so the cache is bounded
def pill_sprite(h, text, fg):
    """Steps left on the map, in pixel digits on a dark pill. The digits must fit h."""
    k = digit_scale(h)
    w = max(h, digits_width(text, k) + 2 * k + 4)
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle([0, 0, w - 1, h - 1], h // 2, fill=(26, 30, 38, 235))
    put_digits(img, text, w / 2, h / 2, k, fg)
    return to_surface(img)


@lru_cache(None)
def crash_sprite(s):
    """A burst with smoke drawn under crashed taxis."""
    ss = 1 if s < SMALL else 2
    p = Pen(s, s, s, ss)
    n = 14
    for rad, col in ((0.4, (250, 140, 40, 170)), (0.26, (255, 214, 80, 190))):
        pts = []
        for i in range(2 * n):
            r = rad if i % 2 == 0 else rad * 0.55
            a = math.pi * i / n + 0.2
            pts.append((0.5 + r * math.cos(a), 0.5 + r * math.sin(a)))
        p.poly(pts, fill=col)
    sm = p.layer()
    for cx, cy, r in ((0.3, 0.22, 0.13), (0.42, 0.14, 0.11), (0.58, 0.2, 0.12), (0.7, 0.3, 0.1)):
        sm.ellipse(cx, cy, r, r, fill=(90, 92, 98, 170))
    if ss > 1:
        sm.img = sm.img.filter(ImageFilter.GaussianBlur(0.01 * s * ss))
    p.over(sm)
    return to_surface(p.final((s, s)))


# ------------------------------------------------------------------ passengers and destinations
@lru_cache(None)
def passenger_sprite(b, color, pid, rank):
    """A waiting passenger hailing a taxi, with an ID bubble and optional pickup rank."""
    ss = 1 if b < 16 else SS
    p = Pen(b, b, b, ss)
    c = TAXI_RGB[color]
    fx = 0.6
    if ss == 1:  # pixel figure with legs, body, raised arm and head
        d = p.d
        bx0, bx1 = round(b * 0.47), round(b * 0.73)
        d.rectangle([bx0, round(b * 0.66), bx1, round(b * 0.92)], fill=(46, 52, 66, 255))
        d.rectangle([bx0, round(b * 0.38), bx1, round(b * 0.7)], fill=rgba(c), outline=rgba(OUTLINE))
        d.line([(bx1, round(b * 0.42)), (round(b * 0.86), round(b * 0.16))], fill=rgba(c), width=1)
        hx, hy, hr = round(b * 0.6), round(b * 0.25), max(1, round(b * 0.11))
        d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=rgba(SKIN), outline=rgba(OUTLINE))
        img = p.img
    else:
        sh = p.layer()
        sh.ellipse(0.58, 0.9, 0.2, 0.06, fill=(10, 14, 20, 90))
        p.over(sh)
        for lx in (fx - 0.07, fx + 0.07):
            p.rect(lx - 0.045, 0.66, lx + 0.045, 0.9, fill=(46, 52, 66), r=0.03, outline=OUTLINE, w=0.015)
        p.line([(fx + 0.12, 0.46), (fx + 0.25, 0.2)], OUTLINE, 0.11)
        p.line([(fx + 0.12, 0.46), (fx + 0.25, 0.2)], c, 0.07)
        p.ellipse(fx + 0.255, 0.18, 0.05, 0.05, fill=SKIN, outline=OUTLINE, w=0.015)
        p.line([(fx - 0.13, 0.46), (fx - 0.18, 0.68)], OUTLINE, 0.11)
        p.line([(fx - 0.13, 0.46), (fx - 0.18, 0.68)], c, 0.07)
        p.rect(fx - 0.15, 0.38, fx + 0.15, 0.72, fill=c, r=0.09, outline=OUTLINE, w=0.025)
        p.ellipse(fx, 0.27, 0.12, 0.12, fill=SKIN, outline=OUTLINE, w=0.025)
        p.d.chord([(fx - 0.12) * p.k, 0.15 * p.k, (fx + 0.12) * p.k, 0.39 * p.k], 180, 360, fill=(60, 44, 36))
        img = p.final((b, b))
    out = to_surface(img)
    d = round(b * (0.42 if b >= 36 else 0.52))
    out.blit(chip_sprite(d, str(pid), c), (0, 0))
    if rank:
        r = rank_sprite(round(b * 0.38), rank)
        if r:
            out.blit(r, (0, b - r.get_height()))
    return out


@lru_cache(None)
def pin_sprite(b, color, pid, rank):
    """A destination pin in the passenger's colour with its ID and optional dropoff rank."""
    c = TAXI_RGB[color]
    cy, r = 0.37, 0.31
    if b < 16:  # pixel pin, a disc with a one-pixel tail
        img = Image.new('RGBA', (b, b), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        hr = max(2, round(b * 0.3))
        cx0, cy0 = b // 2, round(b * cy)
        d.polygon([(cx0 - hr + 1, cy0 + 1), (cx0 + hr - 1, cy0 + 1), (cx0, round(b * 0.88))], fill=rgba(c),
                  outline=rgba(OUTLINE))
        d.ellipse([cx0 - hr, cy0 - hr, cx0 + hr, cy0 + hr], fill=rgba(c), outline=rgba(OUTLINE))
        inner = hr * 2 - 1
    else:
        p = Pen(b, b, b)
        g = p.layer()
        g.ellipse(0.5, 0.86, 0.3, 0.1, fill=rgba(c, 120), outline=rgba(shade(c, 0.6), 220), w=0.025)
        p.over(g)
        p.poly([(0.5 - r * 0.8, cy + r * 0.55), (0.5 + r * 0.8, cy + r * 0.55), (0.5, 0.88)], fill=OUTLINE)
        p.ellipse(0.5, cy, r + 0.03, r + 0.03, fill=OUTLINE)
        p.poly([(0.5 - r * 0.75, cy + r * 0.55), (0.5 + r * 0.75, cy + r * 0.55), (0.5, 0.84)], fill=c)
        p.ellipse(0.5, cy, r, r, fill=c)
        p.ellipse(0.5, cy, r * 0.7, r * 0.7, fill=(255, 255, 255))
        img = p.final((b, b))
        inner = r * 1.4 * b
    text = str(pid)
    k = fit_k(text, inner, inner, True)
    if k:
        if b < 16:
            hr = max(2, round(b * 0.3))
            ImageDraw.Draw(img).ellipse([b // 2 - hr + 1, round(b * cy) - hr + 1, b // 2 + hr - 1,
                                         round(b * cy) + hr - 1], fill=(255, 255, 255, 255))
        put_digits(img, text, b / 2, cy * b, k, OUTLINE)
    out = to_surface(img)
    if rank:
        rs = rank_sprite(round(b * 0.38), rank)
        if rs:
            out.blit(rs, (0, b - rs.get_height()))
    return out


@lru_cache(None)
def rank_sprite(d, rank):
    """An order rank, a dark square with the number."""
    text = str(rank)
    k = fit_k(text, d - 2, d - 2)
    if not k:
        return None
    img = Image.new('RGBA', (d, d), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle([0, 0, d - 1, d - 1], max(1, d // 5), fill=(30, 30, 36, 255),
                                          outline=(255, 255, 255, 255))
    put_digits(img, text, d / 2, d / 2, k, (255, 255, 255))
    return to_surface(img)


# ------------------------------------------------------------------ background
def margin(cell):
    return max(3, round(cell * 0.3))


def components(cells, H, W):
    comp, n = {}, 0
    for r in range(H):
        for c in range(W):
            if cells[r][c] == 'X' and (r, c) not in comp:
                stack = [(r, c)]
                comp[(r, c)] = n
                while stack:
                    a, b = stack.pop()
                    for na, nb in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= na < H and 0 <= nb < W and cells[na][nb] == 'X' and (na, nb) not in comp:
                            comp[(na, nb)] = n
                            stack.append((na, nb))
                n += 1
    return comp


def station_shadow(sh, x0, y0, cs):
    sh.rect(x0 + 0.06 * cs, y0 + 0.06 * cs, x0 + 0.99 * cs, y0 + 0.48 * cs, fill=(10, 14, 20, 80), r=0.03 * cs)


def draw_station(p, x0, y0, cs, kind):
    col = FUEL_RGB[kind]
    X = lambda f: x0 + f * cs  # noqa: E731
    Y = lambda f: y0 + f * cs  # noqa: E731
    p.rect(X(0), Y(0), X(1), Y(1), fill=FORECOURT)
    for f in (0.33, 0.67):  # bay lines
        p.line([(X(f), Y(0.5)), (X(f), Y(0.98))], (196, 199, 204), 0.02 * cs)
    # pump islands at both sides
    for a in (0.1, 0.76):
        p.rect(X(a), Y(0.5), X(a + 0.14), Y(0.9), fill=(188, 190, 194), r=0.03 * cs)
        p.rect(X(a + 0.025), Y(0.56), X(a + 0.115), Y(0.8), fill=col, r=0.02 * cs, outline=OUTLINE, w=0.012 * cs)
        p.rect(X(a + 0.04), Y(0.6), X(a + 0.1), Y(0.66), fill=(236, 244, 250))
    # shop facade with windows and door, coloured roof with the station sign
    p.rect(X(0.11), Y(0.18), X(0.89), Y(0.43), fill=(248, 244, 236), outline=OUTLINE, w=0.012 * cs)
    for a in (0.15, 0.61):
        p.rect(X(a), Y(0.26), X(a + 0.24), Y(0.39), fill=(118, 158, 196), outline=OUTLINE, w=0.008 * cs)
    p.rect(X(0.44), Y(0.25), X(0.56), Y(0.43), fill=(80, 96, 116), outline=OUTLINE, w=0.008 * cs)
    p.rect(X(0.09), Y(0.01), X(0.91), Y(0.25), fill=col, r=0.03 * cs, outline=OUTLINE, w=0.014 * cs)
    p.rect(X(0.12), Y(0.025), X(0.88), Y(0.07), fill=shade(col, 1.25), r=0.02 * cs)
    # sign with the station letter on a white disc
    if cs < SMALL:
        return
    p.ellipse(X(0.22), Y(0.13), 0.1 * cs, 0.105 * cs, fill=(255, 255, 255), outline=OUTLINE, w=0.01 * cs)
    p.d.text((X(0.22) * p.k, Y(0.135) * p.k), kind, font=font(max(6, round(0.17 * cs * p.ss))),
             fill=rgba(shade(col, 0.85)), anchor='mm')


def draw_building(p, x0, y0, cs, nb, roof, wall, seed):
    up, down, left, right = nb
    l = 0 if left else 0.07
    r = 1 if right else 0.93
    t = 0 if up else 0.07
    X = lambda f: x0 + f * cs  # noqa: E731
    Y = lambda f: y0 + f * cs  # noqa: E731
    p.rect(X(0), Y(0), X(1), Y(1), fill=SIDEWALK)
    split = 1.0 if down else 0.5
    if not down:
        p.rect(X(l), Y(split), X(r), Y(0.95), fill=wall)
        p.rect(X(l), Y(0.9), X(r), Y(0.95), fill=shade(wall, 0.8))
        for i in range(3):
            wx = 0.17 + 0.27 * i
            for wy in (0.56, 0.73):
                if seed % 3 == 1 and i == 1 and wy == 0.73:
                    p.rect(X(wx), Y(wy), X(wx + 0.12), Y(0.9), fill=(92, 70, 56), outline=OUTLINE, w=0.01 * cs)
                else:
                    p.rect(X(wx), Y(wy), X(wx + 0.12), Y(wy + 0.12), fill=(110, 150, 190), outline=OUTLINE,
                           w=0.01 * cs)
                    p.rect(X(wx + 0.015), Y(wy + 0.015), X(wx + 0.05), Y(wy + 0.06), fill=(186, 212, 234))
        if not left:
            p.line([(X(l), Y(split)), (X(l), Y(0.95))], OUTLINE, 0.014 * cs)
        if not right:
            p.line([(X(r), Y(split)), (X(r), Y(0.95))], OUTLINE, 0.014 * cs)
        p.line([(X(l), Y(0.95)), (X(r), Y(0.95))], OUTLINE, 0.014 * cs)
    # roof with a parapet on its outer edges
    p.rect(X(l), Y(t), X(r), Y(split), fill=shade(roof, 0.78))
    p.rect(X(l + (0 if left else 0.05)), Y(t + (0 if up else 0.05)), X(r - (0 if right else 0.05)),
           Y(split - (0 if down else 0.04)), fill=roof)
    for a, b, c, d in ((l, t, r, t), (l, t, l, split), (r, t, r, split), (l, split, r, split)):
        edge = {(l, t, r, t): up, (l, t, l, split): left, (r, t, r, split): right, (l, split, r, split): down}
        if not edge[(a, b, c, d)]:
            p.line([(X(a), Y(b)), (X(c), Y(d))], OUTLINE, 0.014 * cs)
    if seed % 2 == 0:  # rooftop air conditioner
        ax, ay = 0.3 + 0.2 * (seed % 3), t + 0.12
        p.rect(X(ax), Y(ay), X(ax + 0.2), Y(ay + 0.16), fill=(214, 216, 220), outline=OUTLINE, w=0.01 * cs)
        p.ellipse(X(ax + 0.1), Y(ay + 0.08), 0.055 * cs, 0.055 * cs, fill=(150, 154, 160))


def build_background(dm, cs):
    """The static map, supersampled 2x (1x below SMALL px per cell, which keeps small maps crisp)."""
    H, W = dm.map_height, dm.map_width
    g = dm.domain_map
    cells = [[g[r + 1][2 * c + 1] for c in range(W)] for r in range(H)]
    walls = [[g[r + 1][2 * c + 2] == '|' for c in range(W - 1)] for r in range(H)]
    m = margin(cs)
    mw, mh = W * cs + 2 * m, H * cs + 2 * m
    p = Pen(mw, mh, 1, 1 if cs < SMALL else 2, 'RGB')
    p.rect(0, 0, mw, mh, fill=GRASS)
    p.rect(m * 0.35, m * 0.35, mw - m * 0.35, mh - m * 0.35, fill=SIDEWALK, r=m * 0.4)
    p.rect(m - 0.06 * cs, m - 0.06 * cs, mw - m + 0.06 * cs, mh - m + 0.06 * cs, fill=CURB, r=0.08 * cs)
    p.rect(m, m, mw - m, mh - m, fill=ASPHALT)
    X = lambda c: m + c * cs  # noqa: E731
    Y = lambda r: m + r * cs  # noqa: E731
    # lane dashes on every open cell edge
    dash = (236, 236, 230, 60)
    for r in range(H):
        for c in range(W):
            if cells[r][c] == 'X':
                continue
            if c < W - 1 and not walls[r][c] and cells[r][c + 1] != 'X':
                p.line([(X(c + 1), Y(r) + 0.36 * cs), (X(c + 1), Y(r) + 0.64 * cs)], dash, 0.03 * cs)
            if r < H - 1 and cells[r + 1][c] != 'X':
                p.line([(X(c) + 0.36 * cs, Y(r + 1)), (X(c) + 0.64 * cs, Y(r + 1))], dash, 0.03 * cs)
    comp = components(cells, H, W)
    isx = lambda r, c: 0 <= r < H and 0 <= c < W and cells[r][c] == 'X'  # noqa: E731
    # hedge runs, one per vertical stretch of walls
    hw = 0.085 * cs
    runs = []
    for c in range(W - 1):
        r = 0
        while r < H:
            if not walls[r][c]:
                r += 1
                continue
            r1 = r
            while r1 + 1 < H and walls[r1 + 1][c]:
                r1 += 1
            runs.append((X(c + 1), Y(r) + (-0.06 * cs if r == 0 else 0.07 * cs),
                         Y(r1 + 1) + (0.06 * cs if r1 == H - 1 else -0.07 * cs)))
            r = r1 + 1
    trees = []
    if cs >= 24:
        for c in range(0, W + 1, 2):
            trees += [(m + c * cs, m * 0.52), (m + c * cs, mh - m * 0.52)]
        for r in range(1, H, 2):
            trees += [(m * 0.52, m + r * cs), (mw - m * 0.52, m + r * cs)]
    tr = 0.13 * cs
    # every shadow on one layer, blurred once
    sh = p.layer()
    dark = (10, 14, 20, 80)
    for (r, c) in comp:
        if not isx(r, c + 1):
            sh.rect(X(c + 1), Y(r) + (0 if isx(r - 1, c) else 0.12 * cs), X(c + 1) + 0.1 * cs,
                    Y(r + 1) - (0 if isx(r + 1, c) else 0.02 * cs), fill=dark)
    for r in range(H):
        for c in range(W):
            if cells[r][c] in 'FG':
                station_shadow(sh, X(c), Y(r), cs)
    for x, y0, y1 in runs:
        sh.rect(x - hw + 0.03 * cs, y0 + 0.04 * cs, x + hw + 0.05 * cs, y1 + 0.05 * cs, fill=dark, r=hw)
    for x, y in trees:
        sh.ellipse(x + tr * 0.3, y + tr * 0.35, tr, tr, fill=dark)
    if p.ss > 1:
        sh.img = sh.img.filter(ImageFilter.BoxBlur(0.02 * cs * p.ss))
    for (r, c), k in comp.items():
        nb = (isx(r - 1, c), isx(r + 1, c), isx(r, c - 1), isx(r, c + 1))
        draw_building(p, X(c), Y(r), cs, nb, ROOFS[k % len(ROOFS)], WALLS[k % len(WALLS)], r * 7 + c * 3 + k)
    p.over(sh)
    for r in range(H):
        for c in range(W):
            if cells[r][c] in 'FG':
                draw_station(p, X(c), Y(r), cs, cells[r][c])
    rng = np.random.default_rng(3)
    for x, y0, y1 in runs:
        p.rect(x - hw, y0, x + hw, y1, fill=CURB, r=hw * 0.6, outline=(150, 148, 140), w=0.01 * cs)
        p.rect(x - hw * 0.74, y0 + hw * 0.3, x + hw * 0.74, y1 - hw * 0.3, fill=(52, 112, 56), r=hw * 0.7)
        n = max(1, int((y1 - y0 - hw) / (0.05 * cs)))
        for i in range(n):
            yy = y0 + hw * 0.9 + (i + 0.5) * (y1 - y0 - hw * 1.8) / n
            rr = hw * rng.uniform(0.45, 0.65)
            xx = x + hw * rng.uniform(-0.2, 0.2)
            p.ellipse(xx, yy, rr, rr, fill=HEDGE)
            p.ellipse(xx - rr * 0.3, yy - rr * 0.3, rr * 0.45, rr * 0.45, fill=HEDGE_LIGHT)
    for x, y in trees:
        p.ellipse(x, y, tr, tr, fill=(62, 128, 66), outline=(36, 84, 44), w=0.015 * cs)
        p.ellipse(x - tr * 0.25, y - tr * 0.25, tr * 0.5, tr * 0.5, fill=(96, 164, 88))
    img = p.final((mw, mh))
    # a little asphalt grain
    a = np.asarray(img).copy()
    rng = np.random.default_rng(7)
    road = a[m:m + H * cs, m:m + W * cs, :3].astype(np.int16)
    noise = rng.integers(-5, 6, road.shape[:2])[..., None]
    isroad = (np.abs(road - np.array(ASPHALT)).sum(-1, keepdims=True) < 30)
    a[m:m + H * cs, m:m + W * cs, :3] = np.clip(road + noise * isroad, 0, 255).astype(np.uint8)
    return Image.fromarray(a)


# ------------------------------------------------------------------ frame
STATE_WORDS = {'on': ('driving', (130, 220, 140)), 'off': ('engine off', (200, 204, 214)),
               'crash': ('crashed', (255, 140, 90)), 'fuel': ('no fuel', (255, 120, 120)),
               'steps': ('no steps', (255, 170, 90)), 'ghost': ('cleared', (255, 140, 90)),
               'cleared': ('cleared', (255, 140, 90)), 'empty': ('tank empty', (250, 220, 110))}
LEGEND = [('F', 'F station'), ('G', 'G station'), ('off', 'engine off'), ('fuel', 'out of fuel'),
          ('steps', 'out of steps'), ('crash', 'crashed'), ('lock', 'stuck inside'), ('rank', 'order rank')]
PAD = 10
DEAD = ('dead', 'crash', 'ghost')
RANKS = ('riders', 'icon', 'gauge', 'pill')  # the order overlays are placed in, and the reverse of how they give way
TAKEN, COLOR, NEEDS = 10 ** 15, 10 ** 12, {'icon': 10 ** 9, 'gauge': 10 ** 6, 'pill': 10 ** 3}  # costs of a place


def cause(t, kind):
    """What a taxi's status icon shows, engine off or the cause of death of a dead taxi."""
    if kind == 'crash':
        return 'crash'
    if kind == 'dead':
        return 'steps' if t.out_of_time else 'fuel'
    if kind == 'off':
        return 'off'
    return None


def row_icon(t, kind):
    """The state icon of a taxi's panel row. A cleared taxi shows its cause of death."""
    if kind in ('cleared', 'ghost'):
        return 'crash' if t.collided else cause(t, 'dead')
    return cause(t, kind)


class Renderer:
    """
    Draws the states of a `MultiTaxiEnv` at `cell_size` pixels per map cell. With `side_panel` a detail panel is added
    at the right of the map, never taller than the map. With `show_heading=False` every taxi faces north.
    """

    def __init__(self, env, cell_size, side_panel=False, show_heading=True):
        self.cs, self.show_heading = cell_size, show_heading
        self.pickup_only, self.clear_dead_taxis = env.pickup_only, env.clear_dead_taxis
        self.pickup = {p: i + 1 for i, p in enumerate(env.pickup_order)}
        self.dropoff = {p: i + 1 for i, p in enumerate(env.dropoff_order)}
        self.m = margin(cell_size)
        mapimg = build_background(env.domain_map, cell_size)
        mw, mh = mapimg.size
        side_panel = side_panel and mh >= PAD + 2.2 * 12  # room for the header and one legible row
        self.layout = 'side' if side_panel else 'map'
        width = mw
        if side_panel:
            self.plan_panel(mw, mh, env)
            width = mw + self.panel_w
        img = Image.new('RGBA', (width, mh), rgba(PANEL))
        img.paste(mapimg, (0, 0))
        if side_panel:
            self.panel_frame(img)
        self.size = img.size
        # 24-bit surfaces whose bytes are already R, G, B so the frame maps straight onto a numpy array
        self.bg = pygame.Surface(img.size, 0, 24, (0xff, 0xff00, 0xff0000, 0))
        self.bg.blit(pygame.image.frombytes(img.convert('RGB').tobytes(), img.size, 'RGB'), (0, 0))
        self.frame = self.bg.copy()
        self.row_cache = {}
        self.screen = self.clock = None

    # ---------------------------------------------------------------- panel layout
    def plan_panel(self, mw, mh, env):
        """
        Fits the panel to the map's height. Rows shrink from about half a cell down to 18 px. A single column holds
        taxis then passengers. When that would need rows under 20 px, the entries split into more columns (taxis
        first, passengers after) until rows reach 20 px, or 18 px with up to 8 columns. Past that the last row of
        each overfull column reads "+N more".
        """
        T, P, has_order = env.num_taxis, env.num_passengers, bool(self.pickup or self.dropoff)
        rh_max, good, floor = max(20, round(self.cs * 0.5)), 20, 18
        avail = mh - 2 * PAD

        def option(n):
            if n == 1:
                return 1, 0, min(rh_max, int(avail / (T + P + 2.6)))
            ct = max(1, min(n - 1, round(n * T / max(1, T + P))))
            cp = n - ct
            rows = max(math.ceil(T / ct), math.ceil(P / cp) if P else 0) + 1.2
            return ct, cp, min(rh_max, int(avail / rows))

        options = [option(n) for n in range(1, 9)]
        pick = next((o for o in options if o[2] >= good), None) or next((o for o in options if o[2] >= floor), None)
        if pick is None:  # rows at the floor, or shorter when the header and one row would not fit the frame
            pick = (options[-1][0], options[-1][1], min(floor, int((mh - PAD) / 2.2)))
        self.ct, self.cp, rh = pick
        if self.cp:  # drop columns without entries
            self.per_col = max(1, int((avail - 1.2 * rh) / rh))
            self.ct = min(self.ct, math.ceil(T / self.per_col))
            self.cp = max(1, min(self.cp, math.ceil(P / self.per_col)))
        self.rh = rh
        self.fpx = max(10, int(rh * 0.52))
        cw = font(self.fpx).getlength('0')
        # taxi entry columns, in pixels from the entry's left edge
        nf = max((len(f'{int(f)}/{int(f)}') for f in env.max_fuel.values() if f != INF), default=3)
        ns = max((len(f'{int(s)}/{int(s)}') for s in env.max_steps.values() if s != INF), default=5)
        self.fuel_digits, self.steps_digits = nf // 2, ns // 2  # of the highest limit, so the slashes line up
        riders = max([1] + [min(4, c) for c in env.max_capacity.values()])
        self.hpx = max(9, int(rh * 0.42))

        def head(label):  # every column is at least as wide as its header and a gap
            return font(self.hpx).getlength(label) + 0.3 * rh + 1

        x = {'car': 0, 'fuel': max(2.0 * rh, 0.15 * rh + head('TAXI'))}
        x['fuel_text'] = x['fuel'] + 2.95 * rh
        x['steps'] = max(x['fuel_text'] + nf * cw + 0.5 * rh, x['fuel'] + head('FUEL'))
        x['riders'] = x['steps'] + max(max(ns, 5) * cw + 0.5 * rh, head('STEPS'))
        x['state'] = x['riders'] + max((riders * 0.82 + 1.0) * rh, head('RIDERS'))
        x['end'] = x['state'] + 0.8 * rh + 10 * cw + 0.2 * rh
        self.xt = x
        # passenger entry columns
        y = {'chip': 0.15 * rh, 'where': max(1.1 * rh, 0.15 * rh + head('#'))}
        y['dest'] = y['where'] + max(10 * cw, 0.8 * rh + 8 * cw + 1.6 * rh) + 0.3 * rh
        y['order'] = y['dest'] if self.pickup_only else y['dest'] + 1.0 * rh + 7 * cw + 0.4 * rh
        gap = round(0.4 * rh)
        self.order_head = 'PICK' if self.pickup_only else 'PICK DROP'
        if has_order:  # the order header may reach into the gap or the padding after its column
            after = min(gap, PAD) if self.cp > 1 else PAD
            y['end'] = y['order'] + max((1.0 if self.pickup_only else 2.0) * rh,
                                        font(self.hpx).getlength(self.order_head) + 2 - after)
        else:
            y['end'] = y['order']
        self.xp, self.has_order = y, has_order
        self.col_w = [round(x['end'])] * self.ct + [round(y['end'])] * self.cp if self.cp else \
            [round(max(x['end'], y['end']))]
        self.col_x = []
        cx = mw + PAD
        for w in self.col_w:
            self.col_x.append(cx)
            cx += w + gap
        self.panel_w = cx - gap + PAD - mw
        self.mh = mh
        self.T, self.P = T, P
        self.taxi_xy, self.pass_xy, self.more = self.slots()
        self.plan_legend(mw)

    def slots(self):
        """Pixel origin of every taxi entry and passenger entry, and the overflow rows as (x, y, kind, hidden)."""
        rh, top = self.rh, PAD + round(1.2 * self.rh)
        taxi_xy, pass_xy, more = [], [], []
        if not self.cp:  # one column of taxis, a header and passengers
            x = self.col_x[0]
            taxi_xy = [(x, top + i * rh) for i in range(self.T)]
            py = top + self.T * rh + round(1.4 * rh)
            pass_xy = [(x, py + i * rh) for i in range(self.P)]
            self.pass_header_y = py - round(1.2 * rh)
            return taxi_xy, pass_xy, more
        for group, n, cols, out in ((0, self.T, range(self.ct), taxi_xy), (1, self.P, range(self.ct, self.ct + self.cp),
                                                                             pass_xy)):
            per = self.per_col
            cap = per * len(cols)
            shown = n if n <= cap else cap - 1
            for i in range(shown):
                c = cols[i // per]
                out.append((self.col_x[c], top + (i % per) * rh))
            if shown < n:
                c = cols[shown // per]
                more.append((self.col_x[c], top + (shown % per) * rh, 'taxis' if group == 0 else 'passengers',
                             n - shown))
        self.pass_header_y = PAD
        return taxi_xy, pass_xy, more

    def panel_frame(self, img):
        rh, fpx, hpx = self.rh, self.fpx, self.hpx
        d = ImageDraw.Draw(img)
        xt, xp = self.xt, self.xp
        theads = [('car', 'TAXI'), ('fuel', 'FUEL'), ('steps', 'STEPS'), ('riders', 'RIDERS'), ('state', 'STATE')]
        pheads = [('chip', '#'), ('where', 'WHERE')] + ([] if self.pickup_only else [('dest', 'GOES TO')]) + \
                 ([('order', self.order_head)] if self.has_order else [])
        heads = []
        if self.cp:
            for c in range(self.ct):
                heads.append((self.col_x[c], PAD, theads, xt))
            for c in range(self.ct, self.ct + self.cp):
                heads.append((self.col_x[c], PAD, pheads, xp))
        else:
            heads = [(self.col_x[0], PAD, theads, xt), (self.col_x[0], self.pass_header_y, pheads, xp)]
        for x, y, labels, cols in heads:
            for key, label in labels:
                d.text((x + cols[key] + (0.15 * rh if key == 'car' else 0), y + 0.6 * rh), label, font=font(hpx),
                       fill=PANEL_DIM, anchor='lm')
        w_t, w_p = round(xt['end']), round(xp['end'])
        if not self.cp:
            w_t = w_p = max(w_t, w_p)
        for (x, y), w in [(xy, w_t) for xy in self.taxi_xy] + [(xy, w_p) for xy in self.pass_xy]:
            d.rounded_rectangle([x, y + 1, x + w, y + rh - 2], rh * 0.2, fill=PANEL_ROW)
        for x, y, what, n in self.more:
            d.text((x + 0.3 * rh, y + rh / 2), f'+{n} more {what}', font=font(fpx), fill=PANEL_DIM, anchor='lm')
        if self.key:
            self.legend(img)

    def plan_legend(self, mw):
        """
        Places the icon explanations at the bottom of the rightmost column with room for all of them. When no column has
        room they get their own column at the right, unless the map is too short for a title and one line.
        """
        rh, bottom, n = self.rh, self.mh - PAD, len(LEGEND)
        self.key, self.lh = None, max(16, round(rh * 0.75))
        item = self.lh * 1.3 + 12.5 * font(max(10, int(self.lh * 0.5))).getlength('0')

        def top(per_line):
            return bottom - (math.ceil(n / per_line) + 1) * self.lh

        for x, w in zip(self.col_x[::-1], self.col_w[::-1]):
            per_line = max(1, int(w // item))
            rows = [e[1] + 1.6 * rh for e in self.taxi_xy + self.pass_xy + self.more if e[0] == x]
            if top(per_line) >= max(rows + [self.pass_header_y + 1.2 * rh]):
                self.key = x, top(per_line), w, per_line
                return
        lines = (bottom - PAD) // self.lh - 1
        if lines > 0:
            per_line = math.ceil(n / lines)
            x, w = mw + self.panel_w + round(0.4 * rh), round(per_line * item)
            self.key = x, top(per_line), w, per_line
            self.panel_w = x + w + PAD - mw

    def legend(self, img):
        rh, lh, (x, ly, w, per_line) = self.rh, self.lh, self.key
        fpx = max(10, int(lh * 0.5))
        d = ImageDraw.Draw(img)
        d.text((x + 0.15 * rh, ly + lh / 2), 'KEY', font=font(self.hpx), fill=PANEL_DIM, anchor='lm')
        ly += lh
        ipx = round(lh * 0.72)
        for i, (icon, label) in enumerate(LEGEND):
            ex = x + (i % per_line) * (w / per_line) + 0.15 * rh
            ey = ly + (i // per_line) * lh
            if icon == 'rank':
                spr = rank_sprite(ipx, 1)
            else:
                spr = icon_sprite(ipx, icon)
            arr = pygame.image.tobytes(spr, 'RGBA')
            img.alpha_composite(Image.frombytes('RGBA', spr.get_size(), arr), (int(ex), int(ey + (lh - ipx) / 2)))
            d.text((ex + ipx + 0.3 * lh, ey + lh / 2), label, font=font(fpx), fill=PANEL_TEXT, anchor='lm')

    # ---------------------------------------------------------------- cell contents
    def pose(self, t, kind, crowded):
        """A car's heading and its length in its slot."""
        return t.heading if self.show_heading else 'north', 0.72 if self.layout == 'map' and not crowded else 0.82

    def overlays(self, zone, slots, s, taxis):
        """
        Where the overlays of the taxis in a cell's taxi zone go, as one dict per taxi from 'badge', 'icon', 'riders',
        'gauge' and 'pill' to an (area, detail) pair. Every overlay stays in the zone, a badge on its own car, and the
        others never overlap or cover the digits of a badge. Riders are placed first, then status icons, gauges and
        pills. Each goes where it takes least from those after it, in the same order of importance, and is left out
        when it has no place. Riders may move, chips in their slot and trays in the zone but with three quarters in
        their taxi's own space, so they never look like another taxi's. They cover digits or the color of a car, and
        then show fewer riders, only when no place is left.
        """
        cars = [pygame.Rect(slot, (s, s)) for slot in slots]
        options = [self.options(car, t, kind, len(taxis) > 1) for car, (t, kind) in zip(cars, taxis)]
        digits = [digits_area(o['badge'][0], str(t.id)) for o, (t, _) in zip(options, taxis) if 'badge' in o]
        bodies = digits + [self.car_core(car, t, kind, len(taxis) > 1) for car, (t, kind) in zip(cars, taxis)]
        places = [(zone, own_space(zone, slots, s, slot)) if kind in DEAD else (car, car)
                  for car, slot, (_, kind) in zip(cars, slots, taxis)]

        def choose(i, what, claims):
            o = options[i]
            if what == 'riders':
                claims = claims + [(rect, COLOR) for rect in bodies]
                return next((p for shown in range(min(o['n'], zone.w * zone.h), 0, -1)
                             for p in [fit(o[what](shown), *places[i], claims)] if p), None)
            claims = claims + [(rect, TAKEN) for rect in digits]
            rects, best, lowest = [rect for rect, _ in claims], None, TAKEN
            for option in o[what]():  # the others stay where they are and can only shrink
                cost = sum(claims[k][1] for k in option[0].collidelistall(rects))
                if cost < lowest:
                    best, lowest = option, cost
                    if not cost:
                        break
            return best

        # what overlays still to be placed claim, their first choice when only their own taxi's others count, and at a
        # higher cost the least room they need
        claims = {}
        for i, o in enumerate(options):
            own = []
            for what in reversed(RANKS):
                pick = choose(i, what, own) if what in o else None
                if pick:
                    claims[what, i] = [(pick[0], 1)]
                    own += claims[what, i]
                    if what != 'riders':
                        claims[what, i].append((o['needs'].get(what, pick[0]), NEEDS[what]))
        chosen, taken = [{'badge': o['badge']} if 'badge' in o else {} for o in options], []
        for what in RANKS:
            for i, c in enumerate(chosen):
                claims.pop((what, i), None)
                pick = choose(i, what, taken + sum(claims.values(), [])) if what in options[i] else None
                if pick:
                    c[what] = pick
                    taken.append((pick[0], TAKEN))
        return chosen

    def car_core(self, slot, t, kind, crowded):
        """A spot at the middle of a taxi's car that shows its color."""
        heading, L = self.pose(t, kind, crowded)
        x, y = body_spot(slot.w, heading, kind, L)
        core = pygame.Rect(0, 0, max(1, slot.w // 8), max(1, slot.w // 8))
        core.center = slot.x + x, slot.y + y
        return core

    def options(self, slot, t, kind, crowded):
        """A taxi's badge, its number of riders n, a function for each of its other overlays that yields its options in
        the order it prefers them, and the least room those that shrink need. The one for riders takes how many of them
        to show."""
        x, y, s = slot.x, slot.y, slot.w
        hud, out = self.layout == 'map', {'needs': {}}
        if s >= 20:  # below 20 px a badge would hide the whole car and its colour, so the colour alone identifies it
            badge = badge_sprite(max(round(s * (0.22 if hud else 0.25)), min(11, round(s * 0.42))), str(t.id),
                                 kind in DEAD)
            if badge and badge.get_width() <= s:
                heading, L = self.pose(t, kind, crowded)
                cx, cy = roof_center(heading, kind, L)
                w, h = badge.get_size()
                area = pygame.Rect(round(x + cx * s - w / 2), round(y + cy * s - h / 2), w, h).clamp(slot)
                out['badge'] = area, badge
        icon, d = cause(t, kind) if kind != 'crash' else None, round(s * 0.26)
        if icon and d >= 3:
            out['icon'] = lambda: ((pygame.Rect(x + round(s * 0.06), y + round(s * 0.01), e, e), icon_sprite(e, icon))
                                   for e in range(d, 2, -1))
            out['needs']['icon'] = pygame.Rect(x + round(s * 0.06), y + round(s * 0.01), 3, 3)
        out['n'] = n = len(t.passengers)
        if n and kind in DEAD:
            home = x + round(s * (0.36 if 'icon' in out else 0.06)), y + round(s * 0.01)
            # from the legible height a shared cell keeps down to 3 px
            tallest = max(round(s * 0.22), min(13, round(self.cs * 0.2)) if crowded else 3)
            out['riders'] = lambda shown: ((pygame.Rect(*home, tray_width(h, shown), h), (h, shown))
                                           for h in range(tallest, 2, -1))
        elif n:
            out['riders'] = lambda shown: chip_options(slot, shown)
        if not hud or kind == 'ghost':
            return out
        pill, ph = None, round((self.cs if crowded else s) * 0.19)
        if t.max_steps != INF and digit_scale(ph):
            left = max(0, int(t.remaining_steps))
            pill = pill_sprite(ph, str(left), (255, 255, 255) if left else (255, 110, 110))
            if pill.get_width() <= (s / 2 if crowded else round(s * 0.97)):  # in a shared cell, half its slot
                area = pill.get_rect(topleft=(x + round(s * 0.97) - pill.get_width(), y + round(s * 0.985) - ph))
                corner = pill.get_rect(bottomright=slot.bottomright)
                out['pill'] = lambda: iter([(area, pill), (corner, pill)])
            else:
                pill = None
        bh = max(2, round(s * 0.09))
        bw = round(s * (0.56 if t.max_steps != INF and (pill or not crowded) else 0.84))
        if crowded and pill:  # the bar ends before the pill
            bw = min(bw, round(s * 0.91) - pill.get_width() - 1)
        if t.max_fuel != INF and bh <= s and bw >= 2 * bh:  # a shorter bar would read full
            out['gauge'] = lambda: ((pygame.Rect(x + round(s * 0.06), y + round(s * 0.95) - bh, w, bh),
                                     gauge(w, t.fuel, t.max_fuel)) for w in range(bw, 2 * bh - 1, -1))
            out['needs']['gauge'] = pygame.Rect(x + round(s * 0.06), y + round(s * 0.95) - bh, 2 * bh, bh)
        return out

    def items(self, f, x, y, w, h, small, ranks):
        """Waiting passengers and destination pins packed into a w x h box."""
        n = len(small)
        cols = math.ceil(math.sqrt(n)) if w >= h else (1 if n <= 3 else 2)
        rows = math.ceil(n / cols)
        b = int(min(w / cols, h / rows, self.cs * 0.7))
        if b < 1:  # more items than the box has pixels, so only as many 1 px items as fit
            b, cols, rows, small = 1, w, h, small[:w * h]
        ox = x + (w - cols * b) // 2
        oy = y + (h - rows * b) // 2
        for i, (what, p) in enumerate(small):
            cx, cy = ox + (i % cols) * b, oy + (i // cols) * b
            if what == 'p':
                spr = passenger_sprite(b, p.color, p.id, ranks[0].get(p.id, 0))
            else:
                spr = pin_sprite(b, p.color, p.id, ranks[1].get(p.id, 0))
            f.blit(spr, (cx, cy))

    def plan(self, r, c, taxis, n_small):
        """The box of waiting passengers and pins, the taxi zone, the taxis that fit it, their slots and slot size, and
        their overlays, for the cell at row r and column c with these taxis and n_small passengers and pins."""
        cs, m = self.cs, self.m
        x, y = m + c * cs, m + r * cs
        cw = round(cs * (0.36 if n_small <= 2 else 0.3 if n_small == 3 else 0.44)) if n_small and taxis else 0
        zone = pygame.Rect(x + cw, y, cs - cw, cs)
        taxis = taxis[:zone.w * zone.w]  # at least one pixel per taxi
        k = math.ceil(math.sqrt(len(taxis))) or 1
        s = zone.w // k
        oy = y + (cs - math.ceil(len(taxis) / k) * s) // 2
        ox = zone.x + (zone.w - k * s) // 2
        slots = [(ox + (i % k) * s, oy + (i // k) * s) for i in range(len(taxis))]
        return pygame.Rect(x, y, cw or cs, cs), zone, taxis, slots, s, self.overlays(zone, slots, s, taxis)

    def draw_cell(self, f, r, c, taxis, small, ranks):
        if not taxis:
            self.items(f, self.m + c * self.cs, self.m + r * self.cs, self.cs, self.cs, small, ranks)
            return
        box, zone, taxis, slots, s, chosen = self.plan(r, c, taxis, len(small))
        if small:
            self.items(f, *box, small, ranks)
        if any(kind == 'crash' for _, kind in taxis):
            f.blit(crash_sprite(zone.w), (zone.x, zone.y + (zone.h - zone.w) // 2))
        for slot, (t, kind) in zip(slots, taxis):  # every car before any overlay, so no car covers one
            heading, L = self.pose(t, kind, len(taxis) > 1)
            f.blit(car_sprite(s, t.color, heading, kind, L), slot)
        for what in 'badge', 'icon', 'pill':  # badges first, since other overlays may reach over another taxi's car
            for overlays in chosen:
                if what in overlays:
                    f.blit(overlays[what][1], overlays[what][0])
        for (t, kind), overlays in zip(taxis, chosen):
            riders = sorted(t.passengers, key=lambda p: p.id)
            if 'riders' in overlays and kind in DEAD:
                area, (h, shown) = overlays['riders']
                f.blit(stuck_sprite(h, tuple((p.id, p.color) for p in riders[:shown])), area)
            elif 'riders' in overlays:
                area, (d, per_row, shown) = overlays['riders']
                for i, p in enumerate(riders[:shown]):
                    f.blit(chip_sprite(d, str(p.id), TAXI_RGB[p.color]),
                           (area.x + i % per_row * d, area.y + i // per_row * d))
            if 'gauge' in overlays:
                area, fill = overlays['gauge']
                f.blit(fuel_bar_sprite(area.w, area.h, t.fuel_type.value, fill), area)

    # ---------------------------------------------------------------- panel rows
    def draw_panel(self, f, state, kinds):
        rows = self.row_cache
        if len(rows) > 4096:
            rows.clear()
        for (x, y), t in zip(self.taxi_xy, state.taxis):
            kind = kinds.get(t.id, 'cleared')
            key = ('t', x, y, t.id, kind, row_icon(t, kind), t.fuel_type, t.max_fuel, t.max_steps,
                   t.empty_tank, tuple(sorted(p.id for p in t.passengers)))
            g = rows.get(key)
            if g is None:
                g = rows[key] = self.taxi_row(t, kind, x, y)
            f.blit(g, (x, y))
            self.taxi_numbers(f, t, x, y)
        pickup, dropoff = self.pickup, self.dropoff
        for (x, y), p in zip(self.pass_xy, state.passengers):
            stuck = p.in_taxi and kinds.get(p.carrying_taxi, 'cleared') not in ('on', 'off')
            key = ('p', x, y, p.id, p.arrived, p.in_taxi, stuck, p.carrying_taxi,
                   None if p.in_taxi else tuple(map(int, p.location)), tuple(map(int, p.destination)),
                   pickup.get(p.id), dropoff.get(p.id))
            g = rows.get(key)
            if g is None:
                g = rows[key] = self.passenger_row(p, stuck, pickup, dropoff, x, y)
            f.blit(g, (x, y))

    def row_surface(self, x, y, w):
        """An opaque copy of the background under a row, so cached rows blit as plain copies."""
        return self.bg.subsurface((x, y, w, self.rh)).copy()

    def taxi_numbers(self, f, t, x, y):
        """The parts of a taxi row that change every step."""
        rh, c = self.rh, self.xt
        if t.max_fuel != INF:
            bw = round(rh * 2.0)
            fill = gauge(bw, t.fuel, t.max_fuel)
            f.blit(fuel_bar_sprite(bw, round(rh * 0.3), t.fuel_type.value, fill),
                   (x + round(c['fuel'] + 0.8 * rh), y + round(rh * 0.35)))
            self.text(f, f'{int(t.fuel):>{self.fuel_digits}}/{int(t.max_fuel)}', x + c['fuel_text'], y + rh / 2,
                      PANEL_TEXT)
        if t.max_steps != INF:
            left = max(0, int(t.remaining_steps))
            self.text(f, f'{left:>{self.steps_digits}}/{int(t.max_steps)}', x + c['steps'], y + rh / 2,
                      PANEL_TEXT if left else (255, 120, 120))

    def taxi_row(self, t, kind, x0, y0):
        rh, c = self.rh, self.xt
        w = round(c['end']) if self.cp else self.col_w[0]
        g = self.row_surface(x0, y0, w)
        car_s = round(rh * 1.9)
        kshow = 'dead' if kind in ('cleared', 'ghost') else kind
        g.blit(car_sprite(car_s, t.color, 'east', kshow, 0.78, False), (round(0.05 * rh), round(rh / 2 - car_s / 2)))
        b = badge_sprite(max(9, round(rh * 0.68)), str(t.id), kshow in ('dead', 'crash'))
        g.blit(b, (round(0.05 * rh + car_s * 0.46 - b.get_width() / 2), round(rh / 2 - b.get_height() / 2)))
        ipx = round(rh * 0.62)
        if t.max_fuel != INF:
            g.blit(icon_sprite(ipx, t.fuel_type.value), (round(c['fuel']), round(rh * 0.19)))
        else:
            self.text(g, '∞', c['fuel'] + 0.1 * rh, rh / 2, PANEL_DIM)
        if t.max_steps == INF:
            self.text(g, '∞', c['steps'], rh / 2, PANEL_DIM)
        riders = sorted(t.passengers, key=lambda p: p.id)
        dead = kind not in ('on', 'off')
        room = c['state'] - c['riders'] - 0.3 * rh  # riders stay out of the STATE column
        if riders and dead:  # the tray shrinks until every rider fits, and is cut only when 3 px is not enough
            h = full = round(rh * 0.74)
            while h > 3 and tray_width(h, len(riders)) > room:
                h -= 1
            g.blit(stuck_sprite(h, tuple((p.id, p.color) for p in riders)),
                   (round(c['riders']), round(rh * 0.13) + (full - h) // 2), (0, 0, round(room), rh))
        else:
            d = round(rh * 0.7)
            step = min(d * 1.1, (room - d) / max(1, len(riders) - 1))  # chips overlap when they would not fit
            for j, p in enumerate(riders):
                g.blit(chip_sprite(d, str(p.id), TAXI_RGB[p.color]), (round(c['riders'] + j * step), round(rh * 0.15)))
        word, col = STATE_WORDS['empty' if kind == 'on' and t.empty_tank else cause(t, kind) or kind]
        icon = row_icon(t, kind)
        if icon:
            g.blit(icon_sprite(ipx, icon), (round(c['state']), round(rh * 0.19)))
        self.text(g, word, c['state'] + 0.8 * rh, rh / 2, col)
        return g

    def passenger_row(self, p, stuck, pickup, dropoff, x0, y0):
        rh, c = self.rh, self.xp
        w = round(c['end']) if self.cp else self.col_w[0]
        g = self.row_surface(x0, y0, w)
        col = TAXI_RGB[p.color]
        g.blit(chip_sprite(round(rh * 0.74), str(p.id), col), (round(c['chip']), round(rh * 0.13)))
        if p.arrived:
            self.text(g, 'arrived', c['where'], rh / 2, PANEL_DIM)
            return g
        bh = max(9, round(rh * 0.68))
        if p.in_taxi and stuck:
            ipx = round(rh * 0.62)
            g.blit(icon_sprite(ipx, 'lock'), (round(c['where']), round(rh * 0.19)))
            tx = self.text(g, 'stuck in', c['where'] + 0.8 * rh, rh / 2, (255, 140, 120))
            g.blit(badge_sprite(bh, str(p.carrying_taxi), True), (round(tx + 0.25 * rh), round((rh - bh) / 2)))
        elif p.in_taxi:
            tx = self.text(g, 'in taxi', c['where'], rh / 2, PANEL_TEXT)
            g.blit(badge_sprite(bh, str(p.carrying_taxi), False), (round(tx + 0.25 * rh), round((rh - bh) / 2)))
        else:
            r_, c_ = map(int, p.location)
            self.text(g, f'at ({r_},{c_})', c['where'], rh / 2, PANEL_TEXT)
        if not self.pickup_only:
            g.blit(pin_sprite(round(rh * 0.95), p.color, p.id, 0), (round(c['dest']), round(rh * 0.02)))
            r_, c_ = map(int, p.destination)
            self.text(g, f'({r_},{c_})', c['dest'] + 1.0 * rh, rh / 2, PANEL_TEXT)
        if self.has_order:
            for j, order in enumerate([pickup] if self.pickup_only else [pickup, dropoff]):
                ox = c['order'] + j * 1.0 * rh
                if p.id in order:
                    rs = rank_sprite(round(rh * 0.72), order[p.id])
                    if rs:
                        g.blit(rs, (round(ox), round(rh * 0.14)))
                else:
                    self.text(g, '-', ox + 0.2 * rh, rh / 2, PANEL_DIM)
        return g

    def text(self, f, s, x, y, color):
        """Blits cached text left-aligned at x and centred on y. Returns the right edge."""
        t = text_sprite(s, self.fpx, color)
        f.blit(t, (round(x), round(y - t.get_height() / 2)))
        return x + t.get_width()

    # ---------------------------------------------------------------- frame
    def draw(self, state, dead):
        """The frame of `state` as a uint8 (H, W, 3) array. `dead` holds the names of the dead taxis."""
        f = self.frame
        f.blit(self.bg, (0, 0))
        cells = {}
        kinds = {}
        for t in state.taxis:
            if t.name in dead and self.clear_dead_taxis:
                if not t.passengers:
                    continue
                kind = 'ghost'
            elif t.name in dead:
                kind = 'crash' if t.collided else 'dead'
            else:
                kind = 'on' if t.engine_on else 'off'
            kinds[t.id] = kind
            cells.setdefault((int(t.location[0]), int(t.location[1])), ([], []))[0].append((t, kind))
        for p in state.passengers:
            if p.arrived:
                continue
            if not p.in_taxi:
                cells.setdefault((int(p.location[0]), int(p.location[1])), ([], []))[1].append(('p', p))
            if not self.pickup_only:
                cells.setdefault((int(p.destination[0]), int(p.destination[1])), ([], []))[1].append(('d', p))
        for (r, c), (taxis, small) in cells.items():
            small.sort(key=lambda it: (it[0] == 'd', it[1].id))
            self.draw_cell(f, r, c, taxis, small, (self.pickup, self.dropoff))
        if self.layout == 'side':
            self.draw_panel(f, state, kinds)
        w, h = self.size
        buf = f.get_buffer()  # locks the surface until released
        out = np.frombuffer(buf, np.uint8).reshape(h, f.get_pitch())[:, :w * 3].reshape(h, w, 3).copy()
        del buf
        return out

    def window(self, frame, location, fov):
        """The field of view `fov` around the cell `location`, cut from a `draw` frame."""
        cs, k = self.cs, (2 * fov + 1) * self.cs
        y0, x0 = self.m + (location[0] - fov) * cs, self.m + (location[1] - fov) * cs
        out = np.empty((k, k, 3), np.uint8)
        out[:] = np.tile(np.array(GRASS, np.uint8), (k, 1))  # a whole row broadcasts much faster than one pixel
        h, w = frame.shape[:2]
        top, left, bottom, right = max(0, y0), max(0, x0), min(h, y0 + k), min(w, x0 + k)
        out[top - y0:bottom - y0, left - x0:right - x0] = frame[top:bottom, left:right]
        return out

    def show(self, fps=None):
        """
        Shows the last drawn frame in the "Multi-Taxi" window, opened on first use with this frame. With `fps` it
        first waits until 1 / `fps` seconds have passed since the previous frame shown with `fps` or the window opened.
        """
        if self.clock is None:
            pygame.display.init()
            pygame.display.set_caption('Multi-Taxi')
            self.screen = pygame.display.set_mode(self.size)
            self.clock = pygame.time.Clock()  # measures the first wait from here
        elif fps:
            self.clock.tick(fps)
        pygame.event.pump()
        self.screen.blit(self.frame, (0, 0))
        pygame.display.flip()

    def close(self):
        if self.clock is not None:
            pygame.display.quit()
            self.screen = self.clock = None

    def __getstate__(self):
        return {**self.__dict__, 'screen': None, 'clock': None}  # a copy opens its own window when it first shows


@lru_cache(512)  # panel numbers change every step, so the cache is bounded
def text_sprite(s, px, color):
    w, h = int(font(px).getlength(s)) + 2, int(px * 1.4)
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((0, h / 2), s, font=font(px), fill=rgba(color), anchor='lm')
    return to_surface(img)
