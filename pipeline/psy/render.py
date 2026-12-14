import sys, math, subprocess, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

import os as _os
W, H, FPS = 1080, 1920, int(_os.environ.get("FPS", "60"))
FONT_NUM = "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf"
FONT_LBL = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
FONT_CAP = "/usr/share/fonts/opentype/inter/Inter-Medium.otf"
FONT_ITA = "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"
FONT_PILL = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"

def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ramp(t, a, b): return clamp((t - a) / (b - a)) if b > a else float(t >= a)
def smooth(x): x = clamp(x); return x * x * (3 - 2 * x)
def sramp(t, a, b): return smooth(ramp(t, a, b))
def lerp(a, b, x): return a + (b - a) * x
def ease_out_back(x):
    c1 = 1.70158; c3 = c1 + 1; x = clamp(x)
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2
def ease_out_bounce(x):
    n1, d1 = 7.5625, 2.75; x = clamp(x)
    if x < 1 / d1: return n1 * x * x
    if x < 2 / d1: x -= 1.5 / d1; return n1 * x * x + .75
    if x < 2.5 / d1: x -= 2.25 / d1; return n1 * x * x + .9375
    x -= 2.625 / d1; return n1 * x * x + .984375

# ---------- text sprites ----------
_fonts, _sprites = {}, {}
def font(path, size):
    k = (path, size)
    if k not in _fonts: _fonts[k] = ImageFont.truetype(path, size)
    return _fonts[k]

def sprite(s, path, size, spacing=0):
    """returns (alpha float32 HxW, baseline row)"""
    k = (s, path, size, spacing)
    if k in _sprites: return _sprites[k]
    f = font(path, size)
    asc, desc = f.getmetrics()
    if spacing:
        widths = [f.getlength(c) for c in s]
        tw = int(sum(widths) + spacing * (len(s) - 1)) + 8
    else:
        tw = int(f.getlength(s)) + 16
    img = Image.new("L", (tw, asc + desc + 8), 0)
    d = ImageDraw.Draw(img)
    if spacing:
        x = 4
        for c, w in zip(s, widths):
            d.text((x, asc + 4), c, font=f, fill=255, anchor="ls"); x += w + spacing
    else:
        d.text((4, asc + 4), s, font=f, fill=255, anchor="ls")
    a = np.asarray(img, dtype=np.float32) / 255.0
    cols = np.where(a.max(0) > 0)[0]
    if len(cols): a = a[:, max(cols[0] - 2, 0):cols[-1] + 3]
    _sprites[k] = (a, asc + 4)
    return _sprites[k]

def blit(fr, a, x, y, val, op=1.0):
    """top-left x,y; blends val with alpha a*op"""
    if op <= 0.003: return
    h, w = a.shape
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, fr.shape[1]), min(y + h, fr.shape[0])
    if x1 <= x0 or y1 <= y0: return
    aa = a[y0 - y:y1 - y, x0 - x:x1 - x] * op
    roi = fr[y0:y1, x0:x1].astype(np.float32)
    fr[y0:y1, x0:x1] = (roi * (1 - aa) + val * aa).astype(np.uint8)

def text_c(fr, s, path, size, cx, baseline, val, op=1.0, spacing=0):
    a, b = sprite(s, path, size, spacing)
    blit(fr, a, cx - a.shape[1] / 2, baseline - b, val, op)

# ---------- precomputed layers ----------
LAMP_X, LAMP_Y, FLOOR = 430, 662, 1262

def make_cone():
    q = 4; w, h = W // q, H // q
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy *= q; xx *= q
    v = np.clip((yy - LAMP_Y) / (FLOOR - LAMP_Y), 0, 1)
    half = 22 + 250 * v
    edge = 1 - np.clip((np.abs(xx - LAMP_X) - half * 0.75) / (half * 0.25 + 1), 0, 1)
    inside = ((yy >= LAMP_Y) & (yy <= FLOOR)).astype(np.float32)
    inten = (0.55 - 0.25 * v) * edge * inside
    pool = np.exp(-(((xx - LAMP_X) / 260) ** 2 + ((yy - FLOOR) / 34) ** 2))
    below = np.exp(-(((xx - LAMP_X) / 200) ** 2 + ((yy - FLOOR) / 70) ** 2)) * (yy > FLOOR)
    img = inten * 90 + pool * 70 + below * 25
    img = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
CONE = make_cone()

def make_cloud():
    m = np.zeros((200, 340), np.uint8)
    for (x, y, r) in [(95, 125, 52), (165, 88, 70), (240, 115, 58), (170, 140, 48), (60, 150, 32), (285, 150, 32)]:
        cv2.circle(m, (x, y), r, 255, -1, cv2.LINE_AA)
    m[150:, :] = 0
    cv2.rectangle(m, (60, 140), (285, 150), 255, -1)
    m = cv2.GaussianBlur(m, (0, 0), 0.8)
    fill = m.astype(np.float32) / 255
    er = cv2.erode(m, np.ones((5, 5), np.uint8))
    edge = np.clip((m.astype(np.float32) - er) / 255, 0, 1)
    pad = lambda a: np.pad(a, 12)
    return pad(fill), pad(edge)
CLOUD_FILL, CLOUD_EDGE = make_cloud()

rng = np.random.default_rng(7)
DUST = [(rng.uniform(-1, 1), rng.uniform(0, 1), rng.uniform(0.2, 1), rng.uniform(0, 6.28)) for _ in range(46)]

# ---------- timeline ----------
SC = [0.0, 3.6, 8.8, 13.8, 19.2, 25.0, 30.0, 32.0]

CAPS = [
    (0.3, 1.6, "You're not lazy."),
    (1.7, 3.5, "You're avoiding a *feeling.*"),
    (3.7, 5.0, "When a task feels"),
    (5.0, 6.6, "boring, hard or scary,"),
    (6.7, 8.7, "your brain reads it as a *threat.*"),
    (8.9, 10.4, "So it grabs the fastest fix."),
    (10.5, 11.7, "A scroll. A snack."),
    (11.8, 13.7, "Anything that feels *better right now.*"),
    (13.9, 15.8, "The bad feeling fades for a minute."),
    (15.9, 17.4, "Then it comes back *bigger,*"),
    (17.5, 19.1, "with guilt attached."),
    (19.3, 21.0, "The fix isn't more discipline."),
    (21.1, 22.7, "It's a *smaller start.*"),
    (22.8, 24.9, "Two minutes. One line."),
    (25.1, 27.3, "You don't need to feel *ready.*"),
    (27.4, 29.85, "You just need to *begin.*"),
]
PILLS = [
    (6.8, 8.8, "FEELS LIKE A THREAT"),
    (11.9, 13.8, "MOOD REPAIR"),
    (15.9, 19.2, "SHORT-TERM RELIEF"),
    (21.1, 25.0, "SHRINK THE START"),
    (27.4, 30.0, "JUST BEGIN"),
]

def counter_at(t):
    """returns (value, label, change_time)"""
    if t < SC[1]: return "3", "DAYS UNTIL DEADLINE", 0.0
    if t < SC[2]: return "1", "TASK YOU'RE AVOIDING", SC[1]
    if t < SC[3]:
        ticks = ["5 MIN", "15 MIN", "30 MIN", "1 HR", "1.5 HRS", "2 HRS"]
        i = int(clamp((t - 9.2) / 0.75, 0, len(ticks) - 1))
        ct = SC[2] if i == 0 else 9.2 + i * 0.75
        return ticks[i], "SCROLLING", ct
    if t < SC[4]: return "2", "DAYS UNTIL DEADLINE", SC[3]
    if t < SC[5]:
        el = int(max(0.0, t - 21.0)); s = 120 - el
        return f"{s // 60}:{s % 60:02d}", "TWO MINUTES", (SC[4] if el == 0 else 21.0 + el)
    vals = [(25.0, "1", "LINE WRITTEN"), (27.6, "2", "LINES WRITTEN"), (28.2, "5", "LINES WRITTEN"), (28.8, "12", "LINES WRITTEN")]
    cur = vals[0]
    for v in vals:
        if t >= v[0]: cur = v
    return cur[1], cur[2], cur[0]

def state(t):
    S = {}
    # spotlight intensity
    S['spot'] = (0.55 if t < SC[1] else
                 lerp(0.5, 0.32, sramp(t, 4.6, 6.5)) if t < SC[2] else
                 0.28 if t < SC[3] else
                 lerp(0.28, 0.2, sramp(t, 14, 15)) if t < SC[4] else
                 lerp(0.2, 0.6, sramp(t, 21, 23)) if t < SC[5] else
                 lerp(0.6, 1.0, sramp(t, 25.2, 26.5)))
    # cloud
    cs = 0; ca = 0
    if SC[1] <= t < SC[5]:
        g = sramp(t, 4.6, 6.4)
        cs = lerp(0.55, 1.0, g); ca = g
        if t >= SC[3]: cs = lerp(1.0, 1.45, sramp(t, 15.8, 17.6)); ca = 1
        if t >= SC[4]: cs = lerp(1.45, 0.5, sramp(t, 21.1, 23.0)); ca = lerp(1, 0.25, sramp(t, 21.1, 23.0))
    if t >= SC[5]: ca = lerp(0.25, 0, sramp(t, 25.0, 25.8)); cs = 0.5
    S['cloud'] = (cs, ca)
    S['rain'] = sramp(t, 16.2, 16.8) * (1 - sramp(t, 20.8, 21.6)) if SC[3] <= t < SC[5] else 0
    # task box
    if t < 4.0: S['box'] = None
    else:
        s = 82
        if t >= SC[3]: s = lerp(82, 150, sramp(t, 15.8, 17.6))
        if t >= SC[4]: s = lerp(150, 44, sramp(t, 21.1, 22.6))
        drop = (1 - ease_out_bounce(ramp(t, 4.0, 4.75))) * -520 if t < 4.75 else 0
        S['box'] = (s, drop)
    S['check'] = sramp(t, 26.0, 26.5) if t >= SC[5] else 0
    S['phone'] = (sramp(t, 8.9, 9.5) if t < SC[3] else lerp(1, 0.0, sramp(t, 14.0, 15.2))) if t >= SC[2] and t < SC[4] else 0
    S['laptop'] = sramp(t, 21.0, 21.6) if t >= SC[4] else 0
    S['fig'] = (1.0 if t < SC[1] else lerp(1, 0.72, sramp(t, 4.6, 6.4)) if t < SC[2] else 0.82 if t < SC[3]
                else lerp(0.82, 0.6, sramp(t, 15.8, 17.6)) if t < SC[4] else lerp(0.6, 0.92, sramp(t, 21, 23)) if t < SC[5]
                else lerp(0.92, 1.0, sramp(t, 25.2, 26.5)))
    S['look'] = (sramp(t, 9.0, 9.5) * (1 - sramp(t, 14.2, 15.0)) if SC[2] <= t < SC[4] else 0)
    S['bubbles'] = [(sramp(t, 15.9 + i * 0.45, 16.2 + i * 0.45) if t < SC[4] else 0, i) for i in range(3)] if t >= SC[3] else []
    return S

# ---------- drawing ----------
def draw_figure(fr, cx, b, look):
    val = int(245 * b)
    hx = int(cx + 10 * look); hy = int(1040 + 6 * look)
    # body: rounded top pill
    x0, x1, y0, y1 = cx - 36, cx + 36, 1078, 1186
    cv2.ellipse(fr, (cx, y0 + 34), (36, 34), 0, 180, 360, val, -1, cv2.LINE_AA)
    cv2.rectangle(fr, (x0, y0 + 34), (x1, y1), val, -1)
    g = np.linspace(1.0, 0.5, y1 - y0, dtype=np.float32)[:, None]
    roi = fr[y0:y1, x0 - 1:x1 + 2].astype(np.float32)
    fr[y0:y1, x0 - 1:x1 + 2] = (roi * g).astype(np.uint8)
    cv2.circle(fr, (hx, hy), 30, val, -1, cv2.LINE_AA)

def dashed_h(fr, y, x0, x1, val, dash=14, gap=10):
    x = x0
    while x < x1:
        cv2.line(fr, (x, y), (min(x + dash, x1), y), val, 2, cv2.LINE_AA); x += dash + gap

def rounded_rect(fr, x0, y0, x1, y1, r, val, thick=-1):
    x0, y0, x1, y1, r = map(int, (x0, y0, x1, y1, r))
    if thick < 0:
        cv2.rectangle(fr, (x0 + r, y0), (x1 - r, y1), val, -1)
        cv2.rectangle(fr, (x0, y0 + r), (x1, y1 - r), val, -1)
        for (cx, cy) in [(x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)]:
            cv2.circle(fr, (cx, cy), r, val, -1, cv2.LINE_AA)
    else:
        for (a, b) in [((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)), ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))]:
            cv2.line(fr, a, b, val, thick, cv2.LINE_AA)
        for (cx, cy, ang) in [(x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)]:
            cv2.ellipse(fr, (cx, cy), (r, r), ang, 0, 90, val, thick, cv2.LINE_AA)

def draw_pill(fr, s, cx, cy, op, scale=1.0, size=24, spacing=4):
    if op <= 0.01: return
    a, b = sprite(s, FONT_PILL, size, spacing)
    pw, ph = a.shape[1] + 64, 58
    pw, ph = pw * scale, ph * scale
    layer = np.zeros_like(fr)
    rounded_rect(layer, cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2, ph / 2 - 1, 228)
    m = layer.astype(np.float32) / 228.0
    roi = fr.astype(np.float32)
    # blend pill onto frame only within its box
    y0, y1 = int(cy - ph / 2) - 2, int(cy + ph / 2) + 3
    x0, x1 = int(cx - pw / 2) - 2, int(cx + pw / 2) + 3
    sub = fr[y0:y1, x0:x1].astype(np.float32); mm = m[y0:y1, x0:x1] * op
    fr[y0:y1, x0:x1] = (sub * (1 - mm) + 228 * mm).astype(np.uint8)
    if scale > 0.6:
        asz = cv2.resize(a, None, fx=scale, fy=scale) if scale != 1 else a
        blit(fr, asz, cx - asz.shape[1] / 2, cy - asz.shape[0] / 2 + 2 * scale, 18, op)

def draw_cloud(fr, cx, cy, s, a, rain):
    if a <= 0.01 or s <= 0.01: return
    w = int(CLOUD_FILL.shape[1] * s * 0.8); h = int(CLOUD_FILL.shape[0] * s * 0.8)
    f = cv2.resize(CLOUD_FILL, (w, h)); e = cv2.resize(CLOUD_EDGE, (w, h))
    blit(fr, f, cx - w / 2, cy - h / 2, 16, a * 0.92)
    blit(fr, e, cx - w / 2, cy - h / 2, 215, a)
    if rain > 0.01:
        for i in range(7):
            x = cx - w * 0.3 + i * w * 0.1
            ph = ((i * 0.37) % 1)
            y = cy + h * 0.25 + 18 + ph * 30
            cv2.line(fr, (int(x), int(y)), (int(x - 4), int(y + 16)), int(150 * rain * a), 2, cv2.LINE_AA)

def render_stage(t):
    S = state(t)
    fr = np.zeros((H, W), np.uint8)
    # spotlight
    k = S['spot']
    cv2.add(fr, cv2.convertScaleAbs(CONE, alpha=k), dst=fr)
    # dust
    for (dx, dy, br, ph) in DUST:
        v = (dy + t * 0.03 * br) % 1.0
        y = LAMP_Y + 40 + v * (FLOOR - LAMP_Y - 60)
        half = 22 + 250 * ((y - LAMP_Y) / (FLOOR - LAMP_Y))
        x = LAMP_X + dx * half * 0.8 + 6 * math.sin(t * 0.6 + ph)
        b = (0.5 + 0.5 * math.sin(t * 1.3 + ph)) * br * k
        cv2.circle(fr, (int(x), int(y)), 2, int(170 * b), -1, cv2.LINE_AA)
    # floor
    dashed_h(fr, FLOOR, 0, W, 55)
    # lamp
    cv2.line(fr, (LAMP_X, 515), (LAMP_X, 632), 80, 2, cv2.LINE_AA)
    pts = np.array([[LAMP_X - 20, 632], [LAMP_X + 20, 632], [LAMP_X + 38, 662], [LAMP_X - 38, 662]], np.int32)
    cv2.fillPoly(fr, [pts], 170, cv2.LINE_AA)
    cv2.ellipse(fr, (LAMP_X, 664), (30, 5), 0, 0, 360, int(120 + 135 * k), -1, cv2.LINE_AA)
    # figure (behind desk)
    draw_figure(fr, 430, S['fig'], S['look'])
    # desk
    cv2.line(fr, (330, 1186), (890, 1186), 225, 4, cv2.LINE_AA)
    cv2.line(fr, (352, 1188), (352, FLOOR - 2), 150, 2, cv2.LINE_AA)
    cv2.line(fr, (868, 1188), (868, FLOOR - 2), 150, 2, cv2.LINE_AA)
    # phone
    p = S['phone']
    cv2.rectangle(fr, (497, 1128), (531, 1183), 0, -1)
    rounded_rect(fr, 497, 1128, 531, 1183, 6, 190, 2)
    if p > 0.01:
        rounded_rect(fr, 501, 1132, 527, 1179, 4, int(250 * p))
    # laptop (screen faces the figure)
    lt = S['laptop']
    cv2.rectangle(fr, (575, 1092), (685, 1176), 0, -1)
    if lt > 0.01:
        cv2.rectangle(fr, (579, 1096), (681, 1172), int(205 * lt), -1)
        for i, ln in enumerate([70, 52, 62]):
            cv2.line(fr, (594, 1114 + i * 16), (594 + int(ln * clamp((t - 21.4) / 2.0)), 1114 + i * 16), int(40 * lt), 3, cv2.LINE_AA) if i == 0 or t > 22.2 + i * 0.6 else None
    cv2.rectangle(fr, (575, 1092), (685, 1176), 225, 3, cv2.LINE_AA)
    cv2.line(fr, (630, 1176), (630, 1186), 225, 3, cv2.LINE_AA)
    # task box
    if S['box'] is not None:
        s, dy = S['box']
        x0 = 720; y1 = 1184 + dy; y0 = y1 - s
        cv2.rectangle(fr, (int(x0), int(y0)), (int(x0 + s), int(y1)), 0, -1)
        cv2.rectangle(fr, (int(x0), int(y0)), (int(x0 + s), int(y1)), 230, 3 if s < 120 else 4, cv2.LINE_AA)
        # tape stripe
        cv2.line(fr, (int(x0 + s / 2), int(y0)), (int(x0 + s / 2), int(y0 + s * 0.28)), 160, 2, cv2.LINE_AA)
        ck = S['check']
        if ck > 0.01:
            cv2.rectangle(fr, (int(x0) + 2, int(y0) + 2), (int(x0 + s) - 2, int(y1) - 2), int(230 * ck), -1)
            p1 = (x0 + s * 0.24, y0 + s * 0.52); p2 = (x0 + s * 0.43, y0 + s * 0.72); p3 = (x0 + s * 0.78, y0 + s * 0.3)
            pts = np.array([p1, p2, p3], np.int32)
            cv2.polylines(fr, [pts], False, int(20 * ck + 230 * (1 - ck)), 4, cv2.LINE_AA)
        text_c(fr, "THE TASK", FONT_LBL, 17, x0 + s / 2, FLOOR + 36, 110, 1.0 if dy == 0 else 0.0, spacing=4)
    # labels
    text_c(fr, "YOU", FONT_LBL, 17, 430, FLOOR + 36, 110, 1.0, spacing=4)
    # cloud
    cs, ca = S['cloud']
    draw_cloud(fr, 430, 900, cs, ca, S['rain'])
    # thought bubbles
    for (op, i) in S['bubbles']:
        if op <= 0.01: continue
        txt, cx, cy = [("LATER", 240, 1010), ("TOMORROW", 690, 1005), ("5 MORE MIN", 700, 900)][i]
        sc = max(0.01, ease_out_back(op))
        draw_pill(fr, txt, cx, cy, min(1, op * 1.5), scale=sc * 0.9, size=26, spacing=3)
    # counter
    val, lbl, ct = counter_at(t)
    a = sramp(t, ct, ct + 0.2)
    if ct not in SC: a = lerp(0.55, 1.0, sramp(t, ct, ct + 0.12))
    text_c(fr, val, FONT_NUM, 150, 540, 392 + 18 * (1 - a), 232, a)
    text_c(fr, lbl, FONT_LBL, 22, 540, 446, 120, 1.0, spacing=7)
    return fr

def glow(fr, strength=1.0):
    q = cv2.resize(fr, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    q = cv2.subtract(q, 120)
    q = cv2.GaussianBlur(q, (0, 0), 7)
    g = cv2.resize(q, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.add(fr, cv2.convertScaleAbs(g, alpha=1.6 * strength))

def parse_words(s):
    out, ital = [], False
    for w in s.split(" "):
        st = ital
        if w.startswith("*"): st = True; w = w[1:]; ital = True
        if w.endswith("*"): w = w[:-1]; ital = False
        elif "*" in w:
            i = w.index("*"); w = w[:i] + w[i + 1:]; ital = False
        out.append((w, st))
    return out

def draw_caption(fr, t):
    for (a, b, s) in CAPS:
        if not (a <= t < b): continue
        words = parse_words(s)
        sp = []
        for w, it in words:
            al, bl = sprite(w, FONT_ITA if it else FONT_CAP, 64 if it else 52)
            sp.append((al, bl, it))
        space = 15
        total = sum(x[0].shape[1] for x in sp) + space * (len(sp) - 1)
        x = 540 - total / 2; base = 1590
        win = min(0.95, (b - a) * 0.55)
        fade_out = 1 - ramp(t, b - 0.18, b)
        for i, (al, bl, it) in enumerate(sp):
            st = a + i * win / len(sp)
            o = sramp(t, st, st + 0.16) * fade_out
            blit(fr, al, x, base - bl + 10 * (1 - o), 255 if it else 232, o)
            x += al.shape[1] + space

def draw_pills(fr, t):
    for (a, b, s) in PILLS:
        if a <= t < b:
            o = sramp(t, a, a + 0.25) * (1 - ramp(t, b - 0.2, b))
            draw_pill(fr, s, 540, 1452, o, scale=lerp(0.9, 1.0, o))

def end_card(t):
    fr = np.zeros((H, W), np.uint8)
    o = sramp(t, 30.15, 30.7)
    text_c(fr, "YOU'RE NOT LAZY.", FONT_NUM, 92, 540, 930, 240, o)
    o2 = sramp(t, 30.6, 31.1)
    text_c(fr, "FOLLOW FOR MORE PSYCHOLOGY", FONT_LBL, 24, 540, 1010, 130, o2, spacing=7)
    return glow(fr, 0.6)

def frame(t):
    if t >= SC[6]: return end_card(t)
    fr = render_stage(t)
    i = max(j for j in range(6) if SC[j] <= t)
    p = (t - SC[i]) / (SC[i + 1] - SC[i])
    s = 1.18 * (1.0 + 0.05 * smooth(p))
    M = np.float32([[s, 0, 560 * (1 - s)], [0, s, 880 * (1 - s)]])
    fr = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR)
    fr = glow(fr)
    draw_pills(fr, t)
    draw_caption(fr, t)
    fade = sramp(t, 0, 0.35) * (1 - sramp(t, 29.75, 30.0))
    if fade < 1: fr = cv2.convertScaleAbs(fr, alpha=fade)
    return fr

def render_segment(idx, outdir):
    a, b = SC[idx], SC[idx + 1]
    f0, f1 = int(round(a * FPS)), int(round(b * FPS))
    tmp = os.path.join(outdir, f"seg{idx:02d}.tmp.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS), tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(f0, f1):
        p.stdin.write(frame(k / FPS).tobytes())
    p.stdin.close()
    if p.wait() == 0: os.replace(tmp, os.path.join(outdir, f"seg{idx:02d}.mp4"))
    else: raise SystemExit(f"segment {idx} failed")

if __name__ == "__main__":
    if sys.argv[1] == "stills":
        out = sys.argv[2]
        for ts in sys.argv[3:]:
            cv2.imwrite(os.path.join(out, f"s_{ts}.png"), frame(float(ts)))
    elif sys.argv[1] == "seg":
        for i in sys.argv[3:]:
            render_segment(int(i), sys.argv[2])
