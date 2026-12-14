import sys, math, subprocess, os
import numpy as np, cv2
from render import (W, H, FPS, FONT_NUM, FONT_LBL, FONT_CAP, FONT_ITA, FONT_PILL, clamp, ramp, smooth, sramp, lerp,
                    ease_out_back, ease_out_bounce, sprite, blit, text_c, dashed_h, rounded_rect, draw_pill,
                    CLOUD_FILL, CLOUD_EDGE, glow, parse_words)

F = 1300  # floor y
SC = [0.0, 3.5, 7.5, 11.5, 15.5, 19.5, 24.0, 28.0, 32.0, 36.0, 40.5, 43.0]

CAPS = [
    (0.3, 1.6, "You're not lazy."), (1.7, 3.4, "You're avoiding a *feeling.*"),
    (3.6, 5.2, "When a task feels hard,"), (5.3, 7.4, "your brain reads it as a *threat.*"),
    (7.6, 9.4, "It's not the task you avoid."), (9.5, 11.4, "It's the *feeling* attached to it."),
    (11.6, 13.3, "So it grabs the fastest fix."), (13.4, 15.4, "Anything that feels *better right now.*"),
    (15.6, 17.3, "The relief lasts minutes."), (17.4, 19.4, "The task is still *there.*"),
    (19.6, 21.7, "Then guilt makes it feel *worse,*"), (21.8, 23.9, "so you avoid it *again.*"),
    (24.1, 25.9, "The fix isn't more discipline."), (26.0, 27.9, "Stop staring at the *whole mountain.*"),
    (28.1, 29.9, "Make the first step *tiny.*"), (30.0, 31.9, "Two minutes. One line."),
    (32.1, 33.9, "Starting shrinks *the feeling.*"), (34.0, 35.9, "Not the other way around."),
    (36.1, 38.2, "You don't need to feel *ready.*"), (38.3, 40.3, "You just need to *begin.*"),
]
PILLS = [
    (5.3, 7.5, "SAME ALARM AS DANGER"), (9.5, 11.5, "THE REAL REASON"), (13.4, 15.5, "MOOD REPAIR"),
    (17.4, 19.5, "SHORT-TERM RELIEF"), (21.8, 24.0, "THE AVOIDANCE LOOP"), (30.0, 32.0, "SHRINK THE START"),
    (34.0, 36.0, "ACTION FIRST"), (38.3, 40.5, "JUST BEGIN"),
]
TAG_TIMES = [8.1, 8.9, 9.7]           # S3 tags drop
NOTIF_TIMES = [12.1, 12.7, 13.3, 13.9]  # S4 notifications
BUBBLE_TIMES = []

# ---------- generic helpers ----------
_cones = {}
def cone(lx, ly, fy, spread=250, top=22):
    k = (lx, ly, fy, spread, top)
    if k in _cones: return _cones[k]
    q = 4; w, h = W // q, H // q
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); yy *= q; xx *= q
    v = np.clip((yy - ly) / (fy - ly), 0, 1)
    half = top + spread * v
    edge = 1 - np.clip((np.abs(xx - lx) - half * 0.75) / (half * 0.25 + 1), 0, 1)
    inside = ((yy >= ly) & (yy <= fy)).astype(np.float32)
    inten = (0.55 - 0.25 * v) * edge * inside
    pool = np.exp(-(((xx - lx) / (spread + 10)) ** 2 + ((yy - fy) / 34) ** 2))
    below = np.exp(-(((xx - lx) / (spread * 0.8)) ** 2 + ((yy - fy) / 70) ** 2)) * (yy > fy)
    img = cv2.GaussianBlur(inten * 90 + pool * 70 + below * 25, (0, 0), 3)
    _cones[k] = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (W, H))
    return _cones[k]

def add_cone(fr, lx, ly, fy, k, spread=250, top=22):
    cv2.add(fr, cv2.convertScaleAbs(cone(lx, ly, fy, spread, top), alpha=k), dst=fr)

rng = np.random.default_rng(7)
DUST = [(rng.uniform(-1, 1), rng.uniform(0, 1), rng.uniform(0.2, 1), rng.uniform(0, 6.28)) for _ in range(46)]
def dust(fr, t, lx, ly, fy, k, spread=250, top=22):
    for (dx, dy, br, ph) in DUST:
        v = (dy + t * 0.03 * br) % 1.0
        y = ly + 40 + v * (fy - ly - 60)
        half = top + spread * ((y - ly) / (fy - ly))
        x = lx + dx * half * 0.8 + 6 * math.sin(t * 0.6 + ph)
        b = (0.5 + 0.5 * math.sin(t * 1.3 + ph)) * br * k
        cv2.circle(fr, (int(x), int(y)), 2, int(170 * b), -1, cv2.LINE_AA)

def lamp(fr, x, y, k, cord_top=None):
    ct = y - 120 if cord_top is None else cord_top
    cv2.line(fr, (x, ct), (x, y - 30), 80, 2, cv2.LINE_AA)
    pts = np.array([[x - 20, y - 30], [x + 20, y - 30], [x + 38, y], [x - 38, y]], np.int32)
    cv2.fillPoly(fr, [pts], 170, cv2.LINE_AA)
    cv2.ellipse(fr, (x, y + 2), (30, 5), 0, 0, 360, int(120 + 135 * k), -1, cv2.LINE_AA)

def person(fr, x, foot, s=1.0, b=1.0, look=0.0, bow=0.0, bh=150):
    val = int(245 * b)
    bw, rr = int(36 * s), int(34 * s)
    top = int(foot - bh * s)
    x0, x1 = int(x - bw), int(x + bw)
    cv2.ellipse(fr, (int(x), top + rr), (bw, rr), 0, 180, 360, val, -1, cv2.LINE_AA)
    cv2.rectangle(fr, (x0, top + rr), (x1, int(foot)), val, -1)
    y0, y1 = top, int(foot)
    if y1 > y0 + 2:
        g = np.linspace(1.0, 0.5, y1 - y0, dtype=np.float32)[:, None]
        xa, xb = max(x0 - 1, 0), min(x1 + 2, W)
        roi = fr[y0:y1, xa:xb].astype(np.float32)
        fr[y0:y1, xa:xb] = (roi * g).astype(np.uint8)
    hx = int(x + 10 * s * look); hy = int(top - 38 * s + 14 * s * bow)
    cv2.circle(fr, (hx, hy), int(30 * s), val, -1, cv2.LINE_AA)
    return hx, hy

def label(fr, s, x, y=None, op=1.0):
    text_c(fr, s, FONT_LBL, 17, x, (F + 36) if y is None else y, 110, op, spacing=4)

def box(fr, x0, y1, s, val=230, check=0.0, tape=True):
    y0 = y1 - s
    cv2.rectangle(fr, (int(x0), int(y0)), (int(x0 + s), int(y1)), 0, -1)
    cv2.rectangle(fr, (int(x0), int(y0)), (int(x0 + s), int(y1)), val, 3 if s < 160 else 4, cv2.LINE_AA)
    if tape:
        cv2.line(fr, (int(x0 + s / 2), int(y0)), (int(x0 + s / 2), int(y0 + s * 0.28)), int(val * 0.7), 2, cv2.LINE_AA)
    if check > 0.01:
        cv2.rectangle(fr, (int(x0) + 2, int(y0) + 2), (int(x0 + s) - 2, int(y1) - 2), int(230 * check), -1)
        pts = np.array([(x0 + s * 0.24, y0 + s * 0.52), (x0 + s * 0.43, y0 + s * 0.72), (x0 + s * 0.78, y0 + s * 0.3)], np.int32)
        cv2.polylines(fr, [pts], False, int(20 * check + 230 * (1 - check)), max(3, int(s / 25)), cv2.LINE_AA)

def cloud(fr, cx, cy, s, a, rain=0.0, t=0.0):
    if a <= 0.01 or s <= 0.01: return
    w = int(CLOUD_FILL.shape[1] * s * 0.8); h = int(CLOUD_FILL.shape[0] * s * 0.8)
    f = cv2.resize(CLOUD_FILL, (w, h)); e = cv2.resize(CLOUD_EDGE, (w, h))
    blit(fr, f, cx - w / 2, cy - h / 2, 16, a * 0.92)
    blit(fr, e, cx - w / 2, cy - h / 2, 215, a)
    if rain > 0.01:
        for i in range(7):
            x = cx - w * 0.3 + i * w * 0.1
            ph = ((i * 0.37 + t * 1.6) % 1)
            y = cy + h * 0.25 + 14 + ph * 40
            cv2.line(fr, (int(x), int(y)), (int(x - 4), int(y + 16)), int(160 * rain * a * (1 - ph * 0.6)), 2, cv2.LINE_AA)

def phone_icon(fr, x0, y0, x1, y1, glowv=0.0, outline=190, r=6):
    cv2.rectangle(fr, (int(x0), int(y0)), (int(x1), int(y1)), 0, -1)
    rounded_rect(fr, x0, y0, x1, y1, r, outline, 2)
    if glowv > 0.01:
        rounded_rect(fr, x0 + 4, y0 + 4, x1 - 4, y1 - 4, max(2, r - 2), int(250 * glowv))

def blit_rot(fr, val_img, mask, pivot, angle, dst):
    """rotate val/mask around pivot (in image coords) by angle deg; place pivot at dst"""
    h, w = mask.shape
    D = int(math.hypot(w, h)) * 2 + 4
    M = cv2.getRotationMatrix2D(pivot, angle, 1.0)
    M[0, 2] += D / 2 - pivot[0]; M[1, 2] += D / 2 - pivot[1]
    v = cv2.warpAffine(val_img.astype(np.float32), M, (D, D), flags=cv2.INTER_LINEAR)
    m = cv2.warpAffine(mask, M, (D, D), flags=cv2.INTER_LINEAR)
    x, y = int(dst[0] - D / 2), int(dst[1] - D / 2)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + D, W), min(y + D, H)
    if x1 <= x0 or y1 <= y0: return
    mm = m[y0 - y:y1 - y, x0 - x:x1 - x]; vv = v[y0 - y:y1 - y, x0 - x:x1 - x]
    roi = fr[y0:y1, x0:x1].astype(np.float32)
    fr[y0:y1, x0:x1] = (roi * (1 - mm) + vv * mm).astype(np.uint8)

_tags = {}
def tag_sprite(text):
    if text in _tags: return _tags[text]
    P = 10; w, h = 190, 132
    m = np.zeros((h + 2 * P, w + 2 * P), np.uint8)
    pts = np.array([[w / 2, 0], [w, 38], [w, h], [0, h], [0, 38]], np.float32) + P
    cv2.fillPoly(m, [pts.astype(np.int32)], 255, cv2.LINE_AA)
    cv2.circle(m, (int(w / 2 + P), int(30 + P)), 7, 0, -1, cv2.LINE_AA)
    val = np.full(m.shape, 226, np.float32)
    a, b = sprite(text, FONT_PILL, 26, 3)
    ty = int(P + 88 - a.shape[0] / 2); tx = int(P + w / 2 - a.shape[1] / 2)
    val[ty:ty + a.shape[0], tx:tx + a.shape[1]] = val[ty:ty + a.shape[0], tx:tx + a.shape[1]] * (1 - a) + 18 * a
    _tags[text] = (val, m.astype(np.float32) / 255, (w / 2 + P, 30 + P))
    return _tags[text]

# ---------- counter ----------
def counter_at(t):
    i = max(j for j in range(len(SC) - 1) if SC[j] <= t); u = t - SC[i]; s0 = SC[i]
    def ticks(vals, start, step, lbl):
        k = int(clamp((u - start) / step, 0, len(vals) - 1)) if u >= start else 0
        return vals[k], lbl, (s0 if k == 0 else s0 + start + k * step)
    if i == 0: return "3", "DAYS UNTIL DEADLINE", s0
    if i == 1: return "1", "THREAT DETECTED", s0
    if i == 2:
        n = sum(1 for tt in TAG_TIMES if t >= tt + 0.25)
        ct = s0 if n == 0 else TAG_TIMES[n - 1] + 0.25
        return str(n), "FEELINGS ATTACHED", ct
    if i == 3: return ticks(["5 MIN", "20 MIN", "45 MIN", "1 HR", "1.5 HRS", "2 HRS"], 0.5, 0.6, "SCROLLING")
    if i == 4: return ticks(["7 PM", "8 PM", "9 PM", "10 PM", "11 PM", "12 AM", "1 AM"], 0.3, 0.5, "STILL NOT STARTED")
    if i == 5:
        laps = loop_laps(u); n = min(4, int(laps) + 1)
        ct = s0 if n == 1 else s0 + loop_time_for_lap(n - 1)
        return str(n), "TIMES TODAY", ct
    if i == 6: return "100%", "OF THE TASK AT ONCE", s0
    if i == 7: return "2 MIN", "THE FIRST STEP", s0
    if i == 8:
        el = int(max(0.0, u - 0.8)); s = 120 - el
        return f"{s // 60}:{s % 60:02d}", "TWO MINUTES", (s0 if el == 0 else s0 + 0.8 + el)
    if i == 9: return "DAY 1", "STARTED", s0
    return "", "", s0

LOOP_D = 4.5
def loop_laps(u): return 3.6 * (clamp(u / LOOP_D)) ** 1.5 + 0.0
def loop_time_for_lap(n): return LOOP_D * (n / 3.6) ** (1 / 1.5)

def draw_counter(fr, t):
    val, lbl, ct = counter_at(t)
    if not val: return
    a = sramp(t, ct, ct + 0.2)
    if ct not in SC: a = lerp(0.55, 1.0, sramp(t, ct, ct + 0.12))
    text_c(fr, val, FONT_NUM, 150, 540, 392 + 18 * (1 - a), 232, a)
    text_c(fr, lbl, FONT_LBL, 22, 540, 446, 120, 1.0, spacing=7)

# ---------- scenes (u = local time) ----------
def s1_looming(fr, t, u):
    k = 0.5
    add_cone(fr, 250, 700, F, k, spread=150); dust(fr, t, 250, 700, F, k, spread=150)
    dashed_h(fr, F, 0, W, 55)
    lamp(fr, 250, 700, k)
    dy = (1 - ease_out_bounce(ramp(u, 0.0, 0.7))) * -900
    s = 440
    box(fr, 470, F + dy, s)
    label(fr, "THE TASK", 470 + s / 2, op=1.0 if u > 0.7 else 0)
    shake = math.sin(u * 60) * 6 * (1 - ramp(u, 0.45, 0.9)) if u > 0.45 else 0
    person(fr, 250 + shake, F, 0.85, b=1.0, look=0.6 * sramp(u, 0.8, 1.3))
    label(fr, "YOU", 250)

def s2_alarm(fr, t, u):
    k = 0.35
    add_cone(fr, 540, 600, F, k, spread=320, top=30)
    dashed_h(fr, F, 0, W, 55)
    hx, hy = person(fr, 540, F, 2.2, b=0.9)
    # alarm rings
    for i in range(4):
        ph = (u * 0.9 + i * 0.25) % 1.0
        if u < 0.3 + i * 0.15: continue
        r = int(80 + ph * 330)
        cv2.circle(fr, (hx, hy), r, int(200 * (1 - ph) ** 1.5), 3, cv2.LINE_AA)
    # warning sign inside head
    pulse = 0.6 + 0.4 * abs(math.sin(u * 7))
    tri = np.array([[hx, hy - 36], [hx + 38, hy + 28], [hx - 38, hy + 28]], np.int32)
    cv2.polylines(fr, [tri], True, int(25), 5, cv2.LINE_AA)
    cv2.line(fr, (hx, hy - 12), (hx, hy + 8), 25, 6, cv2.LINE_AA)
    cv2.circle(fr, (hx, hy + 18), 4, 25, -1, cv2.LINE_AA)
    # little task box on the right, connected by a dashed sight line
    bx = 860; s = 70
    box(fr, bx, F, s)
    label(fr, "THE TASK", bx + s / 2)
    label(fr, "YOUR BRAIN", hx, hy - 105, op=sramp(u, 0.4, 0.8))
    n = int(ramp(u, 0.2, 1.2) * 12)
    for j in range(n):
        p0 = (lerp(bx, hx + 70, j / 12), lerp(F - s, hy, j / 12))
        p1 = (lerp(bx, hx + 70, (j + 0.5) / 12), lerp(F - s, hy, (j + 0.5) / 12))
        cv2.line(fr, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 150, 2, cv2.LINE_AA)

def s3_tags(fr, t, u):
    k = 0.45
    add_cone(fr, 560, 640, F, k, spread=260); dust(fr, t, 560, 640, F, k, spread=260)
    dashed_h(fr, F, 0, W, 55)
    lamp(fr, 560, 640, k)
    s = 260; x0 = 430
    box(fr, x0, F, s)
    label(fr, "THE TASK", x0 + s / 2)
    person(fr, 200, F, 0.9, b=0.85, look=-0.7)
    label(fr, "YOU", 200)
    anchors = [(x0 + 50, F - s), (x0 + s / 2, F - s), (x0 + s - 50, F - s)]
    texts = ["BORING", "HARD", "SCARY"]
    for i, (tt, txt) in enumerate(zip(TAG_TIMES, texts)):
        lt = t - tt
        if lt < 0: continue
        drop = ease_out_back(ramp(lt, 0, 0.35))
        hang = [150, 220, 165][i]
        ax, ay = anchors[i]
        hole = (ax + [-150, 0, 150][i] * 0.6, ay - 30 - hang * 0 - 0) if False else None
        # tag hangs ABOVE the box like a balloon string? -> hang from a bar above the box instead
        bar_y = 760
        px = [x0 - 20, x0 + s / 2, x0 + s + 20][i]
        py = bar_y + hang * drop
        cv2.line(fr, (int(px), bar_y), (int(px), int(py)), 120, 2, cv2.LINE_AA)
        ang = 14 * math.sin(lt * 4.5 + i) * math.exp(-lt * 1.2) + [6, -3, -7][i]
        val, m, piv = tag_sprite(txt)
        blit_rot(fr, val, m * min(1, lt / 0.12), piv, ang, (px, py))
    if t >= TAG_TIMES[0]:
        cv2.line(fr, (x0 - 60, 760), (x0 + s + 60, 760), 150, 2, cv2.LINE_AA)

def feed_canvas(w, h, off, b):
    c = np.zeros((h, w), np.uint8) + int(18 * b)
    y = -int(off % 150)
    while y < h:
        rounded_rect(c, 14, y + 10, w - 14, y + 132, 10, int(70 * b))
        cv2.rectangle(c, (28, y + 22), (w - 28, y + 92), int(120 * b), -1)
        cv2.line(c, (28, y + 108), (int(w * 0.6), y + 108), int(150 * b), 4, cv2.LINE_AA)
        cv2.circle(c, (w - 40, y + 112), 7, int(170 * b), 2, cv2.LINE_AA)
        y += 150
    return c

def s4_phone(fr, t, u):
    pg = sramp(u, 0.1, 0.6)
    px0, py0, px1, py1 = 390, 600, 690, 1150
    # light from the phone onto the floor
    add_cone(fr, 540, 1150, F + 60, 0.35 * pg, spread=260, top=150)
    dashed_h(fr, F, 0, W, 55)
    cv2.rectangle(fr, (px0, py0), (px1, py1), 0, -1)
    rounded_rect(fr, px0, py0, px1, py1, 36, 225, 4)
    scroll = (u ** 1.8) * 420
    c = feed_canvas(px1 - px0 - 36, py1 - py0 - 70, scroll, pg)
    fr[py0 + 35:py0 + 35 + c.shape[0], px0 + 18:px0 + 18 + c.shape[1]] = np.maximum(fr[py0 + 35:py0 + 35 + c.shape[0], px0 + 18:px0 + 18 + c.shape[1]], c)
    cv2.line(fr, (510, py0 + 18), (570, py0 + 18), 150, 4, cv2.LINE_AA)
    person(fr, 220, F, 0.8, b=0.8 + 0.2 * pg, look=0.9)
    label(fr, "YOU", 220)
    notes = [("+1 LIKE", 790, 690), ("NEW VIDEO", 290, 760), ("3 MESSAGES", 810, 900), ("+12 LIKES", 270, 940)]
    for (txt, x, y), nt in zip(notes, NOTIF_TIMES):
        lt = t - nt
        if lt < 0: continue
        o = 1 - ramp(lt, 1.3, 1.7)
        draw_pill(fr, txt, x, y - 30 * ramp(lt, 0, 1.7), min(1, lt * 6) * o, scale=0.75 * max(0.01, ease_out_back(ramp(lt, 0, 0.3))), size=26, spacing=3)

DY = 38
def desk_scene(fr, t, st):
    """side view desk; st: dict with spot, fig, look, phone, laptop, box(s) or None, check, cloud(s,a), rain, typing"""
    k = st['spot']
    add_cone(fr, 430, 662 + DY, F, k); dust(fr, t, 430, 662 + DY, F, k)
    dashed_h(fr, F, 0, W, 55)
    lamp(fr, 430, 662 + DY, k, cord_top=560)
    # sitting figure
    person(fr, 430, 1186 + DY, 1.0, b=st['fig'], look=st['look'], bow=st.get('bow', 0), bh=108)
    cv2.line(fr, (330, 1186 + DY), (890, 1186 + DY), 225, 4, cv2.LINE_AA)
    cv2.line(fr, (352, 1188 + DY), (352, F - 2), 150, 2, cv2.LINE_AA)
    cv2.line(fr, (868, 1188 + DY), (868, F - 2), 150, 2, cv2.LINE_AA)
    phone_icon(fr, 497, 1128 + DY, 531, 1183 + DY, st['phone'])
    lt = st['laptop']
    cv2.rectangle(fr, (575, 1092 + DY), (685, 1176 + DY), 0, -1)
    if lt > 0.01:
        cv2.rectangle(fr, (579, 1096 + DY), (681, 1172 + DY), int(205 * lt), -1)
        ty = st.get('typing', 0)
        for i, ln in enumerate([70, 52, 62, 40]):
            p = clamp(ty * 4 - i)
            if p > 0: cv2.line(fr, (594, 1114 + DY + i * 14), (594 + int(ln * p), 1114 + DY + i * 14), int(40 * lt), 3, cv2.LINE_AA)
    cv2.rectangle(fr, (575, 1092 + DY), (685, 1176 + DY), 225, 3, cv2.LINE_AA)
    cv2.line(fr, (630, 1176 + DY), (630, 1186 + DY), 225, 3, cv2.LINE_AA)
    if st['box'] is not None:
        s = st['box']; box(fr, 720, 1184 + DY, s, check=st.get('check', 0))
        label(fr, "THE TASK", 720 + s / 2)
    label(fr, "YOU", 430)
    cs, ca = st['cloud']
    cloud(fr, 430, 900 + DY, cs, ca, st.get('rain', 0), t)

def s5_time(fr, t, u):
    p = ramp(u, 0.3, 3.6)
    # window
    wx0, wy0, wx1, wy1 = 140, 600, 330, 800
    sky = int(lerp(60, 6, p))
    cv2.rectangle(fr, (wx0, wy0), (wx1, wy1), sky, -1)
    if p > 0.5:
        cv2.circle(fr, (285, 645), 16, int(200 * sramp(p, 0.5, 0.8)), -1, cv2.LINE_AA)
        cv2.circle(fr, (293, 639), 14, sky, -1, cv2.LINE_AA)
    cv2.rectangle(fr, (wx0, wy0), (wx1, wy1), 200, 3, cv2.LINE_AA)
    cv2.line(fr, ((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1), 200, 2, cv2.LINE_AA)
    cv2.line(fr, (wx0, (wy0 + wy1) // 2), (wx1, (wy0 + wy1) // 2), 200, 2, cv2.LINE_AA)
    # clock
    cx, cy = 860, 700
    cv2.circle(fr, (cx, cy), 62, 0, -1); cv2.circle(fr, (cx, cy), 62, 210, 3, cv2.LINE_AA)
    for i in range(12):
        a = i * math.pi / 6
        cv2.line(fr, (int(cx + 50 * math.cos(a)), int(cy + 50 * math.sin(a))), (int(cx + 56 * math.cos(a)), int(cy + 56 * math.sin(a))), 150, 2, cv2.LINE_AA)
    hrs = 7 + p * 6
    am = (hrs % 1) * 2 * math.pi - math.pi / 2; ah = (hrs % 12) / 12 * 2 * math.pi - math.pi / 2
    cv2.line(fr, (cx, cy), (int(cx + 44 * math.cos(am)), int(cy + 44 * math.sin(am))), 220, 3, cv2.LINE_AA)
    cv2.line(fr, (cx, cy), (int(cx + 28 * math.cos(ah)), int(cy + 28 * math.sin(ah))), 220, 5, cv2.LINE_AA)
    st = dict(spot=lerp(0.32, 0.18, p), fig=lerp(0.85, 0.6, p), look=1.0 - sramp(p, 0.7, 1.0) * 1.0, bow=sramp(p, 0.7, 1.0),
              phone=lerp(1.0, 0.25, sramp(p, 0.7, 1.0)), laptop=0, box=lerp(82, 120, p), cloud=(lerp(0.6, 1.0, p), sramp(p, 0.4, 0.8)),
              rain=sramp(p, 0.7, 1.0))
    desk_scene(fr, t, st)

def s6_loop(fr, t, u):
    cx, cy, R = 540, 960, 270
    a_in = sramp(u, 0, 0.4)
    cv2.circle(fr, (cx, cy), R, int(80 * a_in), 2, cv2.LINE_AA)
    laps = loop_laps(u)
    ang = -math.pi / 2 + laps * 2 * math.pi
    # trail
    for j in range(40):
        a0 = ang - j * 0.05 * (1 + laps * 0.3)
        a1 = a0 - 0.05 * (1 + laps * 0.3)
        v = int(240 * (1 - j / 40) ** 2 * a_in)
        cv2.line(fr, (int(cx + R * math.cos(a0)), int(cy + R * math.sin(a0))), (int(cx + R * math.cos(a1)), int(cy + R * math.sin(a1))), v, 5, cv2.LINE_AA)
    # chevrons
    for q in range(4):
        a = -math.pi / 4 + q * math.pi / 2
        px, py = cx + R * math.cos(a), cy + R * math.sin(a)
        tx, ty = -math.sin(a), math.cos(a)
        nx, ny = math.cos(a), math.sin(a)
        p1 = (px - 14 * tx + 12 * nx, py - 14 * ty + 12 * ny); p2 = (px, py); p3 = (px - 14 * tx - 12 * nx, py - 14 * ty - 12 * ny)
        cv2.polylines(fr, [np.array([p1, p2, p3], np.int32)], False, int(150 * a_in), 3, cv2.LINE_AA)
    nodes = [(-90, "THE TASK"), (0, "BAD FEELING"), (90, "ESCAPE"), (180, "GUILT")]
    frac = (laps % 1.0)
    for i, (deg, name) in enumerate(nodes):
        a = math.radians(deg)
        nx, ny = int(cx + R * math.cos(a)), int(cy + R * math.sin(a))
        appear = sramp(u, 0.1 + i * 0.15, 0.4 + i * 0.15)
        if appear < 0.01: continue
        node_frac = ((deg + 90) / 360.0)
        d = abs(((frac - node_frac + 0.5) % 1.0) - 0.5)
        hit = math.exp(-(d * 18) ** 2) if u > 0.4 else 0
        r = int(72 * lerp(0.6, 1, ease_out_back(appear)) * (1 + 0.12 * hit))
        cv2.circle(fr, (nx, ny), r, 0, -1, cv2.LINE_AA)
        cv2.circle(fr, (nx, ny), r, int((170 + 85 * hit) * appear), 3, cv2.LINE_AA)
        if i == 0: box(fr, nx - 26, ny + 26, 52, val=int(220 * appear))
        elif i == 1: cloud(fr, nx, ny, 0.42, appear)
        elif i == 2: phone_icon(fr, nx - 16, ny - 28, nx + 16, ny + 28, glowv=0.8 * appear)
        else: person(fr, nx, ny + 40, 0.45, b=0.7 * appear, bow=1.0)
        ly = ny + r + 34 if deg != -90 else ny - r - 18
        lx = nx
        if deg == 0: lx, ly = nx, ny + r + 34
        text_c(fr, name, FONT_LBL, 19, lx, ly, int(150 * appear), 1.0, spacing=4)
    # moving dot
    dx, dy = int(cx + R * math.cos(ang)), int(cy + R * math.sin(ang))
    cv2.circle(fr, (dx, dy), 13, int(250 * a_in), -1, cv2.LINE_AA)
    # tiny figure stuck in the middle
    person(fr, cx, cy + 70, 0.8, b=0.6, bow=0.6)

MTN = np.array([(40, F), (250, 1060), (330, 1120), (560, 690), (700, 880), (780, 820), (1040, F)], np.int32)
def mountain(fr, b=1.0, flag=1.0):
    layer = np.zeros_like(fr)
    cv2.fillPoly(layer, [MTN], 14, cv2.LINE_AA)
    fr[:] = np.maximum(fr, layer)
    cv2.polylines(fr, [MTN], False, int(210 * b), 3, cv2.LINE_AA)
    # snow cap line
    cv2.polylines(fr, [np.array([(495, 780), (530, 800), (560, 770), (595, 805), (625, 785)], np.int32)], False, int(150 * b), 2, cv2.LINE_AA)
    # dashed trail
    pts = [(150, F - 4), (260, 1200), (330, 1215), (420, 1080), (470, 960), (520, 830), (560, 700)]
    for (a, c) in zip(pts[:-1], pts[1:]):
        for j in range(6):
            p0 = (lerp(a[0], c[0], j / 6), lerp(a[1], c[1], j / 6)); p1 = (lerp(a[0], c[0], (j + 0.5) / 6), lerp(a[1], c[1], (j + 0.5) / 6))
            cv2.line(fr, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), int(90 * b), 2, cv2.LINE_AA)
    if flag > 0:
        cv2.line(fr, (560, 690), (560, 600), int(200 * b), 3, cv2.LINE_AA)
        cv2.fillPoly(fr, [np.array([(562, 600), (620, 618), (562, 636)], np.int32)], int(220 * b), cv2.LINE_AA)

def s7_mountain(fr, t, u):
    add_cone(fr, 150, 560, F, 0.18, spread=120)
    dashed_h(fr, F, 0, W, 55)
    mountain(fr, sramp(u, 0, 0.5))
    person(fr, 150, F, 0.42, b=0.9, look=0.4)
    label(fr, "YOU", 150)
    label(fr, "DONE", 640, 590, op=sramp(u, 0.6, 1.0))

def s8_step(fr, t, u):
    add_cone(fr, 230, 900, F, 0.55 * sramp(u, 0.2, 0.8), spread=150)
    dashed_h(fr, F, 0, W, 55)
    mountain(fr, lerp(1, 0.3, sramp(u, 0.1, 0.8)))
    bo = sramp(u, 0.4, 0.9)
    sx0, sx1, sy0 = 205, 285, F - 26
    cv2.rectangle(fr, (sx0, sy0), (sx1, F), int(40 * bo), -1)
    cv2.rectangle(fr, (sx0, sy0), (sx1, F), int(240 * bo), 3, cv2.LINE_AA)
    # hop onto the step
    hp = ramp(u, 1.3, 1.9)
    x = lerp(150, 245, smooth(hp)); foot = lerp(F, sy0, smooth(hp)) - math.sin(hp * math.pi) * 45
    person(fr, x, foot, 0.42, b=lerp(0.9, 1.0, hp), look=0.4)
    if u > 1.9:
        r = (u - 1.9) * 120
        cv2.circle(fr, (245, sy0), int(20 + r), int(200 * max(0, 1 - (u - 1.9) / 0.8)), 2, cv2.LINE_AA)
    text_c(fr, "STEP 1", FONT_LBL, 11, 345, F - 8, int(190 * bo), 1.0, spacing=3)

def s9_start(fr, t, u):
    st = dict(spot=lerp(0.25, 0.6, sramp(u, 0.5, 2.5)), fig=lerp(0.7, 0.95, sramp(u, 0.5, 2.5)), look=0.0, bow=1 - sramp(u, 0, 0.5),
              phone=0, laptop=sramp(u, 0.3, 0.8), typing=ramp(u, 0.8, 3.6), box=lerp(120, 48, sramp(u, 1.2, 3.0)),
              cloud=(lerp(1.0, 0.4, sramp(u, 1.2, 3.0)), lerp(1.0, 0.0, sramp(u, 1.2, 3.2))), rain=1 - sramp(u, 0.6, 1.4))
    desk_scene(fr, t, st)

def s10_finish(fr, t, u):
    k = lerp(0.7, 1.05, sramp(u, 0, 1.2))
    add_cone(fr, 540, 640, F, k, spread=300); dust(fr, t, 540, 640, F, k * 1.3, spread=300)
    dashed_h(fr, F, 0, W, 55)
    lamp(fr, 540, 640, k)
    person(fr, 470, F, 1.35, b=1.0, look=0.5)
    label(fr, "YOU", 470)
    box(fr, 600, F, 110, check=sramp(u, 0.5, 0.9))
    label(fr, "THE TASK", 655)
    # rising sparkles
    for i in range(14):
        ph = (u * 0.35 + i / 14) % 1
        x = 470 + 160 * math.sin(i * 2.3) + 10 * math.sin(u * 2 + i)
        y = F - 40 - ph * 520
        cv2.circle(fr, (int(x), int(y)), 3, int(220 * math.sin(ph * math.pi) * sramp(u, 0.5, 1.2)), -1, cv2.LINE_AA)

if os.environ.get('TIMING'):
    import json as _j
    _T = _j.load(open(os.environ['TIMING']))
    SC = _T['SC']; CAPS = [tuple(c) for c in _T['CAPS']]; PILLS = [tuple(p) for p in _T['PILLS']]
    TAG_TIMES = _T['TAG_TIMES']; NOTIF_TIMES = _T['NOTIF_TIMES']

SCENES = [s1_looming, s2_alarm, s3_tags, s4_phone, s5_time, s6_loop, s7_mountain, s8_step, s9_start, s10_finish]

# camera: (scale_start, scale_end, world_center_start, world_center_end, screen_center)
CAMS = [
    (1.15, 1.25, (560, 1050), (560, 1080), (540, 1040)),   # low push-in on the looming box
    (1.0, 1.08, (540, 900), (540, 960), (540, 960)),        # tilt down onto the alarm
    (1.12, 1.12, (470, 1030), (600, 1030), (540, 1020)),    # slow pan right across the tags
    (1.0, 1.1, (540, 900), (540, 900), (540, 960)),         # push into the phone
    (1.18, 1.22, (560, 880), (540, 880), (540, 880)),       # desk, gentle drift
    (1.05, 0.95, (540, 960), (540, 960), (540, 960)),       # pull out of the loop
    (1.05, 1.0, (540, 1000), (540, 1000), (540, 980)),      # wide on the mountain
    (2.6, 2.9, (235, 1240), (240, 1250), (540, 1180)),      # tight on the first step
    (1.3, 1.22, (520, 1060), (560, 960), (540, 960)),       # desk, pull back as things improve
    (1.1, 1.2, (540, 1050), (540, 1050), (540, 1030)),      # finale push-in
]

def frame(t):
    i = max(j for j in range(len(SC) - 1) if SC[j] <= t)
    if i >= len(SCENES):
        fr = np.zeros((H, W), np.uint8)
        o = sramp(t, SC[10] + 0.15, SC[10] + 0.7)
        text_c(fr, "YOU'RE NOT LAZY.", FONT_NUM, 92, 540, 930, 240, o)
        text_c(fr, "@inner.psyk", FONT_LBL, 46, 540, 1040, 225, sramp(t, SC[10] + 0.6, SC[10] + 1.1))
        text_c(fr, "FOLLOW FOR MORE", FONT_LBL, 22, 540, 1100, 120, sramp(t, SC[10] + 0.9, SC[10] + 1.4), spacing=7)
        return glow(fr, 0.6)
    u = t - SC[i]; d = SC[i + 1] - SC[i]; p = smooth(u / d)
    fr = np.zeros((H, W), np.uint8)
    SCENES[i](fr, t, u)
    s0, s1, c0, c1, sc = CAMS[i]
    s = lerp(s0, s1, p); cx = lerp(c0[0], c1[0], p); cy = lerp(c0[1], c1[1], p)
    M = np.float32([[s, 0, sc[0] - s * cx], [0, s, sc[1] - s * cy]])
    fr = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR)
    # keep the top band clear for the counter, and the bottom band for captions
    fr[:500] = (fr[:500].astype(np.float32) * np.linspace(0, 1, 500, dtype=np.float32)[:, None] ** 0.8).astype(np.uint8)
    fr = glow(fr)
    draw_counter(fr, t)
    text_c(fr, "@inner.psyk", FONT_LBL, 26, 900, 560, 175, 0.85)
    for (a, b, sx) in PILLS:
        if a <= t < b:
            o = sramp(t, a, a + 0.25) * (1 - ramp(t, b - 0.2, b))
            draw_pill(fr, sx, 540, 1462, o, scale=lerp(0.9, 1.0, o))
    draw_caption(fr, t)
    fin = 0.35 if i == 0 else 0.12
    fade = sramp(u, 0, fin) * (1 - sramp(u, d - 0.1, d))
    if i == 9: fade = sramp(u, 0, 0.12) * (1 - sramp(u, d - 0.35, d))
    if fade < 1: fr = cv2.convertScaleAbs(fr, alpha=fade)
    return fr

def draw_caption(fr, t):
    for c in CAPS:
        a, b, s = c[:3]
        if not (a <= t < b): continue
        sp = [(sprite(w, FONT_ITA if it else FONT_CAP, 64 if it else 52), it) for w, it in parse_words(s)]
        space = 15
        total = sum(x[0][0].shape[1] for x in sp) + space * (len(sp) - 1)
        x = 540 - total / 2; base = 1600
        win = c[3] if len(c) > 3 else min(0.95, (b - a) * 0.55)
        fo = 1 - ramp(t, b - 0.18, b)
        for i, ((al, bl), it) in enumerate(sp):
            st = a + i * win / len(sp)
            o = sramp(t, st, st + 0.16) * fo
            blit(fr, al, x, base - bl + 10 * (1 - o), 255 if it else 232, o)
            x += al.shape[1] + space

def render_segment(idx, outdir):
    a, b = SC[idx], SC[idx + 1]
    f0, f1 = int(round(a * FPS)), int(round(b * FPS))
    tmp = os.path.join(outdir, f"seg{idx:02d}.tmp.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS), tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(f0, f1): p.stdin.write(frame(k / FPS).tobytes())
    p.stdin.close()
    if p.wait() == 0: os.replace(tmp, os.path.join(outdir, f"seg{idx:02d}.mp4"))
    else: raise SystemExit(f"segment {idx} failed")

def sfx_events():
    ev = []
    prev = None
    for k in range(int(SC[-1] * FPS)):
        t = k / FPS
        v = counter_at(t)[0] if t < SC[10] else ""
        if prev is not None and v != prev and v: ev.append((t, "tick"))
        prev = v
    for p_ in PILLS: ev.append((p_[0], "pop"))
    for tt in TAG_TIMES: ev.append((tt, "pop"))
    for tt in NOTIF_TIMES: ev.append((tt, "pop"))
    ev.append((0.55, "thud"))
    for s in SC[1:11]: ev.append((s - 0.05, "whoosh"))
    ev.append((SC[9] + 0.6, "chime"))
    return ev

if __name__ == "__main__":
    if sys.argv[1] == "stills":
        out = sys.argv[2]
        for ts in sys.argv[3:]: cv2.imwrite(os.path.join(out, f"n_{ts}.png"), frame(float(ts)))
    elif sys.argv[1] == "seg":
        for i in sys.argv[3:]: render_segment(int(i), sys.argv[2])
