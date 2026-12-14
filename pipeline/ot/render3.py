import sys, os, math, json, subprocess
sys.path.insert(0, '/home/claude/psy')
import numpy as np, cv2
from render import (W, H, FPS, FONT_NUM, FONT_LBL, FONT_CAP, FONT_ITA, FONT_PILL, clamp, ramp, smooth, sramp, lerp,
                    ease_out_back, sprite, blit, text_c, dashed_h, rounded_rect, draw_pill, glow, parse_words)
from render2 import person, box, cloud, lamp, add_cone, dust, label, phone_icon

F = 1300
OFF = 0.3
segs = json.load(open('/home/claude/ot/segs.json'))
S = [(a + OFF, b + OFF) for a, b in segs]
CAPTXT = ["You replay one conversation", "a *hundred* times.", "It's not because something is *wrong* with you.",
          "Your brain thinks it's *solving* a problem.", "It's searching for the *mistake,*", "so it never happens again.",
          "But there's *nothing* left to fix.", "So the loop just...", "keeps *running.*", "Every replay feels like *progress.*",
          "But you're not learning anything *new.*", "You're just feeling the same thing...", "*again.*",
          "Overthinking feels like *control.*", "It's actually *fear...*", "in *disguise.*", "So try this.",
          "Ask yourself *one* question.", "Can I do something about this...", "*right now?* If yes...", "do it.",
          "If no...", "write it *down...*", "and close the notebook.", "Your brain lets *go...*",
          "once it knows it won't *forget.*", "You don't need to solve every thought.", "Some thoughts...",
          "just need to be *put down.*"]
# scene -> first segment index
SCENE_SEG = [0, 2, 4, 7, 10, 13, 16, 20, 24]
SC = [0.0] + [S[i][0] - 0.2 for i in SCENE_SEG[1:]]
SC.append(S[-1][1] + 0.7)
SC.append(SC[-1] + 2.6)
CAPS = []
for i, (a, b) in enumerate(S):
    nxt = S[i + 1][0] - 0.08 if i + 1 < len(S) else SC[-2] - 0.05
    sc_end = min(x for x in SC if x > a)
    CAPS.append((a, min(nxt, sc_end - 0.05), CAPTXT[i], (b - a) * 0.85))
PILLS = [(S[3][0], SC[2], "IT'S TRYING TO HELP"), (S[6][0], SC[3], "NOTHING LEFT TO FIX"),
         (S[9][0], SC[4], "FEELS LIKE PROGRESS"), (S[12][0], SC[5], "SAME FEELING, AGAIN"),
         (S[14][0], SC[6], "FEAR IN DISGUISE"), (S[17][0], SC[7], "ONE QUESTION"),
         (S[21][0], SC[8], "WRITE IT DOWN"), (S[27][0], SC[9], "PUT IT DOWN")]

def dur(i): return SC[i + 1] - SC[i]

# ---------- counters ----------
def counter_at(t):
    i = max(j for j in range(len(SC) - 1) if SC[j] <= t); u = t - SC[i]; s0 = SC[i]
    def ticks(vals, start, step, lbl):
        k = int(clamp((u - start) / step, 0, len(vals) - 1)) if u >= start else 0
        return vals[k], lbl, (s0 if k == 0 else s0 + start + k * step)
    if i == 0: return ticks(["1", "3", "8", "17", "42", "100"], 0.6, 0.5, "REPLAYS")
    if i == 1: return "1", "PROBLEM TO SOLVE", s0
    if i == 2: return "0", "MISTAKES FOUND", s0
    if i == 3: return ticks(["LAP 1", "LAP 2", "LAP 3", "LAP 4", "LAP 5", "LAP 6", "LAP 7"], 0.5, 0.55, "GOING NOWHERE")
    if i == 4: return "0", "NEW INFORMATION", s0
    if i == 5:
        return ("100%", "FEELS LIKE CONTROL", s0) if t < S[14][0] else ("FEAR", "WHAT'S UNDERNEATH", S[14][0])
    if i == 6: return "1", "QUESTION", s0
    if i == 7: return "2", "OPTIONS", s0
    if i == 8: return "0", "LOOPS RUNNING", s0
    return "", "", s0

def draw_counter(fr, t):
    val, lbl, ct = counter_at(t)
    if not val: return
    a = sramp(t, ct, ct + 0.2)
    if ct not in SC: a = lerp(0.55, 1.0, sramp(t, ct, ct + 0.12))
    text_c(fr, val, FONT_NUM, 150, 540, 392 + 18 * (1 - a), 232, a)
    text_c(fr, lbl, FONT_LBL, 22, 540, 446, 120, 1.0, spacing=7)

# ---------- small drawing helpers ----------
def bubble(fr, cx, cy, w, h, val, op=1.0, lines=3, tail=-1):
    if op <= 0.01: return
    layer = np.zeros_like(fr)
    rounded_rect(layer, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, min(22, h / 2 - 1), 255)
    tx = cx + tail * w * 0.25
    cv2.fillPoly(layer, [np.array([(tx - 12, cy + h / 2 - 2), (tx + 12, cy + h / 2 - 2), (tx + tail * 18, cy + h / 2 + 22)], np.int32)], 255, cv2.LINE_AA)
    m = layer.astype(np.float32) / 255 * op
    y0, y1 = int(cy - h / 2) - 3, int(cy + h / 2) + 26
    x0, x1 = int(cx - w / 2) - 3, int(cx + w / 2) + 4
    sub = fr[y0:y1, x0:x1].astype(np.float32)
    fr[y0:y1, x0:x1] = (sub * (1 - m[y0:y1, x0:x1]) + val * m[y0:y1, x0:x1]).astype(np.uint8)
    for k in range(lines):
        ly = cy - h / 2 + (k + 1) * h / (lines + 1)
        ln = w * (0.7 if k < lines - 1 else 0.45)
        cv2.line(fr, (int(cx - w * 0.35), int(ly)), (int(cx - w * 0.35 + ln), int(ly)), int(val * (1 - op) + 25 * op), 4, cv2.LINE_AA)

def gear(fr, cx, cy, r, teeth, ang, val, thick=-1):
    pts = []
    n = teeth * 4
    for k in range(n):
        a = ang + k * 2 * math.pi / n
        rr = r if (k % 4) in (0, 1) else r * 0.8
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    pts = np.array(pts, np.int32)
    if thick < 0:
        cv2.fillPoly(fr, [pts], val, cv2.LINE_AA)
    else:
        cv2.polylines(fr, [pts], True, val, thick, cv2.LINE_AA)
    cv2.circle(fr, (int(cx), int(cy)), int(r * 0.28), 0 if thick < 0 else val, -1 if thick < 0 else thick, cv2.LINE_AA)

def rewind_icon(fr, cx, cy, s, val):
    for dx in (-s * 0.55, s * 0.45):
        p = np.array([(cx + dx + s * 0.5, cy - s * 0.5), (cx + dx + s * 0.5, cy + s * 0.5), (cx + dx - s * 0.5, cy)], np.int32)
        cv2.fillPoly(fr, [p], val, cv2.LINE_AA)

def notebook(fr, cx, base, w, h, closed, val=220, writing=0.0):
    """closed: 0 open (two pages), 1 shut"""
    lw = w / 2
    cv2.rectangle(fr, (int(cx - w / 2 - 4), int(base - h)), (int(cx + w / 2 + 4), int(base)), 0, -1)
    # left page
    cv2.rectangle(fr, (int(cx - lw), int(base - h)), (int(cx), int(base)), val, 3, cv2.LINE_AA)
    for k in range(5):
        y = base - h + 30 + k * (h - 50) / 5
        p = clamp(writing * 5 - k)
        if p > 0: cv2.line(fr, (int(cx - lw + 20), int(y)), (int(cx - lw + 20 + (lw - 40) * p), int(y)), int(val * 0.7), 3, cv2.LINE_AA)
    # right page/cover swinging over (perspective squash)
    c = smooth(closed)
    rx = cx + lw * (1 - 2 * c)
    pts = np.array([(cx, base - h), (rx, base - h - 18 * math.sin(c * math.pi)), (rx, base + 18 * math.sin(c * math.pi) * 0), (cx, base)], np.int32)
    if c > 0.5:
        cv2.fillPoly(fr, [pts], int(30 + 30 * c), cv2.LINE_AA)
    cv2.polylines(fr, [pts], True, val, 3, cv2.LINE_AA)
    if c > 0.98:
        cv2.line(fr, (int(cx - lw + 14), int(base - h + 14)), (int(cx - lw + 14), int(base - 14)), int(val * 0.6), 2, cv2.LINE_AA)

# ---------- scenes ----------
def sA_replay(fr, t, u):
    d = dur(0)
    add_cone(fr, 540, 620, F, 0.4, spread=380, top=40)
    dashed_h(fr, F, 0, W, 55)
    person(fr, 330, F, 1.1, b=0.95, look=0.7)
    person(fr, 750, F, 1.1, b=0.7, look=-0.7)
    label(fr, "YOU", 330); label(fr, "THEM", 750)
    # conversation replays: bubbles alternate, cycle speeding up
    rate = 1.2 + u * 1.6
    ph = (u * rate) % 2.0
    side = int(ph) % 2
    o = math.sin((ph % 1.0) * math.pi)
    if side == 0: bubble(fr, 390, 960, 170, 80, 210, o, 2, tail=-1)
    else: bubble(fr, 690, 960, 170, 80, 210, o, 2, tail=1)
    # rewind icon + scrub bar
    ro = sramp(u, 0.3, 0.7)
    rewind_icon(fr, 540, 740, 46 * (1 + 0.08 * math.sin(u * 9)), int(230 * ro))
    bx0, bx1, by = 330, 750, 830
    cv2.line(fr, (bx0, by), (bx1, by), int(80 * ro), 3, cv2.LINE_AA)
    pp = (u * rate * 0.5) % 1.0
    cv2.line(fr, (bx0, by), (int(bx0 + (bx1 - bx0) * pp), by), int(220 * ro), 3, cv2.LINE_AA)
    cv2.circle(fr, (int(bx0 + (bx1 - bx0) * pp), by), 8, int(240 * ro), -1, cv2.LINE_AA)

def sB_gears(fr, t, u):
    add_cone(fr, 540, 600, F, 0.35, spread=320, top=30)
    dashed_h(fr, F, 0, W, 55)
    hx, hy = person(fr, 540, F, 2.6, b=0.92)
    r = int(30 * 2.6)
    # gears inside the head (dark on the glowing head)
    gear(fr, hx - 22, hy - 8, 34, 8, u * 2.2, 30)
    gear(fr, hx + 30, hy + 22, 24, 6, -u * 3.1 + 0.3, 30)
    gear(fr, hx + 26, hy - 34, 16, 5, -u * 4 + 0.1, 45)
    # thinking sparks around head
    for k in range(6):
        a = k * math.pi / 3 + u * 0.8
        rr = r + 40 + 10 * math.sin(u * 4 + k)
        cv2.circle(fr, (int(hx + rr * math.cos(a)), int(hy + rr * math.sin(a))), 4, int(200 * sramp(u, 0.3 + k * 0.1, 0.6 + k * 0.1)), -1, cv2.LINE_AA)
    label(fr, "YOUR BRAIN", hx, hy - r - 60, op=sramp(u, 0.3, 0.7))

def sC_search(fr, t, u):
    add_cone(fr, 540, 640, F, 0.3, spread=420, top=60)
    dashed_h(fr, F, 0, W, 55)
    xs = [190, 365, 540, 715, 890]
    found_t = S[6][0] - SC[2]
    for k, x in enumerate(xs):
        o = sramp(u, 0.1 + k * 0.12, 0.35 + k * 0.12)
        bubble(fr, x, 980, 140, 90, 190, o, 3, tail=-1 if k % 2 == 0 else 1)
        # after scan: small check under each card
        if u > found_t:
            c = sramp(u, found_t + k * 0.12, found_t + 0.2 + k * 0.12)
            pts = np.array([(x - 14, 1085), (x - 3, 1097), (x + 16, 1072)], np.int32)
            cv2.polylines(fr, [pts], False, int(220 * c), 4, cv2.LINE_AA)
    # magnifying glass sweeps across
    sw = clamp((u - 0.4) / max(0.5, found_t - 0.4))
    gx = lerp(150, 930, smooth(sw)) + 20 * math.sin(u * 5)
    gy = 960 + 14 * math.sin(u * 7)
    cv2.circle(fr, (int(gx), int(gy)), 74, 0, 10)
    cv2.circle(fr, (int(gx), int(gy)), 70, 235, 5, cv2.LINE_AA)
    cv2.line(fr, (int(gx + 50), int(gy + 50)), (int(gx + 110), int(gy + 110)), 235, 14, cv2.LINE_AA)
    person(fr, 540, F, 0.75, b=0.8, look=0.0)
    label(fr, "MEMORIES", 540, 1095 - 150 if False else F + 36)

def sD_wheel(fr, t, u):
    add_cone(fr, 540, 560, F, 0.35, spread=330, top=40)
    dashed_h(fr, F, 0, W, 55)
    cx, cy, R = 540, 1000, 280
    speed = 1.2 + u * 0.9
    ang = u * speed
    cv2.circle(fr, (cx, cy), R, 215, 4, cv2.LINE_AA)
    cv2.circle(fr, (cx, cy), R - 22, 110, 2, cv2.LINE_AA)
    for k in range(12):
        a = ang + k * math.pi / 6
        cv2.line(fr, (int(cx + 24 * math.cos(a)), int(cy + 24 * math.sin(a))), (int(cx + (R - 22) * math.cos(a)), int(cy + (R - 22) * math.sin(a))), 90, 2, cv2.LINE_AA)
    cv2.circle(fr, (cx, cy), 22, 200, -1, cv2.LINE_AA)
    # stand
    cv2.line(fr, (cx, cy), (cx - 140, F), 160, 4, cv2.LINE_AA)
    cv2.line(fr, (cx, cy), (cx + 140, F), 160, 4, cv2.LINE_AA)
    # runner inside at the bottom, bobbing
    bob = abs(math.sin(u * speed * 5)) * 14
    person(fr, cx, cy + R - 24 - bob, 0.9, b=0.95, look=0.8)
    # motion dashes
    for k in range(3):
        y = cy + R - 90 + k * 26
        cv2.line(fr, (cx - 90 - k * 10, int(y)), (cx - 60 - k * 10, int(y)), int(150 * sramp(u, 0.3, 0.8)), 3, cv2.LINE_AA)

def sE_copies(fr, t, u):
    add_cone(fr, 540, 640, F, 0.25, spread=300, top=30)
    dashed_h(fr, F, 0, W, 55)
    person(fr, 540, F, 1.0, b=lerp(0.95, 0.65, sramp(u, 1.0, 3.0)), bow=sramp(u, 1.0, 2.0))
    label(fr, "YOU", 540)
    # one bubble, then identical copies stacking up
    spots = [(540, 960), (330, 870), (750, 870), (440, 760), (640, 760), (230, 760), (850, 760), (540, 660), (330, 650), (750, 650)]
    n = 1 + int(clamp((u - 0.4) / 0.32, 0, len(spots) - 1)) if u > 0.4 else 1
    for k in range(min(n, len(spots))):
        st = 0.0 if k == 0 else 0.4 + k * 0.32
        o = sramp(u, st, st + 0.2) * (1.0 if k == 0 else 0.85)
        bubble(fr, spots[k][0], spots[k][1], 150, 76, 200 if k == 0 else 150, o, 3, tail=-1 if spots[k][0] >= 540 else 1)

def sF_shadow(fr, t, u):
    split = S[14][0] - SC[5]
    g = sramp(u, split - 0.1, split + 0.8)
    # light low on the right
    q = np.zeros((H // 4, W // 4), np.float32)
    yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32) * 4
    q = np.exp(-(((xx - 900) / 380) ** 2 + ((yy - 1180) / 300) ** 2)) * 60
    fr[:] = cv2.add(fr, cv2.resize(q.astype(np.uint8), (W, H)))
    dashed_h(fr, F, 0, W, 55)
    # back wall line
    cv2.line(fr, (0, 1250), (W, 1250), 40, 2, cv2.LINE_AA)
    # shadow on the wall: an enlarged figure silhouette that grows and gets eyes
    sc = lerp(2.0, 3.6, g)
    sx = lerp(360, 330, g)
    layer = np.zeros_like(fr)
    person(layer, sx, 1250, sc, b=0.16)
    fr[:] = np.maximum(fr, layer)
    if g > 0.3:
        hy = 1250 - 150 * sc - 38 * sc
        for dx in (-11, 11):
            cv2.ellipse(fr, (int(sx + dx * sc), int(hy)), (int(4 * sc), int(2.2 * sc)), 0, 0, 360, int(230 * sramp(g, 0.3, 0.7)), -1, cv2.LINE_AA)
    # the real person: small, holding a steering wheel (control)
    hx, hy = person(fr, 640, F, 1.05, b=1.0, look=-0.5)
    cv2.circle(fr, (556, 1170), 30, int(220 * (1 - g * 0.7)), 4, cv2.LINE_AA)
    cv2.line(fr, (526, 1170), (586, 1170), int(220 * (1 - g * 0.7)), 3, cv2.LINE_AA)
    label(fr, "YOU", 640)
    label(fr, "YOUR SHADOW", sx, 1250 - 150 * sc - 110 * sc / 2.0 - 20, op=1 - g)

def sG_fork(fr, t, u):
    add_cone(fr, 540, 600, F, 0.45, spread=300); dust(fr, t, 540, 600, F, 0.4, spread=300)
    lamp(fr, 540, 600, 0.45)
    dashed_h(fr, F, 0, W, 55)
    # question card
    co = sramp(u, 0.1, 0.5)
    cw, ch = 220, 260
    cy = 860
    layer = np.zeros_like(fr)
    rounded_rect(layer, 540 - cw / 2, cy - ch / 2, 540 + cw / 2, cy + ch / 2, 26, 255)
    m = layer.astype(np.float32) / 255 * co * 0.12
    fr[:] = (fr.astype(np.float32) * (1 - m) + 255 * m).astype(np.uint8)
    rounded_rect(fr, 540 - cw / 2, cy - ch / 2, 540 + cw / 2, cy + ch / 2, 26, int(230 * co), 3)
    pulse = 1 + 0.04 * math.sin(u * 4)
    text_c(fr, "?", FONT_NUM, int(190 * pulse), 540, cy + 70, 240, co)
    # fork appears with the question
    fk = sramp(u, S[18][0] - SC[6], S[18][0] - SC[6] + 0.8)
    if fk > 0.01:
        base = (540, F - 4)
        for side, word in ((-1, "NO"), (1, "YES")):
            end = (540 + side * 330 * fk, F - 4 - 190 * fk)
            cv2.line(fr, base, (int(end[0]), int(end[1])), int(200 * fk), 4, cv2.LINE_AA)
            text_c(fr, word, FONT_PILL, 30, end[0] + side * 10, end[1] - 22, int(230 * fk), 1.0, spacing=4)
    person(fr, 540, F, 0.9, b=1.0, look=0.0)
    label(fr, "YOU", 540)

def sH_split(fr, t, u):
    dashed_h(fr, F, 0, W, 55)
    cv2.line(fr, (540, 560), (540, F + 60), 70, 2, cv2.LINE_AA)
    no_t = S[21][0] - SC[7]
    a_y = sramp(u, 0.0, 0.4)
    a_n = sramp(u, no_t - 0.3, no_t + 0.2)
    text_c(fr, "YES", FONT_PILL, 34, 270, 660, int(220 * a_y), 1.0, spacing=6)
    text_c(fr, "NO", FONT_PILL, 34, 810, 660, int(220 * max(a_n, 0.25)), 1.0, spacing=6)
    # YES side: walk to the task, check it
    add_cone(fr, 270, 700, F, 0.45 * a_y, spread=200)
    wk = sramp(u, 0.2, 1.2)
    person(fr, lerp(120, 230, wk), F, 0.85, b=1.0, look=0.7)
    box(fr, 300, F, 90, check=sramp(u, 1.0, 1.4))
    # NO side: notebook writes then closes
    add_cone(fr, 810, 700, F, 0.45 * a_n, spread=200)
    wr = ramp(u, no_t + 0.6, no_t + 2.2)
    cl = ramp(u, no_t + 2.6, no_t + 3.4)
    notebook(fr, 810, F - 40, 300, 200, cl, val=int(lerp(90, 225, a_n)), writing=wr)
    # pen
    if 0 < wr < 1:
        k = min(4, int(wr * 5)); p = wr * 5 - k
        px = 810 - 150 + 20 + 110 * p; py = F - 40 - 200 + 30 + k * 30
        cv2.line(fr, (int(px), int(py)), (int(px + 30), int(py - 50)), 235, 6, cv2.LINE_AA)

def sI_calm(fr, t, u):
    k = lerp(0.5, 1.0, sramp(u, 0, 1.5))
    add_cone(fr, 540, 620, F, k, spread=320); dust(fr, t, 540, 620, F, k, spread=320)
    lamp(fr, 540, 620, k)
    dashed_h(fr, F, 0, W, 55)
    hx, hy = person(fr, 430, F, 1.25, b=lerp(0.85, 1.0, sramp(u, 0.5, 2.0)))
    label(fr, "YOU", 430)
    # small table with a closed notebook
    cv2.line(fr, (600, 1200), (820, 1200), 210, 4, cv2.LINE_AA)
    cv2.line(fr, (620, 1200), (620, F - 2), 140, 2, cv2.LINE_AA)
    cv2.line(fr, (800, 1200), (800, F - 2), 140, 2, cv2.LINE_AA)
    notebook(fr, 710, 1196, 180, 46, 1.0, val=225)
    # thoughts drift from the head into the notebook
    for j in range(6):
        st = 0.3 + j * 0.45
        p = ramp(u, st, st + 1.6)
        if p <= 0 or p >= 1: continue
        x = lerp(hx + 20, 710, smooth(p)); y = lerp(hy - 60, 1170, smooth(p)) - math.sin(p * math.pi) * 120
        s = lerp(0.32, 0.1, p)
        cloud(fr, x, y, s, 1 - p * 0.6)
    # notebook glow when thoughts land
    gl = sum(math.exp(-((u - (0.3 + j * 0.45 + 1.6)) * 6) ** 2) for j in range(6))
    if gl > 0.02:
        cv2.ellipse(fr, (710, 1172), (100, 22), 0, 0, 360, int(120 * min(1, gl)), 2, cv2.LINE_AA)

SCENES = [sA_replay, sB_gears, sC_search, sD_wheel, sE_copies, sF_shadow, sG_fork, sH_split, sI_calm]
CAMS = [
    (1.05, 1.14, (540, 1000), (540, 1010), (540, 1000)),
    (1.0, 1.08, (540, 900), (540, 930), (540, 940)),
    (1.08, 1.08, (480, 1000), (600, 1000), (540, 1000)),
    (1.15, 1.0, (540, 1000), (540, 1000), (540, 1000)),
    (1.0, 1.1, (540, 900), (540, 880), (540, 920)),
    (1.15, 1.0, (560, 980), (520, 920), (540, 980)),
    (1.05, 1.12, (540, 1000), (540, 1020), (540, 1000)),
    (1.08, 1.08, (540, 1020), (540, 1020), (540, 1010)),
    (1.1, 1.22, (560, 1060), (560, 1080), (540, 1030)),
]

def draw_caption(fr, t):
    for (a, b, s, win) in CAPS:
        if not (a <= t < b): continue
        sp = [(sprite(w, FONT_ITA if it else FONT_CAP, 64 if it else 52), it) for w, it in parse_words(s)]
        space = 15
        widths = [x[0][0].shape[1] for x in sp]
        total = sum(widths) + space * (len(sp) - 1)
        lines = [list(range(len(sp)))]
        if total > 940:
            best = None
            for k in range(1, len(sp)):
                l1 = sum(widths[:k]) + space * (k - 1); l2 = sum(widths[k:]) + space * (len(sp) - k - 1)
                if best is None or max(l1, l2) < best[0]: best = (max(l1, l2), k)
            k = best[1]; lines = [list(range(k)), list(range(k, len(sp)))]
        fo = 1 - ramp(t, b - 0.18, b)
        base0 = 1600 if len(lines) == 1 else 1570
        for li, idxs in enumerate(lines):
            lw = sum(widths[i] for i in idxs) + space * (len(idxs) - 1)
            x = 540 - lw / 2; base = base0 + li * 74
            for i in idxs:
                (al, bl), it = sp[i]
                st = a + i * win / len(sp)
                o = sramp(t, st, st + 0.16) * fo
                blit(fr, al, x, base - bl + 10 * (1 - o), 195 if it else 236, o)
                x += al.shape[1] + space

HANDLE = "@inner.psyk"
ACCENT = tuple(int(x) for x in os.environ.get('ACCENT', '255,190,40').split(','))  # BGR
def _lut(c):
    t = np.arange(256) / 255.0; out = np.zeros((256, 3))
    for k in range(3):
        lo = c[k] * np.clip(t / 0.5, 0, 1) ** 1.1
        hi = c[k] + (255 - c[k]) * np.clip((t - 0.5) / 0.5, 0, 1) ** 1.3
        out[:, k] = np.where(t < 0.5, lo, hi)
    return [np.ascontiguousarray(out[:, k].astype(np.uint8)) for k in range(3)]
LUT = _lut(ACCENT)
def colorize(g):
    return cv2.merge([cv2.LUT(g, LUT[0]), cv2.LUT(g, LUT[1]), cv2.LUT(g, LUT[2])])
def frame(t):
    i = max(j for j in range(len(SC) - 1) if SC[j] <= t)
    if i >= len(SCENES):
        fr = np.zeros((H, W), np.uint8)
        o = sramp(t, SC[-2] + 0.15, SC[-2] + 0.7)
        text_c(fr, "PUT IT DOWN.", FONT_NUM, 100, 540, 930, 240, o)
        text_c(fr, HANDLE, FONT_LBL, 46, 540, 1040, 225, sramp(t, SC[-2] + 0.6, SC[-2] + 1.1))
        text_c(fr, "FOLLOW FOR MORE", FONT_LBL, 22, 540, 1100, 120, sramp(t, SC[-2] + 0.9, SC[-2] + 1.4), spacing=7)
        return colorize(glow(fr, 0.6))
    u = t - SC[i]; d = dur(i); p = smooth(u / d)
    fr = np.zeros((H, W), np.uint8)
    SCENES[i](fr, t, u)
    s0, s1, c0, c1, scn = CAMS[i]
    s = lerp(s0, s1, p); cx = lerp(c0[0], c1[0], p); cy = lerp(c0[1], c1[1], p)
    M = np.float32([[s, 0, scn[0] - s * cx], [0, s, scn[1] - s * cy]])
    fr = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR)
    fr[:500] = (fr[:500].astype(np.float32) * np.linspace(0, 1, 500, dtype=np.float32)[:, None] ** 0.8).astype(np.uint8)
    fr = glow(fr)
    draw_counter(fr, t)
    text_c(fr, HANDLE, FONT_LBL, 26, 900, 560, 175, 0.85)
    for (a, b, sx) in PILLS:
        if a <= t < b:
            o = sramp(t, a, a + 0.25) * (1 - ramp(t, b - 0.2, b))
            draw_pill(fr, sx, 540, 1462, o, scale=lerp(0.9, 1.0, o))
    draw_caption(fr, t)
    fin = 0.35 if i == 0 else 0.12
    fade = sramp(u, 0, fin) * (1 - sramp(u, d - 0.1, d))
    if i == len(SCENES) - 1: fade = sramp(u, 0, 0.12) * (1 - sramp(u, d - 0.4, d))
    fr = colorize(fr)
    if fade < 1: fr = cv2.convertScaleAbs(fr, alpha=fade)
    return fr

def render_segment(idx, outdir):
    a, b = SC[idx], SC[idx + 1]
    f0, f1 = int(round(a * FPS)), int(round(b * FPS))
    tmp = os.path.join(outdir, f"seg{idx:02d}.tmp.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS), tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(f0, f1): p.stdin.write(frame(k / FPS).tobytes())
    p.stdin.close()
    if p.wait() == 0: os.replace(tmp, os.path.join(outdir, f"seg{idx:02d}.mp4"))
    else: raise SystemExit(f"segment {idx} failed")

def sfx_events():
    ev = []; prev = None
    for k in range(int(SC[-1] * FPS)):
        t = k / FPS
        v = counter_at(t)[0] if t < SC[-2] else ""
        if prev is not None and v != prev and v: ev.append((t, "tick"))
        prev = v
    for p_ in PILLS: ev.append((p_[0], "pop"))
    for s in SC[1:-1]: ev.append((s - 0.05, "whoosh"))
    ev.append((SC[8] + 0.4, "chime"))
    return ev

if __name__ == "__main__":
    if sys.argv[1] == "stills":
        for ts in sys.argv[3:]: cv2.imwrite(os.path.join(sys.argv[2], f"o_{ts}.png"), frame(float(ts)))
    elif sys.argv[1] == "seg":
        for i in sys.argv[3:]: render_segment(int(i), sys.argv[2])
    elif sys.argv[1] == "info":
        print([round(x, 2) for x in SC])
