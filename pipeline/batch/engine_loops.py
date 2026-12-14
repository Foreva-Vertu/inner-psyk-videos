"""Spec-driven renderer for @inner.psyk videos."""
import sys, os, math, json, re, subprocess, wave
sys.path.insert(0, '/home/claude/psy'); sys.path.insert(0, '/home/claude/ot'); sys.path.insert(0, '/home/claude/batch')
import numpy as np, cv2
from render import (W, H, FPS, FONT_NUM, FONT_LBL, FONT_CAP, FONT_ITA, FONT_PILL, clamp, ramp, smooth, sramp, lerp,
                    ease_out_back, ease_out_bounce, sprite, blit, text_c, dashed_h, rounded_rect, draw_pill, glow, parse_words)
from render2 import person, box, cloud, lamp, add_cone, dust, label, phone_icon, blit_rot, tag_sprite, feed_canvas
from render3 import bubble, gear, rewind_icon, notebook

F = 1300
OFF = 0.3
HANDLE = "@inner.psyk"

# =============== alignment ===============
def parts_of(lines):
    parts = []
    for i, l in enumerate(lines):
        ps = [p.strip() for p in l.split('...') if p.strip()]
        for j, p in enumerate(ps):
            parts.append(dict(line=i, text=p, last=(j == len(ps) - 1), cont=l.strip().endswith('...') or j < len(ps) - 1))
    return parts

def syl(w):
    w = re.sub(r'[^a-z]', '', w.lower())
    return max(1, len(re.findall(r'[aeiouy]+', w)))

def est_dur(text):
    return sum(syl(w) for w in text.replace('*', '').split()) * 0.2 + 0.15

def detect_segments(wav):
    o = subprocess.run(["ffmpeg", "-hide_banner", "-i", wav, "-af", "silencedetect=noise=-40dB:d=0.28", "-f", "null", "-"], capture_output=True, text=True).stderr
    s = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", o)]; e = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", o)]
    d = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", wav]))
    ev = sorted([(t, 's') for t in s] + [(t, 'e') for t in e]); pos = 0.0; segs = []
    for t, k in ev:
        if k == 's': segs.append((pos, t))
        else: pos = t
    if pos < d - 0.1: segs.append((pos, d))
    return [(a, b) for a, b in segs if b - a > 0.12], d

def align(parts, segs):
    """DP: each segment covers 1-3 consecutive parts. returns per-part (start,end)."""
    P, S = len(parts), len(segs)
    est = [est_dur(p['text']) for p in parts]
    INF = 1e18
    dp = [[INF] * (S + 1) for _ in range(P + 1)]; bk = [[None] * (S + 1) for _ in range(P + 1)]
    dp[0][0] = 0
    for i in range(P + 1):
        for j in range(S + 1):
            if dp[i][j] >= INF: continue
            if j < S:
                for k in (1, 2, 3):
                    if i + k > P: break
                    e = sum(est[i:i + k]) + 0.35 * (k - 1)
                    sd = segs[j][1] - segs[j][0]
                    c = dp[i][j] + abs(sd - e) + 0.6 * (k - 1)
                    if c < dp[i + k][j + 1]: dp[i + k][j + 1] = c; bk[i + k][j + 1] = (i, j, k)
    i, j = P, S
    if dp[P][S] >= INF: raise SystemExit(f"alignment failed: {P} parts vs {S} segments")
    out = [None] * P
    while i > 0:
        pi, pj, k = bk[i][j]
        a, b = segs[pj]
        tot = sum(est[pi:pi + k]) or 1
        cur = a
        for q in range(k):
            share = (b - a) * est[pi + q] / tot
            out[pi + q] = (cur, cur + share); cur += share
        i, j = pi, pj
    return out

# =============== video model ===============
class Video:
    def __init__(self, spec, wav=None, timing=None):
        self.spec = spec
        self.parts = parts_of(spec['lines'])
        if timing is not None:
            tj = json.load(open(timing)); segs = [tuple(x) for x in tj['segs']]; self.vdur = tj['dur']
        else:
            segs, self.vdur = detect_segments(wav)
        times = align(self.parts, segs)
        for p, (a, b) in zip(self.parts, times): p['a'] = a + OFF; p['b'] = b + OFF
        # line start/end
        self.ls = {}; self.le = {}
        for p in self.parts:
            self.ls.setdefault(p['line'], p['a']); self.le[p['line']] = p['b']
        sc = spec['scenes']
        self.SC = [0.0] + [self.ls[s['lines'][0]] - 0.2 for s in sc[1:]]
        self.SC.append(self.le[len(spec['lines']) - 1] + 0.7)
        self.SC.append(self.SC[-1] + 2.6)
        # captions per part
        self.caps = []
        for k, p in enumerate(self.parts):
            txt = p['text']
            if not re.search(r'[.?!,]\**$', txt):
                txt = txt + ('...' if not p['last'] else '.')
            nxt = self.parts[k + 1]['a'] - 0.08 if k + 1 < len(self.parts) else self.SC[-2] - 0.05
            sc_end = min(x for x in self.SC if x > p['a'] + 1e-6)
            self.caps.append((p['a'], min(nxt, sc_end - 0.05), txt, (p['b'] - p['a']) * 0.85))
        self.pills = []
        for i, s in enumerate(sc):
            if 'pill' in s:
                txt, off = s['pill']
                li = s['lines'][min(off, len(s['lines']) - 1)]
                self.pills.append((max(self.ls[li], self.SC[i] + 0.15), self.SC[i + 1], txt))
        c = spec['color']
        t = np.arange(256) / 255.0; lut = np.zeros((256, 3))
        for k in range(3):
            lo = c[k] * np.clip(t / 0.5, 0, 1) ** 1.1
            hi = c[k] + (255 - c[k]) * np.clip((t - 0.5) / 0.5, 0, 1) ** 1.3
            lut[:, k] = np.where(t < 0.5, lo, hi)
        self.LUT = [np.ascontiguousarray(lut[:, k].astype(np.uint8)) for k in range(3)]

    def scene_index(self, t):
        return max(j for j in range(len(self.SC) - 1) if self.SC[j] <= t)

    def counter_at(self, t):
        i = self.scene_index(t)
        if i >= len(self.spec['scenes']): return "", "", 0
        s0 = self.SC[i]; u = t - s0
        c = self.spec['scenes'][i].get('counter')
        if not c: return "", "", s0
        if c[0] == 'fixed': return c[1], c[2], s0
        _, vals, lbl, start, step = c
        k = int(clamp((u - start) / step, 0, len(vals) - 1)) if u >= start else 0
        return vals[k], lbl, (s0 if k == 0 else s0 + start + k * step)

# =============== scene library ===============
def lines_rel(V, i, idx):
    """time (scene-local) when the idx-th line of scene i starts"""
    s = V.spec['scenes'][i]
    return V.ls[s['lines'][min(idx, len(s['lines']) - 1)]] - V.SC[i]

def floor(fr): dashed_h(fr, F, 0, W, 55)

def sc_phone(fr, t, u, d, P, V, i):
    pg = sramp(u, 0.1, 0.6)
    px0, py0, px1, py1 = 390, 600, 690, 1150
    add_cone(fr, 540, 1150, F + 60, 0.35 * pg, spread=260, top=150)
    floor(fr)
    cv2.rectangle(fr, (px0, py0), (px1, py1), 0, -1)
    rounded_rect(fr, px0, py0, px1, py1, 36, 225, 4)
    sw, sh = px1 - px0 - 36, py1 - py0 - 70
    if P.get('delete') or P.get('send'):
        c = np.zeros((sh, sw), np.uint8) + 18
        # draft post card
        rounded_rect(c, 14, 30, sw - 14, 330, 12, 60)
        cv2.rectangle(c, (30, 46), (sw - 30, 230), 110, -1)
        for k in range(3): cv2.line(c, (30, 260 + k * 22), (int(sw * (0.8 - k * 0.15)), 260 + k * 22), 150, 4, cv2.LINE_AA)
        bx, by = sw // 2, 400
        lbl = "POST"
        if P.get('delete'):
            dl = sramp(u, d * 0.55, d * 0.75)
            c = cv2.convertScaleAbs(c, alpha=1 - 0.85 * dl)
            lbl = "DELETE" if u > d * 0.45 else "POST"
        if P.get('send'):
            sent = sramp(u, d * 0.5, d * 0.65)
            lbl = "SENT" if sent > 0.5 else "POST"
        rounded_rect(c, bx - 80, by - 26, bx + 80, by + 26, 25, 200)
        a, b = sprite(lbl, FONT_PILL, 24, 3)
        blit(c, a, bx - a.shape[1] / 2, by - a.shape[0] / 2 + 2, 20, 1.0)
        if P.get('send') and u > d * 0.55:
            k = sramp(u, d * 0.55, d * 0.8)
            for j in range(5):
                ang = -math.pi / 2 + (j - 2) * 0.5
                cv2.line(c, (int(bx + 100 * math.cos(ang)), int(by - 20 + 100 * math.sin(ang))), (int(bx + (100 + 40 * k) * math.cos(ang)), int(by - 20 + (100 + 40 * k) * math.sin(ang))), int(220 * k), 3, cv2.LINE_AA)
    else:
        scroll = (u ** 1.8) * 420
        c = feed_canvas(sw, sh, scroll, pg)
    roi = fr[py0 + 35:py0 + 35 + sh, px0 + 18:px0 + 18 + sw]
    fr[py0 + 35:py0 + 35 + sh, px0 + 18:px0 + 18 + sw] = np.maximum(roi, (c * pg).astype(np.uint8))
    cv2.line(fr, (510, py0 + 18), (570, py0 + 18), 150, 4, cv2.LINE_AA)
    s = 0.8
    if P.get('shrink'): s = lerp(0.85, 0.5, sramp(u, 0.6, d))
    person(fr, 220, F, s, b=0.8 + 0.2 * pg, look=0.9)
    label(fr, "YOU", 220)
    notes = P.get('notes', ["+1 LIKE", "NEW VIDEO", "3 MESSAGES", "+12 LIKES"] if not (P.get('delete') or P.get('send')) else [])
    pos = [(790, 690), (290, 760), (810, 900), (270, 940)]
    for k, txt in enumerate(notes):
        nt = 0.6 + k * 0.6
        lt = u - nt
        if lt < 0: continue
        o = 1 - ramp(lt, 1.3, 1.7)
        x, y = pos[k % 4]
        draw_pill(fr, txt, x, y - 30 * ramp(lt, 0, 1.7), min(1, lt * 6) * o, scale=0.75 * max(0.01, ease_out_back(ramp(lt, 0, 0.3))), size=26, spacing=3)

SYMS = ['heart', 'star', 'q', 'heart', 'star', 'q']
def draw_sym(fr, kind, cx, cy, s, val):
    if kind == 'heart':
        cv2.circle(fr, (int(cx - s * 0.25), int(cy - s * 0.1)), int(s * 0.28), val, -1, cv2.LINE_AA)
        cv2.circle(fr, (int(cx + s * 0.25), int(cy - s * 0.1)), int(s * 0.28), val, -1, cv2.LINE_AA)
        cv2.fillPoly(fr, [np.array([(cx - s * 0.52, cy - s * 0.02), (cx + s * 0.52, cy - s * 0.02), (cx, cy + s * 0.55)], np.int32)], val, cv2.LINE_AA)
    elif kind == 'star':
        pts = []
        for k in range(10):
            a = -math.pi / 2 + k * math.pi / 5; r = s * (0.55 if k % 2 == 0 else 0.22)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        cv2.fillPoly(fr, [np.array(pts, np.int32)], val, cv2.LINE_AA)
    else:
        text_c(fr, "?", FONT_NUM, int(s * 1.3), cx, cy + s * 0.45, val, 1.0)

def sc_slot(fr, t, u, d, P, V, i):
    big = P.get('big')
    add_cone(fr, 540, 600, F, 0.4, spread=360, top=40); floor(fr)
    w, h = (560, 330) if big else (460, 280)
    cx, cy = 540, 930
    x0, y0, x1, y1 = cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2
    cv2.rectangle(fr, (x0, y0), (x1, y1), 0, -1)
    rounded_rect(fr, x0, y0, x1, y1, 30, 225, 4)
    # lever
    pull = abs(math.sin(u * 2.2)) if u < d - 0.5 else 0
    lx = x1 + 40
    cv2.line(fr, (x1, cy), (lx, cy), 200, 6, cv2.LINE_AA)
    ly = cy - 140 + pull * 120
    cv2.line(fr, (lx, cy), (lx, int(ly)), 200, 6, cv2.LINE_AA)
    cv2.circle(fr, (lx, int(ly)), 18, 235, -1, cv2.LINE_AA)
    rw = (w - 80) / 3
    for k in range(3):
        rx0 = x0 + 40 + k * rw
        cv2.rectangle(fr, (int(rx0 + 8), y0 + 50), (int(rx0 + rw - 8), y1 - 50), 30, -1)
        cv2.rectangle(fr, (int(rx0 + 8), y0 + 50), (int(rx0 + rw - 8), y1 - 50), 150, 2, cv2.LINE_AA)
        spin = u * (9 - k * 1.5)
        idx = int(spin) % len(SYMS); frac = spin % 1
        ccx = rx0 + rw / 2
        for q, off in ((idx, -frac), ((idx + 1) % len(SYMS), 1 - frac)):
            yy = cy + off * (h - 100)
            if y0 + 70 < yy < y1 - 70:
                draw_sym(fr, SYMS[q], ccx, yy, 52 if not big else 60, 225)
    cv2.line(fr, (x0 + 30, cy), (x1 - 30, cy), 90, 1, cv2.LINE_AA)
    person(fr, 230, F, 0.8, b=0.9, look=0.7)
    label(fr, "YOU", 230)

def sc_drops(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.35, spread=320, top=30); floor(fr)
    hx, hy = person(fr, 420, F, 2.0, b=0.9)
    # reward box (closed) on the right
    open_t = d * 0.75
    box(fr, 720, F, 110)
    label(fr, "REWARD", 775)
    # dopamine drops fall into the head before the box opens
    for k in range(9):
        st = 0.2 + k * 0.28
        p = ramp(u, st, st + 0.6)
        if 0 < p < 1:
            y = lerp(560, hy - 40, p * p); x = hx + (k % 3 - 1) * 26
            cv2.circle(fr, (int(x), int(y)), 9, 230, -1, cv2.LINE_AA)
            cv2.fillPoly(fr, [np.array([(x - 9, y - 2), (x + 9, y - 2), (x, y - 22)], np.int32)], 230, cv2.LINE_AA)
    glowk = sramp(u, 0.6, 2.0) * (1 - 0.6 * sramp(u, open_t, d))
    r = int(30 * 2.0)
    cv2.circle(fr, (hx, hy), r + 10, int(200 * glowk), 3, cv2.LINE_AA)
    label(fr, "YOUR BRAIN", hx, hy - r - 50)

def sc_hook(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 520, F, 0.35, spread=300); floor(fr)
    sway = 14 * math.sin(u * 2)
    hx = 540 + sway
    cv2.line(fr, (540, 480), (int(hx), 740), 170, 3, cv2.LINE_AA)
    # hook shape
    cv2.ellipse(fr, (int(hx) - 30, 800), (34, 40), 0, -20, 200, 225, 7, cv2.LINE_AA)
    cv2.line(fr, (int(hx), 740), (int(hx), 800), 225, 7, cv2.LINE_AA)
    cv2.line(fr, (int(hx) - 64, 800), (int(hx) - 52, 775), 225, 6, cv2.LINE_AA)
    val, m, piv = tag_sprite(P.get('tag', 'MAYBE'))
    blit_rot(fr, val, m, piv, 8 * math.sin(u * 2.5), (hx - 30, 844))
    # figure pulled up toward the hook
    lift = sramp(u, 0.5, d) * 60
    person(fr, 540, F - lift, 1.0, b=0.95, look=0)
    cv2.line(fr, (540, int(F - lift - 210)), (int(hx) - 30, 980), 120, 2, cv2.LINE_AA)
    label(fr, "YOU", 540)

def sc_hurdles(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.35, spread=420, top=60); floor(fr)
    labels = P.get('labels', ["STEP 1", "STEP 2", "STEP 3"])
    phone_icon(fr, 900, F - 110, 960, F, glowv=0.6)
    label(fr, "PHONE", 930)
    xs = [430, 590, 750]
    for k, txt in enumerate(labels):
        a = sramp(u, 0.4 + k * 0.45, 0.8 + k * 0.45)
        if a <= 0.01: continue
        hh = 120 * ease_out_back(a)
        x = xs[k]
        cv2.rectangle(fr, (x - 10, int(F - hh)), (x + 10, F), 0, -1)
        cv2.line(fr, (x - 30, int(F - hh)), (x + 30, int(F - hh)), int(220 * a), 6, cv2.LINE_AA)
        cv2.line(fr, (x - 24, int(F - hh)), (x - 24, F), int(150 * a), 3, cv2.LINE_AA)
        cv2.line(fr, (x + 24, int(F - hh)), (x + 24, F), int(150 * a), 3, cv2.LINE_AA)
        text_c(fr, txt, FONT_LBL, 18, x, int(F - hh - 24), int(200 * a), 1.0, spacing=3)
    # figure walks then stops at first hurdle
    x = lerp(150, 330, sramp(u, 0.2, 1.4))
    person(fr, x, F, 0.85, b=0.95, look=0.6)
    label(fr, "YOU", x)

def sc_appmove(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 1150, F + 60, 0.3, spread=260, top=150); floor(fr)
    px0, py0, px1, py1 = 360, 580, 720, 1240
    cv2.rectangle(fr, (px0, py0), (px1, py1), 0, -1)
    rounded_rect(fr, px0, py0, px1, py1, 40, 225, 4)
    mv = sramp(u, 0.8, 1.8)
    for r in range(4):
        for c in range(3):
            x = px0 + 70 + c * 110; y = py0 + 90 + r * 120
            k = r * 3 + c
            if k == 4:
                x = x + mv * 200
                o = 1 - sramp(mv, 0.4, 0.9)
                if o > 0.02:
                    rounded_rect(fr, x - 36, y - 36, x + 36, y + 36, 16, int(235 * o))
                    cv2.rectangle(fr, (int(x - 14), int(y - 20)), (int(x + 14), int(y + 20)), 30, 3)
            else:
                rounded_rect(fr, x - 36, y - 36, x + 36, y + 36, 16, 90)
    # page dots
    for k in range(2):
        cv2.circle(fr, (530 + k * 26, py1 - 40), 6, 200 if k == 0 else 90, -1, cv2.LINE_AA)
    # the app reappears on page 2, outside the phone
    o2 = sramp(mv, 0.7, 1.0)
    if o2 > 0.02:
        rounded_rect(fr, 820, 900, 900, 980, 16, int(150 * o2))
    text_c(fr, "OUT OF SIGHT", FONT_LBL, 18, 860, 1000, int(180 * mv), 1.0, spacing=3)

def sc_finish(fr, t, u, d, P, V, i):
    k = lerp(0.7, 1.05, sramp(u, 0, 1.2))
    add_cone(fr, 540, 640, F, k, spread=300); dust(fr, t, 540, 640, F, k * 1.3, spread=300)
    floor(fr); lamp(fr, 540, 640, k)
    person(fr, 470, F, 1.35, b=1.0, look=0.5)
    label(fr, "YOU", 470)
    item = P.get('item', 'box')
    if item == 'phone_off':
        dim = sramp(u, 0.3, 1.2)
        phone_icon(fr, 640, F - 100, 700, F, glowv=1 - dim)
        label(fr, "PHONE", 670, op=1 - dim * 0.5)
    elif item == 'gift':
        box(fr, 600, F, 110, tape=False)
        cv2.line(fr, (655, F - 110), (655, F), 220, 4, cv2.LINE_AA)
        cv2.line(fr, (600, F - 55), (710, F - 55), 220, 4, cv2.LINE_AA)
        bo = sramp(u, 0.4, 0.9)
        cv2.ellipse(fr, (640, F - 125), (18, 12), 20, 0, 360, int(230 * bo), 3, cv2.LINE_AA)
        cv2.ellipse(fr, (670, F - 125), (18, 12), -20, 0, 360, int(230 * bo), 3, cv2.LINE_AA)
        label(fr, "YOURS", 655)
    else:
        box(fr, 600, F, 110, check=sramp(u, 0.5, 0.9))
        label(fr, "THE TASK", 655)
    for j in range(14):
        ph = (u * 0.35 + j / 14) % 1
        x = 470 + 160 * math.sin(j * 2.3) + 10 * math.sin(u * 2 + j)
        y = F - 40 - ph * 520
        cv2.circle(fr, (int(x), int(y)), 3, int(220 * math.sin(ph * math.pi) * sramp(u, 0.5, 1.2)), -1, cv2.LINE_AA)

def sc_bed(fr, t, u, d, P, V, i):
    # window with moon
    wx0, wy0, wx1, wy1 = 150, 640, 330, 820
    cv2.rectangle(fr, (wx0, wy0), (wx1, wy1), 10, -1)
    cv2.circle(fr, (285, 685), 18, 200, -1, cv2.LINE_AA); cv2.circle(fr, (294, 678), 16, 10, -1, cv2.LINE_AA)
    cv2.rectangle(fr, (wx0, wy0), (wx1, wy1), 190, 3, cv2.LINE_AA)
    cv2.line(fr, ((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1), 190, 2, cv2.LINE_AA)
    cv2.line(fr, (wx0, (wy0 + wy1) // 2), (wx1, (wy0 + wy1) // 2), 190, 2, cv2.LINE_AA)
    floor(fr)
    # bed
    bx0, bx1, by = 300, 860, 1180
    cv2.rectangle(fr, (bx0, by), (bx1, by + 40), 40, -1)
    cv2.rectangle(fr, (bx0, by), (bx1, by + 40), 200, 3, cv2.LINE_AA)
    cv2.line(fr, (bx0, by - 90), (bx0, F), 200, 4, cv2.LINE_AA)
    cv2.line(fr, (bx1, by - 30), (bx1, F), 200, 4, cv2.LINE_AA)
    # lying figure: head on pillow + body under blanket
    rounded_rect(fr, bx0 + 20, by - 40, bx0 + 140, by, 18, 120)
    eyes_open = 1
    cv2.circle(fr, (bx0 + 90, by - 60), 34, 235, -1, cv2.LINE_AA)
    rounded_rect(fr, bx0 + 140, by - 70, bx1 - 30, by, 30, 90)
    rounded_rect(fr, bx0 + 140, by - 70, bx1 - 30, by, 30, 170, 3)
    # thought bubble replay: figure tripping
    o = sramp(u, 0.4, 0.9)
    cx, cy = 600, 860
    cv2.circle(fr, (bx0 + 130, by - 120), int(8 * o), int(200 * o), -1, cv2.LINE_AA)
    cv2.circle(fr, (bx0 + 165, by - 160), int(12 * o), int(200 * o), -1, cv2.LINE_AA)
    if o > 0.02:
        cv2.ellipse(fr, (cx, cy), (int(210 * o), int(130 * o)), 0, 0, 360, int(30 * o), -1, cv2.LINE_AA)
        cv2.ellipse(fr, (cx, cy), (int(210 * o), int(130 * o)), 0, 0, 360, int(210 * o), 3, cv2.LINE_AA)
        if P.get('file'):
            # a folder being pulled out
            fp = sramp(u, 0.6, 1.6)
            fx, fy = cx, cy + 40 - 50 * fp
            cv2.rectangle(fr, (int(fx - 70), int(fy - 50)), (int(fx + 70), int(fy + 50)), int(220 * o), 3, cv2.LINE_AA)
            cv2.line(fr, (int(fx - 70), int(fy - 50)), (int(fx - 20), int(fy - 50)), int(220 * o), 8, cv2.LINE_AA)
            text_c(fr, "IMPORTANT", FONT_LBL, 16, fx, fy + 8, int(220 * o), 1.0, spacing=2)
        else:
            # tiny figure tripping, replayed
            ph = (u * 0.9) % 1
            tilt = sramp(ph, 0.4, 0.7)
            px = cx - 80 + ph * 160
            person(fr, px, cy + 70 - tilt * 10, 0.42, b=o, look=0.6, bow=tilt)
            cv2.line(fr, (int(cx - 150), int(cy + 72)), (int(cx + 150), int(cy + 72)), int(120 * o), 2, cv2.LINE_AA)
            rewind_icon(fr, cx + 150, cy - 70, 20, int(200 * o))

def crowd_positions(n_rows=3, per=7):
    pos = []
    for r in range(n_rows):
        for c in range(per):
            x = 120 + c * (840 / (per - 1)) + (r % 2) * 40
            pos.append((x, F - r * 70, 0.62 - r * 0.08))
    return pos

def sc_crowd(fr, t, u, d, P, V, i):
    mode = P.get('mode', 'lonely')
    add_cone(fr, 540, 560, F, 0.25, spread=480, top=60); floor(fr)
    if mode == 'millions':
        n = int(lerp(5, 400, sramp(u, 0.1, d - 0.3)))
        rng = np.random.default_rng(3)
        pts = rng.uniform([60, 720], [1020, 1290], size=(400, 2))
        order = np.argsort(pts[:, 1])
        for k in order[:n]:
            x, y = pts[k]; s = lerp(0.12, 0.3, (y - 720) / 570)
            person(fr, x, y, s, b=0.45)
        person(fr, 540, F, 0.7, b=1.0); label(fr, "YOU", 540)
        return
    pos = crowd_positions()
    you = 10
    for k, (x, y, s) in reversed(list(enumerate(pos))):
        if k == you: continue
        b = 0.55
        look = 0
        if mode == 'away': look = -1 if x < 540 else 1
        person(fr, x, y, s, b=b, look=look)
        if mode == 'own' and k % 2 == 0:
            o = sramp(u, 0.3 + (k % 7) * 0.1, 0.6 + (k % 7) * 0.1)
            bubble(fr, x, y - 190 * s - 70, 70, 40, 170, o * 0.9, 2, tail=-1)
        if mode == 'hand' and k in (3, 12, 17):
            pass
    yx, yy, ys = pos[you]
    yb = 1.0
    if mode in ('lonely', 'seen'): yb = 0.95
    hx, hy = person(fr, yx, yy, ys * 1.15, b=yb, look=0)
    if mode == 'hand':
        up = sramp(u, 0.3, 0.8) * (1 - sramp(u, d * 0.55, d * 0.75))
        cv2.line(fr, (int(yx + 22), int(yy - 140 * ys)), (int(yx + 30), int(yy - 140 * ys - 110 * up * ys * 1.6)), int(235), 8, cv2.LINE_AA)
        text_c(fr, "?", FONT_NUM, 70, yx + 60, hy - 30, int(220 * sramp(u, d * 0.5, d * 0.7)), 1.0)
    if mode == 'lonely':
        # soft ring of distance around you
        r = int(110 + 10 * math.sin(u * 2))
        cv2.ellipse(fr, (int(yx), int(yy - 4)), (r, 22), 0, 0, 360, int(150 * sramp(u, 0.4, 1.0)), 2, cv2.LINE_AA)
    if mode == 'seen':
        # gaze lines from others pass over you
        for k in (2, 5, 15, 18):
            x, y, s = pos[k]
            o = sramp(u, 0.3, 0.8)
            ex, ey = x, y - 170 * s
            cv2.line(fr, (int(ex), int(ey)), (int(lerp(ex, hx, 0.85) + 60), int(lerp(ey, hy, 0.85) - 80)), int(90 * o), 2, cv2.LINE_AA)
    label(fr, "YOU", yx, yy + 36)

def sc_alarm(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.35, spread=320, top=30); floor(fr)
    hx, hy = person(fr, 540, F, 2.2, b=0.9)
    for k in range(4):
        ph = (u * 0.9 + k * 0.25) % 1.0
        if u < 0.3 + k * 0.15: continue
        r = int(80 + ph * 330)
        cv2.circle(fr, (hx, hy), r, int(200 * (1 - ph) ** 1.5), 3, cv2.LINE_AA)
    tri = np.array([[hx, hy - 36], [hx + 38, hy + 28], [hx - 38, hy + 28]], np.int32)
    cv2.polylines(fr, [tri], True, 25, 5, cv2.LINE_AA)
    cv2.line(fr, (hx, hy - 12), (hx, hy + 8), 25, 6, cv2.LINE_AA)
    cv2.circle(fr, (hx, hy + 18), 4, 25, -1, cv2.LINE_AA)
    label(fr, P.get('lbl', 'YOUR BRAIN'), hx, hy - 105, op=sramp(u, 0.4, 0.8))

def sc_tribe(fr, t, u, d, P, V, i):
    add_cone(fr, 470, 600, F, 0.4, spread=320); floor(fr)
    # group huddled together under light, one figure pushed out into the dark
    for k, x in enumerate([330, 410, 490, 570]):
        person(fr, x, F, 0.8, b=0.85, look=0)
    out = sramp(u, 0.3, 1.4)
    x = lerp(650, 900, out)
    person(fr, x, F, 0.8, b=lerp(0.85, 0.45, out), look=-1)
    label(fr, "THE GROUP", 450)
    label(fr, "OUTSIDE", x, op=out)
    # campfire glow
    cv2.circle(fr, (450, F - 20), int(16 + 4 * math.sin(u * 9)), 230, -1, cv2.LINE_AA)

def sc_files(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.35, spread=320); floor(fr)
    # cabinet
    x0, x1 = 420, 660
    for k in range(3):
        y0 = 920 + k * 120
        cv2.rectangle(fr, (x0, y0), (x1, y0 + 110), 0, -1)
        cv2.rectangle(fr, (x0, y0), (x1, y0 + 110), 210, 3, cv2.LINE_AA)
        cv2.line(fr, (510, y0 + 55), (570, y0 + 55), 180, 5, cv2.LINE_AA)
    # top drawer opens, folder goes in
    op = sramp(u, 0.2, 0.7) * (1 - sramp(u, 1.8, 2.3))
    dy0 = 920
    cv2.rectangle(fr, (x0 + 10, dy0 - int(60 * op)), (x1 - 10, dy0 + 10), 30, -1)
    fp = sramp(u, 0.6, 1.6)
    fx, fy = lerp(860, 540, fp), lerp(760, 900, fp)
    o = 1 - sramp(u, 1.7, 2.0)
    if o > 0.01:
        cv2.rectangle(fr, (int(fx - 70), int(fy - 50)), (int(fx + 70), int(fy + 50)), 0, -1)
        cv2.rectangle(fr, (int(fx - 70), int(fy - 50)), (int(fx + 70), int(fy + 50)), int(225 * o), 3, cv2.LINE_AA)
        cv2.line(fr, (int(fx - 70), int(fy - 50)), (int(fx - 20), int(fy - 50)), int(225 * o), 8, cv2.LINE_AA)
        text_c(fr, "IMPORTANT", FONT_LBL, 16, fx, fy + 8, int(225 * o), 1.0, spacing=2)
    person(fr, 260, F, 0.85, b=0.9, look=0.8); label(fr, "YOU", 260)

def sc_stacking(fr, t, u, d, P, V, i):
    add_cone(fr, 420, 600, F, 0.4, spread=280); floor(fr)
    n = int(clamp((u - 0.4) / 0.55, 0, 6)) if u > 0.4 else 0
    sag = n * 4
    hx, hy = person(fr, 420, F, 1.0 + 0, b=1.0 - 0.05 * n, bow=min(1, n / 5))
    for k in range(n + 1):
        st = 0.4 + k * 0.55
        p = sramp(u, st, st + 0.35)
        if p <= 0: continue
        bw = 90 - k * 4
        y = lerp(700, hy - 50 - k * 52, ease_out_bounce(p))
        x = lerp(760, 420 + (k % 2) * 8 - 4, p)
        cv2.rectangle(fr, (int(x - bw / 2), int(y - 46)), (int(x + bw / 2), int(y)), 0, -1)
        cv2.rectangle(fr, (int(x - bw / 2), int(y - 46)), (int(x + bw / 2), int(y)), 215, 3, cv2.LINE_AA)
    person(fr, 780, F, 1.0, b=0.6, look=-0.8)
    label(fr, "YOU", 420); label(fr, "THEM", 780)
    bubble(fr, 760, 980, 150, 70, 200, sramp(u, 0.1, 0.4) * (1 - sramp(u, d - 0.6, d)), 2, tail=1)

def sc_shield(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.4, spread=300); floor(fr)
    person(fr, 540, F, 1.2, b=0.95)
    label(fr, "YOU", 540)
    o = sramp(u, 0.3, 0.9)
    # dome of approval around the figure
    cv2.ellipse(fr, (540, F), (int(230 * o + 1), int(300 * o + 1)), 0, 180, 360, int(220 * o), 3, cv2.LINE_AA)
    cv2.ellipse(fr, (540, F), (int(210 * o + 1), int(280 * o + 1)), 0, 180, 360, int(80 * o), 2, cv2.LINE_AA)
    # 'yes' pills orbiting
    for k in range(4):
        a = u * 0.9 + k * math.pi / 2
        x = 540 + 320 * math.cos(a); y = 1080 + 120 * math.sin(a)
        draw_pill(fr, "YES", x, y, o * (0.6 + 0.4 * (math.sin(a) + 1) / 2), scale=0.7, size=24, spacing=3)

def sc_scale(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.35, spread=360, top=40); floor(fr)
    tilt = sramp(u, 0.4, 1.5) * 0.28
    cx, cy = 540, 880
    cv2.line(fr, (cx, cy), (cx, F), 200, 5, cv2.LINE_AA)
    cv2.fillPoly(fr, [np.array([(cx - 60, F), (cx + 60, F), (cx, F - 40)], np.int32)], 200, cv2.LINE_AA)
    L = 300
    lx, ly = cx - L * math.cos(tilt), cy + L * math.sin(tilt)
    rx, ry = cx + L * math.cos(tilt), cy - L * math.sin(tilt)
    cv2.line(fr, (int(lx), int(ly)), (int(rx), int(ry)), 225, 6, cv2.LINE_AA)
    cv2.circle(fr, (cx, cy), 12, 235, -1, cv2.LINE_AA)
    for (px, py, name, heavy) in ((lx, ly, P.get('left', 'THEM'), True), (rx, ry, P.get('right', 'YOU'), False)):
        cv2.line(fr, (int(px), int(py)), (int(px - 70), int(py + 120)), 150, 2, cv2.LINE_AA)
        cv2.line(fr, (int(px), int(py)), (int(px + 70), int(py + 120)), 150, 2, cv2.LINE_AA)
        cv2.ellipse(fr, (int(px), int(py + 120)), (90, 18), 0, 0, 180, 220, 4, cv2.LINE_AA)
        if heavy:
            for k in range(3):
                bw = 70 - k * 12
                cv2.rectangle(fr, (int(px - bw / 2), int(py + 115 - (k + 1) * 40)), (int(px + bw / 2), int(py + 115 - k * 40)), 210, 3, cv2.LINE_AA)
        else:
            person(fr, px, py + 118, 0.35, b=0.85)
        text_c(fr, name, FONT_LBL, 18, px, py + 175, 170, 1.0, spacing=4)

def sc_battery(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.3, spread=320); floor(fr)
    x0, y0, x1, y1 = 420, 760, 660, 1180
    cv2.rectangle(fr, (x0, y0), (x1, y1), 0, -1)
    rounded_rect(fr, x0, y0, x1, y1, 26, 225, 5)
    rounded_rect(fr, 500, y0 - 30, 580, y0, 8, 225)
    lvl = lerp(0.95, 0.06, sramp(u, 0.3, d - 0.3)) if P.get('mode', 'drain') == 'drain' else lerp(0.1, 0.95, sramp(u, 0.3, d - 0.3))
    top = y1 - 16 - (y1 - y0 - 32) * lvl
    cv2.rectangle(fr, (x0 + 18, int(top)), (x1 - 18, y1 - 18), int(lerp(90, 225, lvl)), -1)
    person(fr, 250, F, 0.85, b=lerp(0.5, 1.0, lvl), bow=1 - lvl)
    label(fr, "YOU", 250)

def sc_fork(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.45, spread=300); dust(fr, t, 540, 600, F, 0.4, spread=300)
    lamp(fr, 540, 600, 0.45); floor(fr)
    fk = sramp(u, 0.3, 1.1)
    base = (540, F - 4)
    for side, word in ((-1, P.get('left', 'NO')), (1, P.get('right', 'YES'))):
        end = (540 + side * 330 * fk, F - 4 - 260 * fk)
        cv2.line(fr, base, (int(end[0]), int(end[1])), int(210 * fk), 4, cv2.LINE_AA)
        text_c(fr, word, FONT_PILL, 32, end[0] + side * 10, end[1] - 24, int(235 * fk), 1.0, spacing=4)
    person(fr, 540, F, 0.95, b=1.0); label(fr, "YOU", 540)

def sc_hourglass(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.35, spread=320); floor(fr)
    cx, top, bot, w = 540, 780, 1180, 150
    mid = (top + bot) / 2
    pts = np.array([(cx - w, top), (cx + w, top), (cx + 12, mid), (cx + w, bot), (cx - w, bot), (cx - 12, mid)], np.int32)
    cv2.polylines(fr, [pts], True, 220, 4, cv2.LINE_AA)
    cv2.line(fr, (cx - w - 20, top), (cx + w + 20, top), 230, 8, cv2.LINE_AA)
    cv2.line(fr, (cx - w - 20, bot), (cx + w + 20, bot), 230, 8, cv2.LINE_AA)
    p = sramp(u, 0.2, d)
    # top sand
    ht = (mid - top - 20) * (1 - p)
    if ht > 2:
        yy = mid - 20 - ht
        hw = (mid - yy) / (mid - top) * w * 0.9
        cv2.fillPoly(fr, [np.array([(cx - hw, yy), (cx + hw, yy), (cx + 8, mid - 6), (cx - 8, mid - 6)], np.int32)], 170, cv2.LINE_AA)
    hb = (bot - mid - 20) * p
    if hb > 2:
        cv2.fillPoly(fr, [np.array([(cx - w * 0.85, bot - 4), (cx + w * 0.85, bot - 4), (cx, bot - 4 - hb)], np.int32)], 170, cv2.LINE_AA)
    cv2.line(fr, (cx, int(mid)), (cx, int(bot - 4 - hb)), 170, 3, cv2.LINE_AA)
    person(fr, 830, F, 0.85, b=0.95, look=-0.8); label(fr, "YOU", 830)
    bubble(fr, 840, 980, 200, 70, 200, sramp(u, 0.3, 0.7), 2, tail=1)

def sc_boundary(fr, t, u, d, P, V, i):
    k = lerp(0.6, 1.0, sramp(u, 0, 1.0))
    add_cone(fr, 540, 620, F, k, spread=300); dust(fr, t, 540, 620, F, k, spread=300)
    lamp(fr, 540, 620, k); floor(fr)
    person(fr, 540, F, 1.3, b=1.0); label(fr, "YOU", 540)
    o = sramp(u, 0.3, 1.0)
    cv2.ellipse(fr, (540, F), (int(260 * o) + 1, 40), 0, 0, 360, int(225 * o), 3, cv2.LINE_AA)
    for sx in (-1, 1):
        x = 540 + sx * lerp(500, 320, sramp(u, 0.3, 1.2))
        person(fr, x, F, 0.9, b=0.6, look=-sx)
        label(fr, "OTHERS", x)

def sc_chain(fr, t, u, d, P, V, i):
    add_cone(fr, 400, 600, F, 0.4, spread=280); floor(fr)
    tug = abs(math.sin(u * 1.8)) * sramp(u, 0.3, 0.8)
    x = 400 - 30 * tug
    person(fr, x, F, 1.0, b=0.95, look=-0.8)
    label(fr, "YOU", x)
    bx, by = 800, F - 60
    cv2.circle(fr, (bx, by), 60, 0, -1); cv2.circle(fr, (bx, by), 60, 220, 4, cv2.LINE_AA)
    text_c(fr, P.get('ball', 'HABIT'), FONT_LBL, 18, bx, by + 6, 200, 1.0, spacing=3)
    ax, ay = x + 20, F - 20
    n = 9
    for k in range(n):
        p0 = k / n
        cx = lerp(ax, bx - 60, p0); cy = lerp(ay, by + 20, p0) + 18 * math.sin(p0 * math.pi) * (1 - tug)
        cv2.ellipse(fr, (int(cx), int(cy)), (18, 10), 0 if k % 2 == 0 else 90, 0, 360, 200, 3, cv2.LINE_AA)

def sc_groove(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.35, spread=420, top=60); floor(fr)
    depth = sramp(u, 0.3, d * 0.8)
    # path drawn as a trench getting darker and deeper
    for k in range(5):
        off = k * 6 * depth
        cv2.line(fr, (120, int(F - 4 + off)), (960, int(F - 4 + off)), int(lerp(60, 200, depth) * (1 - k * 0.15)), 3, cv2.LINE_AA)
    # footprints
    nfp = int(lerp(3, 40, depth))
    for k in range(nfp):
        x = 140 + (k * 97) % 800; y = F + 14 + (k % 2) * 10
        cv2.ellipse(fr, (int(x), int(y)), (9, 5), 0, 0, 360, int(120 + 80 * depth), -1, cv2.LINE_AA)
    # figure walking the path, faster over time (autopilot)
    sp = lerp(0.2, 0.7, depth)
    x = 140 + ((u * sp) % 1.0) * 800
    person(fr, x, F, 0.85, b=0.95, look=0.6)
    if depth > 0.6:
        text_c(fr, "AUTOPILOT", FONT_LBL, 18, x, F - 230, int(220 * sramp(depth, 0.6, 0.9)), 1.0, spacing=3)

def sc_loop(fr, t, u, d, P, V, i):
    names = P.get('nodes', ["CUE", "ROUTINE", "REWARD"])
    n = len(names)
    cx, cy, R = 540, 960, 260
    a_in = sramp(u, 0, 0.4)
    cv2.circle(fr, (cx, cy), R, int(80 * a_in), 2, cv2.LINE_AA)
    laps = 1.2 * u / max(1.0, d) + 0.05 * u
    ang = -math.pi / 2 + laps * 2 * math.pi
    for j in range(30):
        a0 = ang - j * 0.05; a1 = a0 - 0.05
        cv2.line(fr, (int(cx + R * math.cos(a0)), int(cy + R * math.sin(a0))), (int(cx + R * math.cos(a1)), int(cy + R * math.sin(a1))), int(240 * (1 - j / 30) ** 2 * a_in), 5, cv2.LINE_AA)
    hot = P.get('hot', -1)
    for k, name in enumerate(names):
        a = -math.pi / 2 + k * 2 * math.pi / n
        nx, ny = int(cx + R * math.cos(a)), int(cy + R * math.sin(a))
        ap = sramp(u, 0.1 + k * 0.2, 0.4 + k * 0.2)
        if ap < 0.01: continue
        r = int(66 * lerp(0.6, 1, ease_out_back(ap)))
        hv = 1.0 if k == hot else 0.0
        cv2.circle(fr, (nx, ny), r, int(30 + 200 * hv * sramp(u, 0.6, 1.2)), -1, cv2.LINE_AA)
        cv2.circle(fr, (nx, ny), r, int(200 * ap), 3, cv2.LINE_AA)
        text_c(fr, str(k + 1), FONT_NUM, 46, nx, ny + 16, int((235 if hv == 0 else 30) * ap), 1.0)
        ly = ny + r + 34 if math.sin(a) > -0.5 else ny - r - 18
        text_c(fr, name, FONT_LBL, 19, nx, ly, int(170 * ap), 1.0, spacing=4)
    dx, dy = int(cx + R * math.cos(ang)), int(cy + R * math.sin(ang))
    cv2.circle(fr, (dx, dy), 13, int(250 * a_in), -1, cv2.LINE_AA)
    person(fr, cx, cy + 70, 0.75, b=0.8)

def sc_paths(fr, t, u, d, P, V, i):
    add_cone(fr, 300, 600, F, 0.35, spread=260); floor(fr)
    newp = P.get('newp', 0.2)
    grow = sramp(u, 0.3, d * 0.9)
    strength = newp if newp < 0.5 else lerp(0.25, 1.0, grow)
    old = 1.0 if newp < 0.5 else lerp(1.0, 0.25, grow)
    base = (300, F - 6)
    # old path: straight right, deep; new path: up-right
    for k in range(4):
        cv2.line(fr, (base[0], base[1] + k * 4), (980, base[1] + k * 4), int(200 * old * (1 - k * 0.2)), 3, cv2.LINE_AA)
    text_c(fr, "OLD PATH", FONT_LBL, 18, 860, F + 40, int(180 * old), 1.0, spacing=3)
    end = (860, 900)
    seglen = clamp(strength if newp >= 0.5 else lerp(0.0, newp + 0.6, sramp(u, lines_rel(V, i, 1), d)))
    n = 14
    for k in range(int(n * seglen)):
        p0 = k / n; p1 = (k + 0.6) / n
        cv2.line(fr, (int(lerp(base[0], end[0], p0)), int(lerp(base[1], end[1], p0))), (int(lerp(base[0], end[0], p1)), int(lerp(base[1], end[1], p1))), int(lerp(110, 235, strength)), int(lerp(2, 6, strength)), cv2.LINE_AA)
    text_c(fr, "NEW PATH", FONT_LBL, 18, end[0], end[1] - 24, int(200 * seglen), 1.0, spacing=3)
    person(fr, 240, F, 0.85, b=0.95, look=0.6); label(fr, "YOU", 240)

def sc_swap(fr, t, u, d, P, V, i):
    floor(fr)
    cv2.line(fr, (540, 560), (540, F + 60), 70, 2, cv2.LINE_AA)
    t1 = lines_rel(V, i, 1)
    a1 = sramp(u, 0.0, 0.4); a2 = sramp(u, t1 - 0.2, t1 + 0.3)
    text_c(fr, "BEFORE", FONT_PILL, 30, 270, 660, int(220 * a1), 1.0, spacing=6)
    text_c(fr, "AFTER", FONT_PILL, 30, 810, 660, int(220 * max(a2, 0.25)), 1.0, spacing=6)
    add_cone(fr, 270, 700, F, 0.4 * a1, spread=200)
    cloud(fr, 270, 900, 0.5, a1, 0.6, t)
    person(fr, 240, F, 0.85, b=0.85, look=0.7)
    phone_icon(fr, 300, F - 140, 330, F - 90, glowv=0.9 * a1)
    add_cone(fr, 810, 700, F, 0.45 * a2, spread=200)
    wk = sramp(u, t1, d)
    x = lerp(680, 900, wk)
    bob = abs(math.sin(u * 6)) * 8 * (0 < wk < 1)
    person(fr, x, F - bob, 0.85, b=lerp(0.5, 1.0, a2), look=0.8)
    cloud(fr, 810, 900, lerp(0.5, 0.15, wk), a2 * (1 - wk), 0, t)

def sc_ladder(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 560, F, 0.3, spread=420, top=60); floor(fr)
    # stair ranks with figures on each, you on step 4
    steps = 6
    for k in range(steps):
        x0 = 180 + k * 120; y = F - k * 70
        cv2.line(fr, (x0, y), (x0 + 120, y), 190, 3, cv2.LINE_AA)
        cv2.line(fr, (x0 + 120, y), (x0 + 120, y - 70), 190, 3, cv2.LINE_AA)
        you = (k == 2)
        o = sramp(u, 0.1 + k * 0.12, 0.4 + k * 0.12)
        person(fr, x0 + 60, y, 0.55, b=(1.0 if you else 0.5) * o, look=0.8 if you else 0)
        if you: label(fr, "YOU", x0 + 60, y + 36)
    for k in range(steps):
        text_c(fr, f"#{steps - k}", FONT_LBL, 16, 180 + k * 120 + 60, F - k * 70 + 30, int(120 * sramp(u, 0.6, 1.0)), 1.0) if k != 2 else None

def sc_bars(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.3, spread=420, top=60); floor(fr)
    # left: film strip of bright highlights; right: long dim strip of everyday moments
    g = sramp(u, 0.2, 1.0)
    for side, x0, n, bright, name in ((0, 140, 3, True, P.get('left', 'THEIR BEST')), (1, 600, 12, False, P.get('right', 'YOUR EVERYDAY'))):
        w = 340
        cv2.rectangle(fr, (x0, 820), (x0 + w, 1180), 0, -1)
        cv2.rectangle(fr, (x0, 820), (x0 + w, 1180), 180, 3, cv2.LINE_AA)
        cols = 3 if bright else 4
        rows = 1 if bright else 3
        cw = (w - 20) / cols; ch = (360 - 20) / rows
        for k in range(cols * rows):
            r, c = divmod(k, cols)
            o = sramp(u, 0.2 + k * 0.08, 0.5 + k * 0.08)
            xx = x0 + 10 + c * cw; yy = 830 + r * ch
            v = (225 if bright else 70) * o
            cv2.rectangle(fr, (int(xx + 4), int(yy + 4)), (int(xx + cw - 4), int(yy + ch - 4)), int(v), -1)
            if bright: draw_sym(fr, 'star', xx + cw / 2, yy + ch / 2, 40, int(30 * o))
        text_c(fr, name, FONT_LBL, 18, x0 + w / 2, 1220, int(190 * g), 1.0, spacing=3)
    text_c(fr, "VS", FONT_PILL, 30, 540, 1010, int(200 * g), 1.0)

def sc_tags(fr, t, u, d, P, V, i):
    add_cone(fr, 560, 640, F, 0.45, spread=260); dust(fr, t, 560, 640, F, 0.45, spread=260)
    floor(fr); lamp(fr, 560, 640, 0.45)
    s = 260; x0 = 430
    box(fr, x0, F, s)
    label(fr, P.get('box', 'THE TASK'), x0 + s / 2)
    person(fr, 200, F, 0.9, b=0.85, look=-0.7); label(fr, "YOU", 200)
    texts = P.get('texts', ["BORING", "HARD", "SCARY"])
    n = len(texts)
    bar_y = 760
    xs = [x0 + s / 2] if n == 1 else [lerp(x0 - 20, x0 + s + 20, k / (n - 1)) for k in range(n)]
    if u > 0.4: cv2.line(fr, (x0 - 60, bar_y), (x0 + s + 60, bar_y), 150, 2, cv2.LINE_AA)
    for k, txt in enumerate(texts):
        lt = u - (0.5 + k * 0.6)
        if lt < 0: continue
        drop = ease_out_back(ramp(lt, 0, 0.35))
        hang = [150, 210, 165, 190][k % 4]
        px = xs[k]; py = bar_y + hang * drop
        cv2.line(fr, (int(px), bar_y), (int(px), int(py)), 120, 2, cv2.LINE_AA)
        ang = 14 * math.sin(lt * 4.5 + k) * math.exp(-lt * 1.2) + [6, -3, -7, 4][k % 4]
        val, m, piv = tag_sprite(txt)
        blit_rot(fr, val, m * min(1, lt / 0.12), piv, ang, (px, py))

def sc_mirror(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.35, spread=380, top=40); floor(fr)
    # mirror frame on the right with reflection
    mx0, my0, mx1, my1 = 600, 760, 900, F
    cv2.rectangle(fr, (mx0, my0), (mx1, my1), 25, -1)
    rounded_rect(fr, mx0, my0, mx1, my1, 20, 220, 4)
    dim = P.get('dim', False)
    person(fr, 330, F, 1.0, b=0.95, look=0.8)
    label(fr, "YOU", 330)
    rb = 0.3 if dim else lerp(0.5, 0.85, sramp(u, 0.5, 1.5))
    sub = np.zeros_like(fr)
    person(sub, 750, F, 0.9 if not dim else 0.8, b=rb, look=-0.8)
    sub[:, :mx0 + 6] = 0; sub[:, mx1 - 6:] = 0; sub[:my0 + 6] = 0
    fr[:] = np.maximum(fr, sub)
    lbl = "WHO YOU SEE" if dim else "LAST YEAR"
    text_c(fr, lbl, FONT_LBL, 18, 750, my0 - 20, int(190 * sramp(u, 0.3, 0.8)), 1.0, spacing=3)
    if dim:
        text_c(fr, "?", FONT_NUM, 80, 750, 1010, int(200 * sramp(u, 0.6, 1.0)), 1.0)

def sc_lane(fr, t, u, d, P, V, i):
    k = lerp(0.6, 1.05, sramp(u, 0, 1.0))
    add_cone(fr, 540, 600, F, k, spread=320); dust(fr, t, 540, 600, F, k, spread=320)
    floor(fr)
    # a single lane going into the distance
    cv2.line(fr, (380, F), (510, 760), 200, 4, cv2.LINE_AA)
    cv2.line(fr, (700, F), (570, 760), 200, 4, cv2.LINE_AA)
    for k2 in range(6):
        p = ((u * 0.5 + k2 / 6) % 1)
        y = lerp(F - 10, 780, p ** 0.7); w2 = lerp(24, 4, p)
        cv2.line(fr, (540, int(y)), (540, int(y - w2 * 1.5)), int(200 * (1 - p)), int(max(1, w2 / 3)), cv2.LINE_AA)
    person(fr, 540, F, 1.1, b=1.0); label(fr, "YOU", 540)
    text_c(fr, "YOUR LANE", FONT_LBL, 18, 540, 740, int(200 * sramp(u, 0.3, 0.8)), 1.0, spacing=4)

def sc_burst(fr, t, u, d, P, V, i):
    floor(fr)
    hx, hy = person(fr, 540, F, 1.5, b=1.0)
    e = sramp(u, 0.2, 0.5)
    shake = math.sin(u * 50) * 5 * e * (1 - sramp(u, 1.5, d))
    for k in range(14):
        a = k * 2 * math.pi / 14 + 0.1
        r0 = 110 + 10 * math.sin(u * 8 + k); r1 = r0 + 140 * e
        cv2.line(fr, (int(hx + shake + r0 * math.cos(a)), int(hy + r0 * math.sin(a))), (int(hx + shake + r1 * math.cos(a)), int(hy + r1 * math.sin(a))), int(220 * e), 5, cv2.LINE_AA)
    # tiny trigger: a small car cutting in
    cx = lerp(1100, 760, sramp(u, 0.0, 0.4))
    rounded_rect(fr, cx - 60, F - 50, cx + 60, F - 14, 12, 180, 3)
    cv2.circle(fr, (int(cx - 34), F - 12), 12, 180, 3, cv2.LINE_AA); cv2.circle(fr, (int(cx + 34), F - 12), 12, 180, 3, cv2.LINE_AA)
    text_c(fr, "SOMETHING TINY", FONT_LBL, 16, cx, F + 36, int(170 * sramp(u, lines_rel(V, i, 1), lines_rel(V, i, 1) + 0.4)), 1.0, spacing=3)

def sc_cup(fr, t, u, d, P, V, i):
    mode = P.get('mode', 'fill')
    add_cone(fr, 540, 600, F, 0.35, spread=300); floor(fr)
    cx, top, bot, wt, wb = 540, 820, 1230, 200, 150
    def width_at(y): return lerp(wt, wb, (y - top) / (bot - top))
    if mode == 'fill': lvl = lerp(0.15, 0.92, sramp(u, 0.6, d - 0.4))
    elif mode == 'overflow': lvl = 1.0
    elif mode == 'look': lvl = 0.92
    else: lvl = lerp(0.92, 0.3, sramp(u, 0.5, d - 0.3))
    y = bot - (bot - top) * lvl
    poly = np.array([(cx - width_at(y), y), (cx + width_at(y), y), (cx + wb, bot), (cx - wb, bot)], np.int32)
    cv2.fillPoly(fr, [poly], 85, cv2.LINE_AA)
    # wobble surface
    for k in range(6):
        x0 = cx - width_at(y) + k * width_at(y) / 3
        cv2.line(fr, (int(x0), int(y)), (int(x0 + width_at(y) / 3), int(y + 4 * math.sin(u * 4 + k))), 200, 2, cv2.LINE_AA)
    cv2.polylines(fr, [np.array([(cx - wt, top), (cx - wb, bot), (cx + wb, bot), (cx + wt, top)], np.int32)], False, 230, 5, cv2.LINE_AA)
    cv2.ellipse(fr, (cx + wt + 30, 980), (40, 70), 0, -90, 90, 230, 5, cv2.LINE_AA)
    labels = P.get('labels', [])
    if mode == 'fill':
        for k, txt in enumerate(labels):
            st = 0.6 + k * (d - 1.0) / max(1, len(labels))
            p = ramp(u, st, st + 0.8)
            if 0 < p < 1:
                dy = lerp(560, y, p * p)
                cv2.circle(fr, (cx, int(dy)), 14, 230, -1, cv2.LINE_AA)
                text_c(fr, txt, FONT_LBL, 18, cx + 110, int(dy) + 6, 220, 1.0, spacing=3)
            elif p >= 1:
                text_c(fr, txt, FONT_LBL, 16, cx, int(bot - 30 - k * 60), 40, 1.0, spacing=3)
    if mode == 'overflow':
        p = ramp(u, 0.2, 0.9)
        if p < 1:
            cv2.circle(fr, (cx, int(lerp(560, top, p * p))), 12, 235, -1, cv2.LINE_AA)
        sp = sramp(u, 0.9, 1.6)
        for side in (-1, 1):
            for k in range(4):
                q = ((u * 0.8 + k / 4) % 1) * sp
                x = cx + side * (wt + 10 + q * 120); yy = top + q * q * 420
                cv2.circle(fr, (int(x), int(yy)), 8, int(220 * sp), -1, cv2.LINE_AA)
    if mode == 'look':
        gx = cx + 40 * math.sin(u * 1.5); gy = 960
        cv2.circle(fr, (int(gx), gy), 74, 0, 10); cv2.circle(fr, (int(gx), gy), 70, 235, 5, cv2.LINE_AA)
        cv2.line(fr, (int(gx + 50), gy + 50), (int(gx + 110), gy + 110), 235, 14, cv2.LINE_AA)
    if mode == 'drain':
        for k, txt in enumerate(labels):
            st = 0.5 + k * (d - 0.8) / max(1, len(labels))
            o = sramp(u, st, st + 0.3)
            draw_pill(fr, txt, 220 if k % 2 == 0 else 860, 880 + k * 120, o, scale=0.8, size=26, spacing=3)

def sc_climb(fr, t, u, d, P, V, i):
    add_cone(fr, 640, 560, F, 0.4, spread=360); floor(fr)
    steps = 6
    for k in range(steps):
        x0 = 200 + k * 110; y = F - k * 80
        cv2.line(fr, (x0, y), (x0 + 110, y), 200, 3, cv2.LINE_AA)
        cv2.line(fr, (x0 + 110, y), (x0 + 110, y - 80), 200, 3, cv2.LINE_AA)
    # goal star at the top
    draw_sym(fr, 'star', 200 + steps * 110 + 40, F - steps * 80 - 40, 70, 235)
    t1 = lines_rel(V, i, 1)
    up = sramp(u, 0.2, t1)
    down = sramp(u, t1 + 0.2, t1 + 1.0) if P.get('fall') else 0
    pos = up * 4.6 - down * 3.0
    k = int(clamp(pos, 0, steps - 1)); fpos = pos - k
    x = 200 + pos * 110 + 55; y = F - k * 80 - (80 * smooth(fpos) if fpos > 0.6 else 0)
    person(fr, x, y, 0.62, b=0.95, look=0.6, bow=down)

def sc_door(fr, t, u, d, P, V, i):
    floor(fr)
    # old dim room on the left, bright unfamiliar door on the right
    dx0, dy0, dx1 = 690, 820, 860
    op = sramp(u, 0.2, 1.0)
    q = np.zeros((H // 4, W // 4), np.float32)
    yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32) * 4
    q = np.exp(-(((xx - 775) / 220) ** 2 + ((yy - 1150) / 260) ** 2)) * 80 * op
    fr[:] = cv2.add(fr, cv2.resize(q.astype(np.uint8), (W, H)))
    cv2.rectangle(fr, (dx0, dy0), (dx1, F), int(230 * op), -1)
    cv2.rectangle(fr, (dx0, dy0), (dx1, F), 230, 4, cv2.LINE_AA)
    cv2.fillPoly(fr, [np.array([(dx0, F), (dx1, F), (dx1 + 120, F + 120), (dx0 - 60, F + 120)], np.int32)], int(90 * op), cv2.LINE_AA)
    text_c(fr, "NEW", FONT_LBL, 18, (dx0 + dx1) / 2, dy0 - 20, int(200 * op), 1.0, spacing=4)
    # familiar dim room behind on the left
    cv2.rectangle(fr, (120, 900), (380, F), 30, -1)
    cv2.rectangle(fr, (120, 900), (380, F), 120, 3, cv2.LINE_AA)
    text_c(fr, "FAMILIAR", FONT_LBL, 18, 250, 880, 150, 1.0, spacing=4)
    # figure steps toward door, then gets pulled back
    t2 = lines_rel(V, i, 2)
    fwd = sramp(u, 0.3, t2 - 0.3); back = sramp(u, t2, t2 + 1.2)
    x = lerp(380, 620, fwd) - (620 - 300) * back
    person(fr, x, F, 0.9, b=lerp(0.9, 0.7, back), look=0.6 - 1.4 * back)
    if back > 0.01:
        cv2.line(fr, (int(x - 30), F - 120), (130, F - 120), int(160 * back), 2, cv2.LINE_AA)

def sc_search(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.35, spread=320); floor(fr)
    hx, hy = person(fr, 540, F, 1.3, b=0.9)
    label(fr, "YOU", 540)
    gx = 540 + 160 * math.sin(u * 1.1); gy = 1080 + 80 * math.cos(u * 1.4)
    found = sramp(u, d * 0.5, d * 0.7)
    if found > 0.01:
        gx = lerp(gx, 560, found); gy = lerp(gy, 1150, found)
        text_c(fr, P.get('lbl', 'FOUND IT'), FONT_LBL, 20, 560, 1000, int(220 * found), 1.0, spacing=4)
        cv2.circle(fr, (560, 1150), int(20 + 10 * math.sin(u * 6)), int(200 * found), 2, cv2.LINE_AA)
    cv2.circle(fr, (int(gx), int(gy)), 84, 0, 10); cv2.circle(fr, (int(gx), int(gy)), 80, 235, 5, cv2.LINE_AA)
    cv2.line(fr, (int(gx + 58), int(gy + 58)), (int(gx + 125), int(gy + 125)), 235, 14, cv2.LINE_AA)

def sc_talk(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 620, F, 0.35, spread=380, top=40); floor(fr)
    person(fr, 330, F, 1.1, b=0.95, look=0.7); person(fr, 750, F, 1.1, b=0.75, look=-0.7)
    label(fr, "YOU", 330); label(fr, "THEM", 750)
    rate = 1.4
    ph = (u * rate) % 2.0; side = int(ph) % 2; o = math.sin((ph % 1) * math.pi)
    # bubbles carry only filler dashes (small talk)
    bubble(fr, 390 if side == 0 else 690, 960, 170, 80, 200, o, 1, tail=-1 if side == 0 else 1)
    # empty heart-shaped 'need' outline between them, unfilled
    t2 = lines_rel(V, i, 2)
    hn = sramp(u, t2, t2 + 0.5)
    if hn > 0.01:
        pts = []
        for k in range(60):
            a = k / 60 * 2 * math.pi
            x = 16 * math.sin(a) ** 3; y = -(13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a))
            pts.append((540 + x * 5, 760 + y * 5))
        cv2.polylines(fr, [np.array(pts, np.int32)], True, int(220 * hn), 3, cv2.LINE_AA)
        text_c(fr, "THE NEED", FONT_LBL, 16, 540, 860, int(180 * hn), 1.0, spacing=3)

def sc_connect(fr, t, u, d, P, V, i):
    k = lerp(0.35, 0.9, sramp(u, 0.5, d))
    add_cone(fr, 540, 620, F, k, spread=320); dust(fr, t, 540, 620, F, k, spread=320)
    lamp(fr, 540, 620, k); floor(fr)
    # faint crowd fades away, leaving two people
    fade = sramp(u, 0.2, 1.2)
    for x in (120, 210, 870, 960):
        person(fr, x, F, 0.6, b=0.5 * (1 - fade))
    person(fr, 430, F, 1.1, b=1.0, look=0.7); person(fr, 650, F, 1.1, b=lerp(0.6, 1.0, sramp(u, 1.0, 2.0)), look=-0.7)
    label(fr, "YOU", 430); label(fr, "ONE PERSON", 650)
    t2 = lines_rel(V, i, 2)
    c = sramp(u, t2, t2 + 1.0)
    if c > 0.01:
        y = 1000 + 10 * math.sin(u * 3)
        cv2.line(fr, (470, int(y)), (int(lerp(470, 610, c)), int(y)), int(240 * c), 4, cv2.LINE_AA)
        if c > 0.95:
            pts = []
            for kk in range(40):
                a = kk / 40 * 2 * math.pi
                x = 16 * math.sin(a) ** 3; yy = -(13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a))
                pts.append((540 + x * 2.6, y - 70 + yy * 2.6))
            cv2.fillPoly(fr, [np.array(pts, np.int32)], int(230 * sramp(u, t2 + 1.0, t2 + 1.4)), cv2.LINE_AA)

def sc_wave(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.3, spread=440, top=60); floor(fr)
    x0, x1, yc, A = 120, 960, 980, 150
    prog = sramp(u, 0.1, d - 0.3)
    pts = []
    for k in range(int(200 * prog) + 2):
        p = k / 200
        x = lerp(x0, x1, p)
        y = yc - A * math.sin(p * 4 * math.pi) * (0.7 + 0.3 * math.sin(p * 9))
        pts.append((x, y))
    if len(pts) > 1:
        cv2.polylines(fr, [np.array(pts, np.int32)], False, 230, 4, cv2.LINE_AA)
        cv2.circle(fr, (int(pts[-1][0]), int(pts[-1][1])), 10, 240, -1, cv2.LINE_AA)
    cv2.line(fr, (x0, yc), (x1, yc), 70, 1, cv2.LINE_AA)
    text_c(fr, "HOW YOU FEEL", FONT_LBL, 18, 220, yc - A - 40, 170, 1.0, spacing=3)
    text_c(fr, "TIME", FONT_LBL, 16, x1 - 30, yc + 40, 130, 1.0, spacing=3)

def sc_calendar(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.35, spread=400, top=60); floor(fr)
    x0, y0, cs = 250, 740, 82
    mode = P.get('mode', 'streak')
    rng = np.random.default_rng(5)
    scattered = set(rng.choice(30, 6, replace=False).tolist())
    for k in range(30):
        r, c = divmod(k, 7)
        x = x0 + c * cs; y = y0 + r * cs
        cv2.rectangle(fr, (x, y), (x + cs - 8, y + cs - 8), 120, 2, cv2.LINE_AA)
        on = (k in scattered) if mode == 'scattered' else True
        st = (0.3 + k * 0.05) if mode == 'streak' else (0.3 + sorted(scattered).index(k) * 0.25 if k in scattered else 99)
        o = sramp(u, st, st + 0.2) if on else 0
        if o > 0.01:
            pts = np.array([(x + 18, y + 40), (x + 32, y + 56), (x + 58, y + 22)], np.int32)
            cv2.polylines(fr, [pts], False, int(235 * o), 5, cv2.LINE_AA)
    cv2.rectangle(fr, (x0, y0 - 60), (x0 + 7 * cs - 8, y0 - 8), 60, -1)
    text_c(fr, "30 DAYS", FONT_LBL, 20, x0 + 3.5 * cs, y0 - 24, 210, 1.0, spacing=4)

def sc_gears(fr, t, u, d, P, V, i):
    add_cone(fr, 540, 600, F, 0.4, spread=340); floor(fr)
    # a little machine: three meshing gears with a conveyor producing checkmarks
    gear(fr, 430, 980, 90, 10, u * 1.2, 200, 4)
    gear(fr, 600, 920, 64, 8, -u * 1.7 + 0.2, 200, 4)
    gear(fr, 560, 1120, 54, 7, -u * 2.0 + 0.1, 200, 4)
    cv2.line(fr, (300, 1230), (900, 1230), 180, 4, cv2.LINE_AA)
    for k in range(6):
        x = 320 + ((u * 120 + k * 110) % 600)
        cv2.polylines(fr, [np.array([(x - 14, 1200), (x - 2, 1212), (x + 18, 1188)], np.int32)], False, 230, 4, cv2.LINE_AA)
    person(fr, 860, F, 0.85, b=0.95, look=-0.6); label(fr, "YOU", 860)
    label(fr, "THE SYSTEM", 540, 820, op=sramp(u, 0.4, 0.8))

def sc_rocket(fr, t, u, d, P, V, i):
    k = lerp(0.5, 1.0, sramp(u, 0, 1.0))
    add_cone(fr, 540, 600, F, k, spread=320); dust(fr, t, 540, 600, F, k, spread=320)
    lamp(fr, 540, 600, k); floor(fr)
    # spark (motivation) then steady engine (system)
    t1 = lines_rel(V, i, 1)
    spark = sramp(u, 0.1, 0.4) * (1 - sramp(u, t1, t1 + 0.5))
    for j in range(10):
        a = j * 2 * math.pi / 10 + u
        cv2.line(fr, (int(430 + 40 * math.cos(a)), int(1000 + 40 * math.sin(a))), (int(430 + (40 + 60 * spark) * math.cos(a)), int(1000 + (40 + 60 * spark) * math.sin(a))), int(220 * spark), 3, cv2.LINE_AA)
    text_c(fr, "START", FONT_LBL, 18, 430, 900, int(200 * spark), 1.0, spacing=3)
    st = sramp(u, t1, t1 + 0.6)
    # steady walking figure along a long path with checkmarks behind
    x = lerp(300, 820, sramp(u, 0.3, d))
    for j in range(int((x - 300) / 60)):
        xx = 300 + j * 60
        cv2.polylines(fr, [np.array([(xx - 10, F - 20), (xx - 2, F - 12), (xx + 12, F - 30)], np.int32)], False, 210, 3, cv2.LINE_AA)
    person(fr, x, F, 1.0, b=1.0, look=0.7)
    text_c(fr, "KEEP GOING", FONT_LBL, 18, x, F - 260, int(210 * st), 1.0, spacing=3)

def sc_stage(fr, t, u, d, P, V, i):
    down = P.get('down', False)
    # stage platform
    sy = 1120
    cv2.rectangle(fr, (260, sy), (820, sy + 30), 120, -1)
    cv2.rectangle(fr, (260, sy), (820, sy + 30), 200, 3, cv2.LINE_AA)
    floor(fr)
    mv = sramp(u, 0.4, 1.6) if down else 0
    k = 1.0 - 0.6 * mv
    add_cone(fr, 540, 560, sy, k * 0.9, spread=200)
    lamp(fr, 540, 560, k)
    if not down or mv < 1:
        x = lerp(540, 540, mv); y = lerp(sy, F, mv)
    px = lerp(540, 860, mv); py = lerp(sy, F, mv)
    person(fr, px, py, 1.0, b=1.0)
    # audience heads with eyes, in front
    for j in range(8):
        x = 120 + j * 120
        if down and abs(x - 860) < 60: continue
        cv2.circle(fr, (x, 1260), 30, 60, -1, cv2.LINE_AA)
        o = sramp(u, 0.2 + j * 0.06, 0.5 + j * 0.06) * (1 - mv)
        lookx = (px - x) / 200
        for dx in (-9, 9):
            cv2.circle(fr, (int(x + dx + clamp(lookx, -1, 1) * 4), 1254), 4, int(230 * o), -1, cv2.LINE_AA)
    if down: label(fr, "YOU", px, F + 36, op=mv)

def sc_calm(fr, t, u, d, P, V, i):
    k = lerp(0.5, 1.0, sramp(u, 0, 1.5))
    add_cone(fr, 540, 620, F, k, spread=320); dust(fr, t, 540, 620, F, k, spread=320)
    lamp(fr, 540, 620, k); floor(fr)
    hx, hy = person(fr, 430, F, 1.25, b=lerp(0.85, 1.0, sramp(u, 0.5, 2.0)))
    label(fr, "YOU", 430)
    for j in range(6):
        st = 0.3 + j * 0.45
        p = ramp(u, st, st + 1.8)
        if p <= 0 or p >= 1: continue
        x = hx + 40 + p * 260; y = hy - 60 - p * 260 + math.sin(p * 6) * 20
        cloud(fr, x, y, lerp(0.3, 0.08, p), 1 - p)

SCENES = dict(phone=sc_phone, slot=sc_slot, drops=sc_drops, hook=sc_hook, hurdles=sc_hurdles, appmove=sc_appmove,
              finish=sc_finish, bed=sc_bed, crowd=sc_crowd, alarm=sc_alarm, tribe=sc_tribe, files=sc_files,
              stacking=sc_stacking, shield=sc_shield, scale=sc_scale, battery=sc_battery, fork=sc_fork,
              hourglass=sc_hourglass, boundary=sc_boundary, chain=sc_chain, groove=sc_groove, loop=sc_loop,
              paths=sc_paths, swap=sc_swap, ladder=sc_ladder, bars=sc_bars, tags=sc_tags, mirror=sc_mirror,
              lane=sc_lane, burst=sc_burst, cup=sc_cup, climb=sc_climb, door=sc_door, search=sc_search,
              talk=sc_talk, connect=sc_connect, wave=sc_wave, calendar=sc_calendar, gears=sc_gears,
              rocket=sc_rocket, stage=sc_stage, calm=sc_calm)

CAMS = [
    (1.05, 1.14, (540, 1000), (540, 1010), (540, 1000)),
    (1.0, 1.08, (540, 930), (540, 960), (540, 960)),
    (1.08, 1.08, (480, 1000), (600, 1000), (540, 1000)),
    (1.15, 1.02, (540, 1000), (540, 1000), (540, 1000)),
    (1.0, 1.1, (540, 920), (540, 900), (540, 940)),
    (1.1, 1.0, (560, 1000), (520, 960), (540, 990)),
    (1.04, 1.12, (540, 1000), (540, 1020), (540, 1000)),
    (1.08, 1.08, (600, 1020), (480, 1020), (540, 1010)),
    (1.1, 1.2, (560, 1060), (560, 1080), (540, 1030)),
]

# =============== frame ===============
def draw_caption(fr, t, caps):
    for (a, b, s, win) in caps:
        if not (a <= t < b): continue
        sp = [(sprite(w, FONT_ITA if it else FONT_CAP, 64 if it else 52), it) for w, it in parse_words(s)]
        space = 15
        widths = [x[0][0].shape[1] for x in sp]
        total = sum(widths) + space * (len(sp) - 1)
        lines = [list(range(len(sp)))]
        if total > 940 and len(sp) > 1:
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

def draw_sticker(fr, txt, lt, fo, ang, strike):
    pop = ease_out_back(ramp(lt, 0, 0.28))
    if pop <= 0.02 or fo <= 0.01: return
    a, b = sprite(txt, FONT_NUM, 50)
    w, h = a.shape[1] + 70, 92
    L = np.zeros((h + 40, w + 40), np.uint8)
    rounded_rect(L, 30, 30, w + 30, h + 30, 14, 70)          # offset slab (dim accent)
    rounded_rect(L, 18, 18, w + 18, h + 18, 14, 225)         # sticker body
    blit(L, a, 18 + 35, 18 + h / 2 - a.shape[0] / 2 + 3, 20, 1.0)
    if strike:
        k = min(1, max(0, (lt - 0.45) / 0.25))
        if k > 0:
            cv2.line(L, (24, 18 + h // 2 + 4), (24 + int((w - 12) * k), 18 + h // 2 - 4), 20, 9, cv2.LINE_AA)
    sz = max(0.05, pop)
    cx, cy = 540, 1462
    M = cv2.getRotationMatrix2D((L.shape[1] / 2, L.shape[0] / 2), ang, sz)
    M[0, 2] += cx - L.shape[1] / 2; M[1, 2] += cy - L.shape[0] / 2
    R = cv2.warpAffine(L, M, (W, H), flags=cv2.INTER_LINEAR)
    if fo < 1: R = cv2.convertScaleAbs(R, alpha=fo)
    m = R > 0
    fr[m] = R[m]

def draw_badge(fr, t, V):
    st = None; since = 0
    for p in V.parts:
        if p['a'] <= t:
            ns = V.spec['loops'][p['line']]
            if ns != st: st = ns; since = p['a']
    if st is None or t >= V.SC[-2]: return
    cx, cy, r = 968, 196, 40
    pop = ease_out_back(ramp(t - since, 0, 0.3))
    rr = r * (0.6 + 0.4 * pop)
    cv2.circle(fr, (cx, cy), int(rr), 235 if st == 'v' else 150, 5, cv2.LINE_AA)
    if st == '?':
        a, b = sprite('?', FONT_NUM, int(56 * (0.6 + 0.4 * pop)))
        blit(fr, a, cx - a.shape[1] / 2, cy - a.shape[0] / 2 + 2, 235, 1.0)
    else:
        k = rr / r
        pts = [(cx - 17 * k, cy + 1 * k), (cx - 5 * k, cy + 13 * k), (cx + 18 * k, cy - 13 * k)]
        cv2.polylines(fr, [np.int32(pts)], False, 245, 7, cv2.LINE_AA)

def frame(V, t):
    SC = V.SC
    i = V.scene_index(t)
    nsc = len(V.spec['scenes'])
    if i >= nsc:
        fr = np.zeros((H, W), np.uint8)
        o = sramp(t, SC[-2] + 0.15, SC[-2] + 0.7)
        endt = V.spec.get('end', "YOU'RE NOT LAZY.")
        size = 100 if len(endt) <= 14 else (80 if len(endt) <= 20 else 64)
        text_c(fr, endt, FONT_NUM, size, 540, 930, 240, o)
        text_c(fr, HANDLE, FONT_LBL, 46, 540, 1040, 225, sramp(t, SC[-2] + 0.6, SC[-2] + 1.1))
        text_c(fr, "FOLLOW FOR MORE", FONT_LBL, 22, 540, 1100, 120, sramp(t, SC[-2] + 0.9, SC[-2] + 1.4), spacing=7)
        if V.spec.get('comment'):
            oc = sramp(t, SC[-2] + 1.2, SC[-2] + 1.7)
            text_c(fr, 'COMMENT "ME"', FONT_NUM, 72, 540, 1250, 240, oc)
            text_c(fr, "IF THIS IS YOU", FONT_LBL, 28, 540, 1320, 200, oc, spacing=6)
        snd = V.spec.get('send')
        if snd:
            o3 = sramp(t, SC[-2] + 0.3, SC[-2] + 0.8)
            text_c(fr, "SEND THIS TO SOMEONE WHO", FONT_LBL, 24, 540, 640, 200, o3, spacing=6)
            sz = 64
            while sprite(snd, FONT_NUM, sz)[0].shape[1] > 960 and sz > 36: sz -= 4
            text_c(fr, snd, FONT_NUM, sz, 540, 720, 195, o3)
        g = glow(fr, 0.6)
        return cv2.merge([cv2.LUT(g, V.LUT[0]), cv2.LUT(g, V.LUT[1]), cv2.LUT(g, V.LUT[2])])
    u = t - SC[i]; d = SC[i + 1] - SC[i]; p = smooth(u / d)
    fr = np.zeros((H, W), np.uint8)
    s = V.spec['scenes'][i]
    SCENES[s['type']](fr, t, u, d, s.get('P', {}), V, i)
    s0, s1, c0, c1, scn = CAMS[(i + V.spec.get('cam_off', 0)) % len(CAMS)]
    sc = lerp(s0, s1, p); cx = lerp(c0[0], c1[0], p); cy = lerp(c0[1], c1[1], p)
    if V.spec.get('loops'):
        pa = [q['a'] for q in V.parts if q['a'] <= t]
        if pa and t - pa[-1] < 0.3 and pa[-1] > SC[i] + 0.3:
            k_ = 1 - (t - pa[-1]) / 0.3
            sc *= 1 + 0.06 * k_ * k_
    M = np.float32([[sc, 0, scn[0] - sc * cx], [0, sc, scn[1] - sc * cy]])
    fr = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR)
    fr[:500] = (fr[:500].astype(np.float32) * np.linspace(0, 1, 500, dtype=np.float32)[:, None] ** 0.8).astype(np.uint8)
    fr = glow(fr)
    val, lbl, ct = V.counter_at(t)
    if val:
        a = sramp(t, ct, ct + 0.2)
        if ct not in SC: a = lerp(0.55, 1.0, sramp(t, ct, ct + 0.12))
        size = 150 if len(val) <= 5 else (120 if len(val) <= 7 else 100)
        text_c(fr, val, FONT_NUM, size, 540, 392 + 18 * (1 - a), 232, a)
        text_c(fr, lbl, FONT_LBL, 22, 540, 446, 120, 1.0, spacing=7)
    text_c(fr, HANDLE, FONT_LBL, 26, 900, 560, 175, 0.85)
    if V.spec.get('loops'):
        stk = [(a, b, sx, False) for (a, b, sx) in V.pills]
        for (li, sx) in V.spec.get('strikes', []):
            stk.append((V.ls[li], V.le[li] + 0.35, sx, True))
        for k_, (a, b, sx, strike) in enumerate(sorted(stk)):
            if a <= t < b:
                draw_sticker(fr, sx, t - a, 1 - ramp(t, b - 0.15, b), (-4 if k_ % 2 else 4), strike)
        draw_badge(fr, t, V)
    else:
      for (a, b, sx) in V.pills:
        if a <= t < b:
            o = sramp(t, a, a + 0.25) * (1 - ramp(t, b - 0.2, b))
            draw_pill(fr, sx, 540, 1462, o, scale=lerp(0.9, 1.0, o))
    draw_caption(fr, t, V.caps)
    hk = V.spec.get('hook')
    if i == 0 and hk:
        ho = 1 - sramp(t, 2.0, 2.5)
        if ho > 0.01:
            fr[480:900] = (fr[480:900].astype(np.float32) * (1 - 0.75 * ho)).astype(np.uint8)
            size = 118
            for li, (line, val) in enumerate(zip(hk, (248, 196))):
                sz = size
                while True:
                    a_, b_ = sprite(line, FONT_NUM, sz)
                    if a_.shape[1] <= 960 or sz < 60: break
                    sz -= 6
                blit(fr, a_, 540 - a_.shape[1] / 2, 660 + li * int(sz * 1.08) - b_, val, ho)
    col = cv2.merge([cv2.LUT(fr, V.LUT[0]), cv2.LUT(fr, V.LUT[1]), cv2.LUT(fr, V.LUT[2])])
    fin = (0.0 if V.spec.get('hook') else 0.35) if i == 0 else 0.12
    fade = (1.0 if fin == 0 else sramp(u, 0, fin)) * (1 - sramp(u, d - 0.1, d))
    if i == nsc - 1: fade = sramp(u, 0, 0.12) * (1 - sramp(u, d - 0.4, d))
    if fade < 1: col = cv2.convertScaleAbs(col, alpha=fade)
    return col

# =============== render + audio ===============
def render_segments(V, idxs, outdir):
    os.makedirs(outdir, exist_ok=True)
    for idx in idxs:
        a, b = V.SC[idx], V.SC[idx + 1]
        f0, f1 = int(round(a * FPS)), int(round(b * FPS))
        tmp = os.path.join(outdir, f"seg{idx:02d}.tmp.mp4")
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-vf", "unsharp=5:5:0.45:5:5:0", "-c:v", "libx264", "-crf", "11", "-preset", "medium", "-tune", "animation", "-profile:v", "high", "-g", str(FPS * 2), "-pix_fmt", "yuv420p", "-r", str(FPS), tmp]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for k in range(f0, f1): p.stdin.write(frame(V, k / FPS).tobytes())
        p.stdin.close()
        if p.wait() == 0: os.replace(tmp, os.path.join(outdir, f"seg{idx:02d}.mp4"))
        else: raise SystemExit(f"segment {idx} failed")

def sfx_events(V):
    ev = []; prev = None
    for k in range(int(V.SC[-1] * FPS)):
        t = k / FPS
        v = V.counter_at(t)[0] if t < V.SC[-2] else ""
        if prev is not None and v != prev and v: ev.append((t, "tick"))
        prev = v
    for p_ in V.pills: ev.append((p_[0], "pop"))
    for s in V.SC[1:-1]: ev.append((s - 0.05, "whoosh"))
    ev.append((V.SC[-3] + 0.4, "chime"))
    return ev

def load_wav(p):
    w = wave.open(p); ch = w.getnchannels()
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return a.reshape(-1, ch)

def make_audio(V, voice_wav, out_clean, out_music):
    from scipy.signal import lfilter
    SR = 44100; N = int(V.SC[-1] * SR)
    v = load_wav(voice_wav)[:, 0]
    vo = np.zeros(N); i0 = int(OFF * SR); n = min(len(v), N - i0); vo[i0:i0 + n] = v[:n]; vo = vo / np.abs(vo).max() * 0.9
    fx = np.zeros(N); r2 = np.random.default_rng(11)
    def put(t0, sig):
        i0 = int(t0 * SR)
        if i0 < 0: return
        i1 = min(N, i0 + len(sig)); fx[i0:i1] += sig[:i1 - i0]
    for t0, kind in sfx_events(V):
        if kind == 'tick':
            L = int(0.05 * SR); tt = np.arange(L) / SR; put(t0, (0.5 * np.sin(2 * np.pi * 2400 * tt) + 0.5 * r2.standard_normal(L)) * np.exp(-tt / 0.006) * 0.22)
        elif kind == 'pop':
            L = int(0.12 * SR); tt = np.arange(L) / SR; f = 900 * np.exp(-tt * 18) + 380; put(t0, np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / 0.03) * 0.28)
        elif kind == 'whoosh':
            L = int(0.4 * SR); tt = np.arange(L) / SR; nz = lfilter([0.08], [1, -0.92], r2.standard_normal(L)); put(t0 - 0.2, nz * np.sin(np.pi * tt / 0.4) ** 2 * 0.5)
        elif kind == 'chime':
            L = int(1.6 * SR); tt = np.arange(L) / SR; put(t0, sum(np.sin(2 * np.pi * f * tt) for f in (880, 1318.5, 1760)) * np.exp(-tt / 0.45) * 0.08)
    def write(path, x):
        x = x / max(1, np.abs(x).max() / 0.95)
        st = np.stack([x[:, 0], x[:, 1]], 1) if x.ndim == 2 else np.stack([x, x], 1)
        o = wave.open(path, 'wb'); o.setnchannels(2); o.setsampwidth(2); o.setframerate(SR); o.writeframes((st * 32767).astype(np.int16).tobytes()); o.close()
    write(out_clean, vo * 0.95 + fx * 0.6)
    # music: song up to 50.4s (before TikTok outro), looped with crossfade if needed
    m = load_wav('/home/claude/bgm/bgm.wav')
    CUT = int(50.4 * SR); m = m[:CUT]
    XF = int(1.5 * SR)
    mus = np.zeros((N, 2)); pos = 0
    while pos < N:
        L = min(len(m), N - pos)
        seg = m[:L].copy()
        if pos > 0:
            ramp_in = np.clip(np.arange(L) / XF, 0, 1)[:, None]; seg *= ramp_in
        mus[pos:pos + L] += seg
        if pos + len(m) >= N: break
        # fade out tail of this loop, next loop starts XF before the end
        tail0 = pos + len(m) - XF
        mus[tail0:pos + len(m)] *= np.linspace(1, 0, XF)[:, None]
        pos = tail0
    t = np.arange(N) / SR
    fade = np.clip(t / 1.0, 0, 1) * np.clip((V.SC[-1] - 0.3 - t) / 2.0, 0, 1)
    env = np.convolve(np.abs(vo), np.ones(int(0.3 * SR)) / int(0.3 * SR), 'same')
    duck = 1 - 0.7 * np.clip(env * 8, 0, 1)
    out = mus * (fade * duck * 0.18)[:, None] + vo[:, None] * 0.95 + fx[:, None] * 0.6
    write(out_music, out)
