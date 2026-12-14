import sys, os, math
sys.path.insert(0, '/home/claude/batch')
import numpy as np, cv2
import specs, engine
from render import sprite, blit, glow, FONT_NUM, FONT_LBL, lerp, smooth

TITLES = {
    2: ("WHY IT HITS", "AT 3AM"), 3: ("WHY YOU", "CAN'T SAY NO"), 4: ("WHY BAD", "HABITS STICK"),
    5: ("STOP", "COMPARING"), 6: ("IT'S NOT THE", "SMALL THING"), 7: ("WHY YOU RUIN", "GOOD THINGS"),
    8: ("LONELY IN", "A CROWD"), 9: ("WHY MOTIVATION", "DISAPPEARS"), 10: ("NO ONE IS", "WATCHING YOU"),
}
SCENE_PICK = {2: 0, 3: 0, 4: 0, 5: 3, 6: 2, 7: 3, 8: 0, 9: 0, 10: 2}

def fit_line(s, val, y, fr, maxw=960, size=124):
    while True:
        a, b = sprite(s, FONT_NUM, size)
        if a.shape[1] <= maxw or size < 60: break
        size -= 6
    blit(fr, a, 540 - a.shape[1] / 2, y - b, val, 1.0)
    return size

def cover(n):
    v = specs.V[n - 1]
    V = engine.Video(v, timing=f'/home/claude/batch/timing/v{n:02d}.json')
    i = SCENE_PICK[n]; s = v['scenes'][i]
    d = V.SC[i + 1] - V.SC[i]; u = min(d * 0.75, d - 0.2); t = V.SC[i] + u
    fr = np.zeros((1920, 1080), np.uint8)
    engine.SCENES[s['type']](fr, t, u, d, s.get('P', {}), V, i)
    # push the scene down a little to make room for the title
    sc = 1.0
    M = np.float32([[sc, 0, 540 - sc * 540], [0, sc, 1180 - sc * 1060]])
    fr = cv2.warpAffine(fr, M, (1080, 1920))
    fr = glow(fr)
    l1, l2 = TITLES[n]
    sz = fit_line(l1, 245, 620, fr)
    fit_line(l2, 190, 620 + int(sz * 1.05), fr, size=sz)
    a, b = sprite("@inner.psyk", FONT_LBL, 34)
    blit(fr, a, 540 - a.shape[1] / 2, 1560 - b, 200, 1.0)
    col = cv2.merge([cv2.LUT(fr, V.LUT[0]), cv2.LUT(fr, V.LUT[1]), cv2.LUT(fr, V.LUT[2])])
    return col

if __name__ == '__main__':
    out = '/home/claude/inner-psyk-videos/covers'; os.makedirs(out, exist_ok=True)
    thumbs = []
    for n in range(2, 11):
        c = cover(n)
        slug = specs.V[n - 1]['slug'].lower()
        import re
        slug = re.sub(r'[^a-z0-9]+', '-', slug).strip('-')
        cv2.imwrite(f'{out}/{slug}.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 92])
        g = c[240:1680]  # profile grid 3:4 crop
        thumbs.append(cv2.resize(g, (225, 300)))
    row1 = np.hstack(thumbs[:5]); row2 = np.hstack(thumbs[5:] + [np.zeros_like(thumbs[0])])
    cv2.imwrite('/home/claude/batch/inner.psyk covers preview.jpg', np.vstack([row1, row2]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print('ok')
