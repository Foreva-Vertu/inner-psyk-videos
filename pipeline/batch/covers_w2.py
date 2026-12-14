import sys, os, re
sys.path.insert(0, '/home/claude/batch')
import numpy as np, cv2
import engine_loops as E
from specs_w2 import V as SPECS
from covers import fit_line
from render import sprite, blit, glow, FONT_LBL

def slugify(s): return re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')

def cover(n, pick=0):
    v = SPECS[n]
    Vd = E.Video(v, timing=f'/home/claude/w2/work/{n}/timing.json')
    s = v['scenes'][pick]; i = pick
    d = Vd.SC[i + 1] - Vd.SC[i]; u = min(d * 0.75, d - 0.2); t = Vd.SC[i] + u
    fr = np.zeros((1920, 1080), np.uint8)
    E.SCENES[s['type']](fr, t, u, d, s.get('P', {}), Vd, i)
    fr = cv2.warpAffine(fr, np.float32([[1, 0, 0], [0, 1, 120]]), (1080, 1920))
    fr = glow(fr)
    l1, l2 = v['hook']
    sz = fit_line(l1, 245, 620, fr)
    fit_line(l2, 190, 620 + int(sz * 1.05), fr, size=sz)
    a, b = sprite("@inner.psyk", FONT_LBL, 34)
    blit(fr, a, 540 - a.shape[1] / 2, 1560 - b, 200, 1.0)
    return cv2.merge([cv2.LUT(fr, Vd.LUT[0]), cv2.LUT(fr, Vd.LUT[1]), cv2.LUT(fr, Vd.LUT[2])])

if __name__ == '__main__':
    out = '/home/claude/w2/covers'; os.makedirs(out, exist_ok=True)
    th = []
    for n in sys.argv[1:] or sorted(SPECS):
        c = cover(n, {'18': 1, '25': 1}.get(n, 0))
        cv2.imwrite(f"{out}/{slugify(SPECS[n]['slug'])}.jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 92])
        th.append(cv2.resize(c[240:1680], (180, 240)))
    while len(th) % 7: th.append(np.zeros_like(th[0]))
    cv2.imwrite('/home/claude/w2/covers_preview.jpg', np.vstack([np.hstack(th[i:i + 7]) for i in range(0, len(th), 7)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print('covers ok', len(SPECS))
