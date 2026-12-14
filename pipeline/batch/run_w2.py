"""Week 2 reel: python3 run_w2.py NN [--stills]
voice clips: /home/claude/w2/voice/NN_XX.wav (one per line) + NN_send.wav"""
import sys, os, json, re, subprocess, shutil, wave
import numpy as np
sys.path.insert(0, '/home/claude/batch')
import engine_loops as E
from specs_w2 import V as SPECS

n = sys.argv[1]; spec = dict(SPECS[n]); STILLS = '--stills' in sys.argv
VD = os.environ.get('VD', '/home/claude/w2/voice'); WD = f'/home/claude/w2/work/{n}'; os.makedirs(WD, exist_ok=True)
SR = 44100; GAP_PART, GAP_LINE = 0.18, float(os.environ.get('GAP_LINE', '0.28'))

def load(p, tempo=1.1):
    a = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-af', f'atempo={tempo}', '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'],
                       capture_output=True, check=True).stdout
    return np.frombuffer(a, np.int16).astype(np.float32)

def voiced(x, thr_db=-40, min_sil=0.16):
    """non-silent spans (samples) using 10 ms RMS frames"""
    hop = SR // 100; nfr = len(x) // hop
    r = np.sqrt(np.mean(x[:nfr * hop].reshape(nfr, hop) ** 2, 1) + 1e-9)
    on = 20 * np.log10(r / 32768) > thr_db
    spans = []; k = 0
    while k < nfr:
        if on[k]:
            j = k
            while j < nfr and on[j]: j += 1
            spans.append([k, j]); k = j
        else: k += 1
    merged = []
    for a, b in spans:
        if merged and (a - merged[-1][1]) < min_sil * 100: merged[-1][1] = b
        else: merged.append([a, b])
    return [(a * hop, b * hop) for a, b in merged if b - a >= 6]

def split_parts(x, k):
    sp = voiced(x)
    if not sp: raise SystemExit('silent clip')
    if len(sp) > k:   # merge smallest gaps until k
        while len(sp) > k:
            g = [sp[i + 1][0] - sp[i][1] for i in range(len(sp) - 1)]; i = int(np.argmin(g))
            sp[i] = (sp[i][0], sp[i + 1][1]); del sp[i + 1]
    if len(sp) < k:   # split the longest span by its widest internal low-energy point
        while len(sp) < k:
            i = int(np.argmax([b - a for a, b in sp])); a, b = sp[i]
            hop = SR // 100; seg = x[a:b]; nfr = len(seg) // hop
            r = np.sqrt(np.mean(seg[:nfr * hop].reshape(nfr, hop) ** 2, 1))
            lo, hi = int(nfr * 0.2), int(nfr * 0.8); m = lo + int(np.argmin(r[lo:hi]))
            sp[i:i + 1] = [(a, a + m * hop), (a + m * hop, b)]
    return sp

parts = E.parts_of(spec['lines'])
out = []; segs = []; t = 0.0
for li in range(len(spec['lines'])):
    x = load(f'{VD}/{n}_{li:02d}.wav')
    k = sum(1 for p in parts if p['line'] == li)
    sp = split_parts(x, k)
    for j, (a, b) in enumerate(sp):
        a = max(0, a - int(0.02 * SR)); b = min(len(x), b + int(0.04 * SR))
        if out: g = GAP_PART if j else GAP_LINE; out.append(np.zeros(int(g * SR), np.float32)); t += g
        out.append(x[a:b]); segs.append([round(t, 3), round(t + (b - a) / SR, 3)]); t += (b - a) / SR
tight = np.concatenate(out); dur = len(tight) / SR
json.dump(dict(dur=dur, segs=segs), open(f'{WD}/timing.json', 'w'))
def wr(p, a):
    o = wave.open(p, 'wb'); o.setnchannels(1); o.setsampwidth(2); o.setframerate(SR)
    o.writeframes(np.clip(a, -32767, 32767).astype(np.int16).tobytes()); o.close()
wr(f'{WD}/tight.wav', tight)
s = load(f'{VD}/{n}_send.wav'); sp = voiced(s); s = s[max(0, sp[0][0] - 800):sp[-1][1] + 1600]
wr(f'{WD}/send.wav', s)

CH = "highpass=f=85,afftdn=nr=8:nf=-50,equalizer=f=280:t=o:w=1.2:g=-3,equalizer=f=3000:t=o:w=1.5:g=3,highshelf=f=6500:g=2,lowpass=f=11000:p=2,acompressor=threshold=-20dB:ratio=2.5:attack=8:release=120:makeup=2,deesser=i=0.3,aresample=44100:resampler=soxr"
for a in ('tight', 'send'):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', f'{WD}/{a}.wav', '-af', CH, '-ac', '1', '-c:a', 'pcm_s16le', f'{WD}/{a}_c.wav'], check=True)

Vd = E.Video(spec, timing=f'{WD}/timing.json')
# spoken send line on the end card
def rd(p):
    w = wave.open(p); return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
a = rd(f'{WD}/tight_c.wav'); s_ = rd(f'{WD}/send_c.wav'); sd = len(s_) / SR
Vd.SC[-1] = Vd.SC[-2] + max(2.8, 0.45 + sd + float(os.environ.get('END_TAIL', '1.4')))
at = int((Vd.SC[-2] + 0.45 - E.OFF) * SR)
s_ = s_ * (np.abs(a).max() / max(1, np.abs(s_).max()))
mix = np.zeros(max(len(a), at + len(s_)), np.float32); mix[:len(a)] = a; mix[at:at + len(s_)] += s_
wr(f'{WD}/voice.wav', mix)
total = Vd.SC[-1]
print(n, 'parts', len(parts), 'segs', len(segs), 'length', round(total, 2))

if STILLS:
    import cv2
    ts = [0.8, 2.2] + [ (Vd.SC[i] + Vd.SC[i + 1]) / 2 for i in range(1, len(Vd.SC) - 2)] + [Vd.SC[-2] + 2.0]
    for k_, tt in enumerate(ts): cv2.imwrite(f'{WD}/still{k_}.jpg', E.frame(Vd, tt)[::2, ::2], [cv2.IMWRITE_JPEG_QUALITY, 80])
    sys.exit()

outd = f'{WD}/r'; shutil.rmtree(outd, ignore_errors=True)
nseg = len(Vd.SC) - 1
from multiprocessing import Process
ps = [Process(target=E.render_segments, args=(Vd, list(range(k, nseg, 2)), outd + '/segs')) for k in (0, 1)]
[p.start() for p in ps]; [p.join() for p in ps]
open(outd + '/list.txt', 'w').write(''.join(f"file '{outd}/segs/seg{k:02d}.mp4'\n" for k in range(nseg)))
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', outd + '/list.txt', '-c', 'copy', outd + '/v.mp4'], check=True)
E.make_audio(Vd, f'{WD}/voice.wav', outd + '/clean.wav', outd + '/music.wav')
fin = '/home/claude/w2/final'; os.makedirs(fin, exist_ok=True)
for tag, au in (('', 'music.wav'), (' (no music)', 'clean.wav')):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', outd + '/v.mp4', '-i', outd + '/' + au, '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
                    '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11', '-ar', '48000', '-c:a', 'aac', '-b:a', '256k', '-shortest', f"{fin}/{spec['slug']}{tag}.mp4"], check=True)
shutil.rmtree(outd + '/segs', ignore_errors=True)
print('done', n, round(total, 1))
