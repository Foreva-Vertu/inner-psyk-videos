import sys, os, subprocess
sys.path.insert(0, '/home/claude/batch')
import specs, engine
from covers import TITLES
SEND = {3: "CAN'T SAY NO", 4: "IS TRYING TO BREAK A HABIT", 5: "ALWAYS COMPARES THEMSELVES", 6: "SNAPS OVER LITTLE THINGS",
        7: "NEEDS TO HEAR THIS", 8: "FEELS ALONE IN A CROWD", 9: "KEEPS LOSING MOTIVATION", 10: "WORRIES WHAT PEOPLE THINK"}
n = int(sys.argv[1]); v = dict(specs.V[n - 1]); v['hook'] = TITLES[n]; v['send'] = SEND[n]
import json as _j
_H = _j.load(open('/home/claude/batch/hooks/text.json'))
if f'{n:02d}' in _H:
    _d = _H.get('_drop', {}).get(f'{n:02d}', 0)
    v['lines'] = [_H[f'{n:02d}']] + list(v['lines'][1 + _d:])
    if _d:
        def _m(x): return x if x == 0 else (0 if x <= _d else x - _d)
        v['scenes'] = [dict(s_, lines=sorted(set(_m(x) for x in s_['lines']))) for s_ in v['scenes']]
        for s_ in v['scenes']:
            if 'pill' in s_: s_['pill'] = (s_['pill'][0], min(s_['pill'][1], len(s_['lines']) - 1))
V = engine.Video(v, timing=f'/home/claude/batch/timing/v{n:02d}.json')
# audio
CH = "highpass=f=85,afftdn=nr=8:nf=-50,equalizer=f=280:t=o:w=1.2:g=-3,equalizer=f=3000:t=o:w=1.5:g=3,highshelf=f=6500:g=2,lowpass=f=11000:p=2,acompressor=threshold=-20dB:ratio=2.5:attack=8:release=120:makeup=2,deesser=i=0.3,aresample=44100:resampler=soxr"
wav = f'/home/claude/batch/clear/v{n:02d}.wav'
subprocess.run(['ffmpeg','-v','error','-y','-i',f'/home/claude/batch/tight/v{n:02d}.wav','-af',CH,'-ac','1','-c:a','pcm_s16le',wav],check=True)
import os, numpy as np, wave as _w
sw = f'/home/claude/batch/send/{n:02d}.wav'
if os.path.exists(sw):
    def rd(p):
        w = _w.open(p); return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32), w.getframerate()
    a, sr = rd(wav); s_, _ = rd(sw)
    sd = len(s_) / sr
    V.SC[-1] = V.SC[-2] + max(2.6, 0.45 + sd + 1.1)
    at = int((V.SC[-2] + 0.45 - engine.OFF) * sr)
    s_ = s_ * (np.abs(a).max() / max(1, np.abs(s_).max()))
    out_ = np.zeros(max(len(a), at + len(s_)), np.float32); out_[:len(a)] = a; out_[at:at + len(s_)] += s_
    wav = f'/home/claude/batch/clear/v{n:02d}_send.wav'
    o = _w.open(wav, 'wb'); o.setnchannels(1); o.setsampwidth(2); o.setframerate(sr); o.writeframes(np.clip(out_, -32767, 32767).astype(np.int16).tobytes()); o.close()
out = f'/home/claude/batch/out/v{n:02d}'
import shutil; shutil.rmtree(out + '/segs', ignore_errors=True)
nseg = len(V.SC) - 1
from multiprocessing import Process
ps = [Process(target=engine.render_segments, args=(V, list(range(k, nseg, 2)), out + '/segs')) for k in (0, 1)]
[p.start() for p in ps]; [p.join() for p in ps]
with open(out + '/list.txt', 'w') as f:
    for k in range(nseg): f.write(f"file '{out}/segs/seg{k:02d}.mp4'\n")
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', out + '/list.txt', '-c', 'copy', out + '/video_only.mp4'], check=True)
engine.make_audio(V, wav, out + '/clean.wav', out + '/music.wav')
final = '/home/claude/batch/final'
name = v['slug']
for tag, a in (('', 'music.wav'), (' (no music)', 'clean.wav')):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', out + '/video_only.mp4', '-i', out + '/' + a, '-map', '0:v', '-map', '1:a',
                    '-c:v', 'copy', '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11', '-ar', '48000', '-c:a', 'aac', '-b:a', '256k', '-shortest', f'{final}/{name}{tag}.mp4'], check=True)
print('revamped', n, round(V.SC[-1], 1))
