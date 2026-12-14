# swap_hook.py N : replace line 0 of reel N with hooks/NN.mp3 (new spoken hook), rebuild tight wav + timing, patch spec text
import sys, json, subprocess, numpy as np, wave
sys.path.insert(0, '/home/claude/batch'); import engine, specs
n = int(sys.argv[1]); k = f'{n:02d}'
NEW = json.load(open('hooks/text.json'))[k]
def rd(p):
    w = wave.open(p); return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32), w.getframerate()
# new hook: trim + atempo 1.1 at 24k->44.1k mono
subprocess.run(['ffmpeg','-v','error','-y','-i',f'hooks/{k}.mp3','-af','silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,atempo=1.1,aresample=44100','-ac','1','-c:a','pcm_s16le',f'hooks/{k}_t.wav'],check=True)
segs_h, _ = engine.detect_segments(f'hooks/{k}_t.wav')
h, sr = rd(f'hooks/{k}_t.wav')
# tighten internal gaps of hook to 0.18
pieces = []; newsegs = []; t = 0.0
for a, b in segs_h:
    pc = h[max(0, int((a - 0.03) * sr)):int((b + 0.03) * sr)]
    if pieces: pieces.append(np.zeros(int(0.18 * sr), np.float32)); t += 0.18
    newsegs.append([round(t + 0.03, 3), round(t + len(pc) / sr - 0.03, 3)]); pieces.append(pc); t += len(pc) / sr
nparts_new = len(segs_h)
old = json.load(open(f'backup/v{k}.json')) if False else json.load(open(f'timing/v{k}.json'))
ov, sr2 = rd(f'tight/v{k}.wav'); assert sr2 == sr
DROP = json.load(open('hooks/text.json')).get('_drop', {}).get(k, 0)
nold0 = len(engine.parts_of(specs.V[n-1]['lines'][:1 + DROP]))
cut = old['segs'][nold0][0] - 0.03
pieces.append(np.zeros(int(0.28 * sr), np.float32)); t += 0.28
shift = t - cut
rest = ov[int(cut * sr):]
pieces.append(rest)
for a, b in old['segs'][nold0:]: newsegs.append([round(a + shift, 3), round(b + shift, 3)])
out = np.concatenate(pieces)
o = wave.open(f'tight/v{k}.wav','wb'); o.setnchannels(1); o.setsampwidth(2); o.setframerate(sr); o.writeframes(np.clip(out,-32767,32767).astype(np.int16).tobytes()); o.close()
json.dump({'dur': len(out)/sr, 'segs': newsegs}, open(f'timing/v{k}.json','w'))
print(k, 'hook parts', nparts_new, 'expected', len(engine.parts_of([NEW])), 'old line0 parts', nold0, 'dur', round(len(out)/sr,1))
