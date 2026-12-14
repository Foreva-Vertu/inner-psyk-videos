import sys, subprocess, shutil
sys.path.insert(0, '/home/claude/batch')
import specs, engine_loops as E
from covers import TITLES
from multiprocessing import Process
v = dict(specs.V[8]); v['hook'] = TITLES[9]; v['send'] = 'KEEPS LOSING MOTIVATION'
v['loops'] = ['?','?','v','v','v','?','?','?','v','?','v','v']; v['strikes'] = [(7, 'MORE MOTIVATION')]
V = E.Video(v, timing='/home/claude/batch/timing/v09.json')
out = '/home/claude/batch/out/loops09'; shutil.rmtree(out, ignore_errors=True)
n = len(V.SC) - 1
ps = [Process(target=E.render_segments, args=(V, list(range(k, n, 2)), out + '/segs')) for k in (0, 1)]
[p.start() for p in ps]; [p.join() for p in ps]
open(out + '/list.txt', 'w').write(''.join(f"file '{out}/segs/seg{k:02d}.mp4'\n" for k in range(n)))
subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',out+'/list.txt','-c','copy',out+'/v.mp4'],check=True)
E.make_audio(V, '/home/claude/batch/clear/v09.wav', out + '/clean.wav', out + '/music.wav')
subprocess.run(['ffmpeg','-v','error','-y','-i',out+'/v.mp4','-i',out+'/music.wav','-map','0:v','-map','1:a','-c:v','copy','-af','loudnorm=I=-14:TP=-1.5:LRA=11','-ar','48000','-c:a','aac','-b:a','256k','-shortest','/home/claude/batch/final/SAMPLE open loops - Why motivation disappears.mp4'],check=True)
print('ok')
