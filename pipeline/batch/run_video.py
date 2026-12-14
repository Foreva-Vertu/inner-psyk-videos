import sys, os, subprocess
sys.path.insert(0, '/home/claude/batch')
import specs, engine
n = int(sys.argv[1]); v = specs.V[n - 1]
V = engine.Video(v, timing=f'/home/claude/batch/timing/v{n:02d}.json')
out = f'/home/claude/batch/out/v{n:02d}'; os.makedirs(out, exist_ok=True)
nseg = len(V.SC) - 1
from multiprocessing import Process
half = [list(range(0, nseg, 2)), list(range(1, nseg, 2))]
ps = [Process(target=engine.render_segments, args=(V, h, out + '/segs')) for h in half]
[p.start() for p in ps]; [p.join() for p in ps]
with open(out + '/list.txt', 'w') as f:
    for k in range(nseg): f.write(f"file '{out}/segs/seg{k:02d}.mp4'\n")
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', out + '/list.txt', '-c', 'copy', out + '/video_only.mp4'], check=True)
print('done', n, round(V.SC[-1], 2))
