import sys, os, subprocess
sys.path.insert(0, '/home/claude/batch')
import specs, engine
from covers import TITLES
n = int(sys.argv[1]); v = dict(specs.V[n - 1]); v['hook'] = TITLES[n]
V = engine.Video(v, timing=f'/home/claude/batch/timing/v{n:02d}.json')
out = f'/home/claude/batch/out/v{n:02d}'
os.remove(out + '/segs/seg00.mp4')
engine.render_segments(V, [0], out + '/segs')
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', out + '/list.txt', '-c', 'copy', out + '/video_only.mp4'], check=True)
print('hooked', n)
