"""Attach a voice file to a rendered video: makes the clean and music versions."""
import sys, os, subprocess
sys.path.insert(0, '/home/claude/batch')
import specs, engine
n = int(sys.argv[1]); mp3 = sys.argv[2]
v = specs.V[n - 1]
V = engine.Video(v, timing=f'/home/claude/batch/timing/v{n:02d}.json')
out = f'/home/claude/batch/out/v{n:02d}'
wav = out + '/voice.wav'
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', mp3, '-ar', '44100', '-ac', '1', wav], check=True)
engine.make_audio(V, wav, out + '/clean.wav', out + '/music.wav')
final = '/home/claude/batch/final'; os.makedirs(final, exist_ok=True)
name = v['slug']
for tag, a in (('', 'music.wav'), (' (no music)', 'clean.wav')):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', out + '/video_only.mp4', '-i', out + '/' + a, '-map', '0:v', '-map', '1:a',
                    '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', f'{final}/{name}{tag}.mp4'], check=True)
print('final', n)
