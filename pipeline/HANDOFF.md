# inner.psyk reel pipeline — handoff (Dec 14, 2026)

Faceless psychology reels for **@inner.psyk** (Instagram + TikTok). Dark stage, glowing stick figures, one accent color per topic, word-by-word captions, counters, pill labels, AI voice. 1080x1920, **60 fps** (set FPS=30 env var to go back; rendering takes about twice as long at 60).

## Restore in a fresh session
```
git clone https://github.com/Foreva-Vertu/inner-psyk-videos.git
cp -r inner-psyk-videos/pipeline/batch /home/claude/batch
cp -r inner-psyk-videos/pipeline/psy /home/claude/psy
cp -r inner-psyk-videos/pipeline/ot /home/claude/ot
```
Paths are hardcoded to /home/claude/{batch,psy,ot,bgm}. Needs python3, opencv, numpy, Pillow, ffmpeg, Inter + Liberation fonts (paths in psy/render.py).
**Music is NOT in the repo** (copyrighted TikTok song): ask the user to re-upload it; save the audio as /home/claude/bgm/bgm.wav cut at **50.4 s** (drops the TikTok outro). Every video also gets a "(no music)" version.
Voices (mp3/wav) are not in the repo either: new reels get new voices.

## Files
- batch/engine.py — scene library (42 scene types: `SCENES` dict), captions (`*word*` = italic accent), counters, pills, hook title (spec `hook`), end card with handle + `send` line, audio mix (`make_audio`, music ducking).
- batch/engine_loops.py — same engine + **open-loop extras** (spec `loops`: per-line '?' or 'v' badge top-right; zoom punch on every caption part; tilted sticker pills; spec `strikes`: [(line, "TEXT")] crossed-out sticker). **User approved using these from week 1 on.**
- batch/specs.py — the 10 original video specs (format reference: slug, color, end, lines, scenes[type, lines, counter, pill, P]).
- batch/revamp.py N — full render of reel N: hook text swap, voice chain, spoken send line, render, mix, writes final/<slug>.mp4 and "(no music)". (Switch its import to engine_loops for the extras.)
- batch/swap_hook.py, covers.py (TITLES + cover renderer), sample_loops.py (example using engine_loops).

## Voice (free): Kokoro Web
- https://voice-generator.pages.dev in the **built-in browser** on the user's PC (computer must be on). Voice **af_heart**, speed **0.9**.
- Generate each line, hook the page's URL.createObjectURL to collect audio blobs, then download ONE combined MP3 (user must approve the download in the desktop app) and split it by known byte sizes. Pull it with device_stage_files from C:\Users\xnapp\Downloads.
- Pane hidden = slow generation (~40 s/line). Watch for duplicate blobs (compare bytes).
- Write lines with "..." between caption parts; detected segments must equal caption parts or alignment fails.
- Tighten: atempo 1.1, gaps 0.18 s between parts / 0.28 s between lines.
- Clean chain (CH in revamp.py): highpass 85, afftdn, -3 dB @280, +3 dB @3k, +2 dB shelf @6.5k, lowpass 11k, gentle compressor, de-esser. **No exciter** (caused static). Final loudnorm -14 LUFS, AAC 256k.
- Export: crf 11, preset medium, tune animation, light unsharp.

## Hooks
Score every spoken first line with github.com/Jakeschincariol/instagram-agent-skill `skills/ig-reel/hookscore.py`; ship only **>= 75**. Concrete number/specific + "you" + stakes up front. Facts must be true (e.g. spotlight effect 2000, 66-day habit median).

## Posting
- Host files in this repo: videos/<slug>.mp4, covers/<slug>.jpg; raw.githubusercontent.com URLs. Push with `git -c push.negotiate=true push origin HEAD`.
- Windsor.ai instagram `create_video_post`, account **17841476860706810**: video_url, cover_url, caption, **is_ai_generated: true**, no trial params (too few followers).
- TikTok via Windsor refuses GitHub URLs → user posts TikTok manually (AI-generated content toggle on).
- **Never post without the user's approval.** Flow: one morning batch at 9:30 AM ET with the day's 3 reels → user replies "approve" → send_later posts at **10:45 AM, 2:45 PM, 7:15 PM ET**.
- Captions: hook line + emoji, "Send this to someone who …", 5 hashtags max.

## Colors (BGR) per topic
BLUE (255,190,40) anxiety/overthinking · EMBER (30,110,255) motivation/habits · VIOLET (235,70,160) self-worth/love/loneliness · CRIMSON (60,50,235) anger/ego/comparison. Handle @inner.psyk top-right + end card.

## Week 1 results (Dec 10–14) → decisions for week 2
- 11 reels, followers 2 → 8. Breakout: "Why you ruin things when they're going well" 984 views, 28 saves, 6 shares (posted 7:15 PM). Others plateau ~120 views.
- Rewritten hooks raised avg watch ~4.5 s → ~6.5 s; still most leave by 5–8 s of 33–37 s.
- Near-zero shares and zero comments.
- Week 2 plan (user approved): 21 reels (3/day); 20–25 s; "you're not broken" topics like the winner (fear of success, imposter syndrome, pushing people away, self-sabotage part 2…); add a comment prompt ("Comment ME if this is you"); open-loop extras on; pin the self-sabotage reel; watch the 7:15 PM slot.
- User is usage-conscious: write all 21 scripts in one pass for review before recording; avoid re-renders.

## Other scheduled tasks
- Research (read-only) runs Mon + Thu ~8 PM ET, adds an update to the Claude Doc playbook (doc id dafe56a8-e9db-49d0-b046-adfc55ea4e03).
