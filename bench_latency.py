"""Measure end-to-end latency: when is a word SPOKEN vs when does it first APPEAR?

Replays a wav in real time through StreamingASR and records, for every word, the
wall-clock moment it first shows up in the caption string. Ground-truth onsets
come from a full-file offline decode of the same audio.
"""
import queue
import sys
import threading
import time
import wave

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from asr_engine import GraniteCTC, StreamingASR  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else r"testdata\multi.wav"
BLOCK_MS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
STEP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.22
MIN_BUF = float(sys.argv[4]) if len(sys.argv) > 4 else 0.35
POLL_MS = int(sys.argv[5]) if len(sys.argv) > 5 else 70

with wave.open(path, "rb") as w:
    ch, rate = w.getnchannels(), w.getframerate()
    d = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
if ch > 1:
    d = d.reshape(-1, ch).mean(axis=1)
wav = d.astype(np.float32) / 32768.0
assert rate == 16000

asr = GraniteCTC()

# ---- component timing -------------------------------------------------------
probe = wav[: 16000 * 3]
for _ in range(3):
    asr.transcribe_aligned(probe)
asr.torch.cuda.synchronize()

t = time.perf_counter()
for _ in range(20):
    feats = asr._features(probe)
asr.torch.cuda.synchronize()
feat_ms = (time.perf_counter() - t) / 20 * 1000

t = time.perf_counter()
for _ in range(20):
    with asr.torch.inference_mode():
        asr.model(**feats).logits
asr.torch.cuda.synchronize()
fwd_ms = (time.perf_counter() - t) / 20 * 1000

t = time.perf_counter()
for _ in range(20):
    asr.transcribe_aligned(probe)
asr.torch.cuda.synchronize()
total_ms = (time.perf_counter() - t) / 20 * 1000

print(f"component cost on a 3s window:")
print(f"   features (mel+deltas) : {feat_ms:6.1f} ms")
print(f"   model forward         : {fwd_ms:6.1f} ms")
print(f"   full transcribe       : {total_ms:6.1f} ms  (decode = "
      f"{total_ms - feat_ms - fwd_ms:.1f} ms)")

# ---- ground truth -----------------------------------------------------------
truth = asr.transcribe_aligned(wav)
print(f"\nground truth: {len(truth)} words\n")

# ---- real-time replay -------------------------------------------------------
q: queue.Queue = queue.Queue()
engine = StreamingASR(q, asr, step=STEP, debug=False)
engine.min_buffer = MIN_BUF
engine.start()

BLOCK = int(16000 * BLOCK_MS / 1000)
t0 = None


def feeder():
    global t0
    t0 = time.perf_counter()
    for i in range(0, wav.size, BLOCK):
        q.put(wav[i:i + BLOCK].copy())
        target = t0 + (i + BLOCK) / 16000.0
        while time.perf_counter() < target:
            time.sleep(0.001)


threading.Thread(target=feeder, daemon=True).start()
while t0 is None:
    time.sleep(0.001)

seen: dict[str, float] = {}
deadline = t0 + wav.size / 16000.0 + 2.5
while time.perf_counter() < deadline:
    cap = engine.caption()
    now = time.perf_counter() - t0
    for i, wtok in enumerate(cap.split()):
        key = f"{i}:{wtok}"
        if key not in seen:
            seen[key] = now
    time.sleep(POLL_MS / 1000.0)
engine.stop()

# ---- align appearance times to truth ---------------------------------------
lat = []
idx = 0
for word in truth:
    for key, when in seen.items():
        pos, _, tok = key.partition(":")
        if tok == word.text and when >= word.start - 0.05 and key not in ("",):
            lat.append((word.text, word.start, when, when - word.start,
                        when - word.end))
            break
lat = [x for x in lat if 0 <= x[3] < 5]
if lat:
    delays = sorted(x[3] for x in lat)
    ends = sorted(max(0.0, x[4]) for x in lat)
    print(f"{'word':<16}{'spoken':>8}{'shown':>8}{'delay':>8}")
    for txt, st, sh, dl, de in lat[:8]:
        print(f"{txt:<16}{st:8.2f}{sh:8.2f}{dl:8.2f}")
    print(f"\nmatched {len(lat)} words")
    print(f"  median delay : {delays[len(delays)//2]*1000:6.0f} ms")
    print(f"  p90 delay    : {delays[int(len(delays)*0.9)]*1000:6.0f} ms")
    print(f"  min / max    : {delays[0]*1000:.0f} / {delays[-1]*1000:.0f} ms")
    print(f"  --- from word END (true lag behind the speaker) ---")
    print(f"  median : {ends[len(ends)//2]*1000:5.0f} ms   "
          f"p90 : {ends[int(len(ends)*0.9)]*1000:5.0f} ms   "
          f"max : {ends[-1]*1000:5.0f} ms")
print(f"\nsettings: block={BLOCK_MS}ms step={STEP}s min_buf={MIN_BUF}s poll={POLL_MS}ms")
