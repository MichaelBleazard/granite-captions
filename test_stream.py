"""Replay a wav through the streaming decoder in real time and show how captions evolve."""
import queue
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import threading
import time
import wave

import numpy as np

from asr_engine import GraniteCTC, StreamingASR  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else \
    r"testdata\multi.wav"

with wave.open(path, "rb") as w:
    rate = w.getframerate()
    ch = w.getnchannels()
    data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
if ch > 1:
    data = data.reshape(-1, ch).mean(axis=1)
wav = (data.astype(np.float32) / 32768.0)
assert rate == 16000, rate
print(f"replaying {path}  ({wav.size / 16000:.2f}s)")

asr = GraniteCTC()
print("full-file reference:", " ".join(w.text for w in asr.transcribe_aligned(wav)))
print("-" * 70)

q: queue.Queue = queue.Queue()
rc = float(sys.argv[2]) if len(sys.argv) > 2 else 0.65
print(f"right_context = {rc}")
dbg = len(sys.argv) > 3
engine = StreamingASR(q, asr, right_context=rc, debug=dbg)
engine.start()

BLOCK = 160  # 10 ms, matching audio_source default


def feeder():
    t0 = time.perf_counter()
    for i in range(0, wav.size, BLOCK):
        q.put(wav[i:i + BLOCK].copy())
        target = t0 + (i + BLOCK) / 16000.0
        while time.perf_counter() < target:
            time.sleep(0.005)


threading.Thread(target=feeder, daemon=True).start()

start = time.perf_counter()
last = ""
deadline = start + wav.size / 16000.0 + 3.0
while time.perf_counter() < deadline:
    cur = engine.caption()
    if cur != last:
        last = cur
    time.sleep(0.05)

engine.stop()
print("-" * 70)
print("finished lines:")
for line in engine.history:
    print("   *", line)
print(f"last inference: {engine.last_infer_ms:.0f} ms")
