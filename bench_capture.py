"""How far behind real time does audio actually reach us?

The latency benchmark feeds a wav straight into the queue, so it measures the
recogniser pipeline only. This measures the part that was missing: WASAPI
loopback capture. If `stream_time` (seconds of audio received) trails wall-clock
elapsed by a constant amount, that constant IS the capture delay.
"""
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from audio_source import AudioCapture  # noqa: E402

BLOCK_MS = int(sys.argv[1]) if len(sys.argv) > 1 else 10

cap = AudioCapture(source="system", block_ms=BLOCK_MS)
cap.start()
time.sleep(0.5)
if cap.error:
    print("capture failed:", cap.error)
    raise SystemExit(1)
print(f"device: {cap.device_name}   block={BLOCK_MS}ms")

# Drain whatever queued during startup, then start the clock cleanly.
while not cap.q.empty():
    cap.q.get()
t0 = time.perf_counter()
stream = 0.0
samples = []

while time.perf_counter() - t0 < 8.0:
    try:
        blk = cap.q.get(timeout=0.5)
    except Exception:
        continue
    stream += blk.size / 16000.0
    elapsed = time.perf_counter() - t0
    samples.append((elapsed, elapsed - stream, cap.q.qsize()))
cap.stop()

if not samples:
    print("no audio captured (is anything playing?)")
    raise SystemExit(1)

# Use the second half, once it has reached steady state.
tail = samples[len(samples) // 2:]
lag = sorted(x[1] for x in tail)
depth = [x[2] for x in tail]
print(f"\nblocks received: {len(samples)}  ({stream:.2f}s of audio in "
      f"{samples[-1][0]:.2f}s wall)")
print(f"capture lag (wall - audio received):")
print(f"   median {lag[len(lag)//2]*1000:6.1f} ms")
print(f"   p90    {lag[int(len(lag)*0.9)]*1000:6.1f} ms")
print(f"   min    {lag[0]*1000:6.1f} ms     max {lag[-1]*1000:6.1f} ms")
print(f"queue depth while running: median {int(np.median(depth))} blocks, "
      f"max {max(depth)}")
print("\n(this adds to the ~55 ms pipeline latency measured by bench_latency.py)")
