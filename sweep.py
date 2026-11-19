"""Isolate which change costs the first word of an utterance."""
import queue
import sys
import threading
import time
import wave

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from asr_engine import GraniteCTC, StreamingASR  # noqa: E402

with wave.open(r"testdata\multi.wav", "rb") as w:
    d = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
wav = d.astype(np.float32) / 32768.0

TRUTH = ["you should tell it to do this", "take a screenshot of it",
         "enemy spotted near the north bridge", "reloading now cover me"]

asr = GraniteCTC()


def run(block_ms, **kw):
    q: queue.Queue = queue.Queue()
    eng = StreamingASR(q, asr, **kw)
    eng.start()
    blk = int(16000 * block_ms / 1000)

    def feed():
        t0 = time.perf_counter()
        for i in range(0, wav.size, blk):
            q.put(wav[i:i + blk].copy())
            tgt = t0 + (i + blk) / 16000.0
            while time.perf_counter() < tgt:
                time.sleep(0.001)

    th = threading.Thread(target=feed, daemon=True)
    th.start()
    th.join()
    time.sleep(1.5)
    eng.stop()
    return list(eng.history)


def score(lines):
    ok = sum(1 for a, b in zip(TRUTH, lines) if a == b)
    return ok, len(lines)


cases = [
    ("OLD gates, graphs ON",  True,  dict(block_ms=100, step=0.22, min_buffer=0.35, min_voiced=0.2)),
    ("NEW gates, graphs ON",  True,  dict(block_ms=20,  step=0.08, min_buffer=0.15, min_voiced=0.08)),
    ("NEW gates, graphs OFF", False, dict(block_ms=20,  step=0.08, min_buffer=0.15, min_voiced=0.08)),
    ("NEW gates + minbuf .35", True, dict(block_ms=20,  step=0.08, min_buffer=0.35, min_voiced=0.08)),
    ("NEW gates + minvoiced .2", True, dict(block_ms=20, step=0.08, min_buffer=0.15, min_voiced=0.2)),
    ("NEW gates + step .22",  True,  dict(block_ms=20,  step=0.22, min_buffer=0.15, min_voiced=0.08)),
]

for name, graphs, kw in cases:
    asr.use_graphs = graphs and asr.device == "cuda"
    block_ms = kw.pop("block_ms")
    lines = run(block_ms, **kw)
    ok, n = score(lines)
    print(f"\n{name:<26} graphs={graphs}  -> {ok}/4 exact")
    for i, ln in enumerate(lines[:4]):
        mark = "  " if i < len(TRUTH) and ln == TRUTH[i] else "<-"
        print(f"   {mark} {ln}")
