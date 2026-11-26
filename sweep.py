"""Accuracy of the shipping settings, and what each knob costs when you move it.

Every case starts from the real defaults and changes one thing, so the output
says what that one knob does. (It used to compare settings from the first
version -- block_ms=100, step=0.22 -- which stopped telling you anything about
what actually runs once the defaults moved.)
"""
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

# The shipping configuration, mirroring captions.py.
DEFAULTS = dict(step=0.01, min_buffer=0.05, min_voiced=0.032,
                right_context=0.65, min_commit=1.0, vad_threshold=0.5)
BLOCK_MS = 10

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


def _norm(s):
    """Compare on words only.

    The model started emitting capitals and full stops partway through this
    project, so an exact string test against the lower-case truth below scores
    0/4 however perfectly it transcribes.
    """
    return " ".join(w.strip('.,!?;:"\'').casefold() for w in s.split()).strip()


def score(lines):
    return sum(1 for a, b in zip(TRUTH, lines) if _norm(a) == _norm(b))


cases = [
    ("defaults (what ships)",   True,  {}),
    ("cuda graphs off",         False, {}),
    ("step 0.03 (less GPU)",    True,  dict(step=0.03)),
    ("right_context 1.0",       True,  dict(right_context=1.0)),
    ("min_commit 0.5",          True,  dict(min_commit=0.5)),
    ("vad_threshold 0.7",       True,  dict(vad_threshold=0.7)),
]

for name, graphs, override in cases:
    asr.use_graphs = graphs and asr.device == "cuda"
    kw = dict(DEFAULTS, **override)
    lines = run(BLOCK_MS, **kw)
    print(f"\n{name:<26} graphs={graphs}  -> {score(lines)}/4 exact")
    for i, ln in enumerate(lines[:4]):
        mark = "  " if i < len(TRUTH) and ln == TRUTH[i] else "<-"
        print(f"   {mark} {ln}")
