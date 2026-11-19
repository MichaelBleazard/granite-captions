"""Can CUDA graphs cut the launch-bound forward pass? Measure before committing to it."""
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from asr_engine import GraniteCTC  # noqa: E402

asr = GraniteCTC()
rng = np.random.default_rng(0)


def timed(fn, n=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


print(f"{'window':>8} {'eager':>9} {'graph':>9} {'speedup':>9}")
for secs in (0.5, 1.0, 2.0, 3.0):
    wav = (rng.standard_normal(int(16000 * secs)) * 0.05).astype(np.float32)
    feats = asr._features(wav)
    static = {k: v.clone() for k, v in feats.items()}

    def eager():
        with torch.inference_mode():
            asr.model(**static).logits

    eager_ms = timed(eager)

    # capture a graph for this exact shape
    graph_ms = float("nan")
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                with torch.no_grad():
                    asr.model(**static).logits
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(g):
                out = asr.model(**static).logits

        def graphed():
            g.replay()

        graph_ms = timed(graphed)
        del g, out
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception as exc:
        print(f"  graph capture failed at {secs}s: {type(exc).__name__}: {exc}")

    sp = eager_ms / graph_ms if graph_ms == graph_ms else float("nan")
    print(f"{secs:7.1f}s {eager_ms:8.1f}ms {graph_ms:8.1f}ms {sp:8.2f}x")

print(f"\nVRAM peak: {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
