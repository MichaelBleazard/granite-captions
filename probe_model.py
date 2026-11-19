"""Verify the real asr_engine decode path against a known utterance, and benchmark it."""
import os
import sys
import time
import wave

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from asr_engine import GraniteCTC  # noqa: E402


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2
        rate, ch = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data.astype(np.float32) / 32768.0, rate


base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata")
t0 = time.perf_counter()
asr = GraniteCTC()
print(f"model on {asr.device} in {time.perf_counter() - t0:.1f}s  blank={asr.blank_id}")
print("tokenizer:", type(asr.tokenizer).__name__)
print()

for name in ("sample.wav", "multi.wav"):
    wav, rate = read_wav(rf"{base}\{name}")
    assert rate == 16000, rate
    words = asr.transcribe_aligned(wav)
    print(f"--- {name}  ({wav.size / 16000:.2f}s) ---")
    print("text:", " ".join(w.text for w in words))
    print("times:", [(w.text, round(w.start, 2), round(w.end, 2)) for w in words[:8]])
    print()

wav, _ = read_wav(rf"{base}\sample.wav")
print("latency by window size (what the streamer actually runs):")
for secs in (1, 2, 3, 4, 6, 8):
    chunk = wav[: 16000 * secs]
    for _ in range(3):
        asr.transcribe_aligned(chunk)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        asr.transcribe_aligned(chunk)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / 10 * 1000
    print(f"  {secs}s window -> {ms:6.1f} ms   ({secs / (ms / 1000):5.1f}x realtime)")

print(f"\nVRAM allocated: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
