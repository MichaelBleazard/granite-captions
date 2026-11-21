"""Resampler checks. No model, no audio hardware, runs in well under a second.

_Decimator turns the 48 kHz the sound card gives us into the 16 kHz the model
wants, and it has to do that one small block at a time while keeping the filter
state across the joins. Get the phase arithmetic wrong by one and the audio is
quietly mangled -- captions get worse and nothing points at this file.
"""
import numpy as np

from audio_source import CAPTURE_RATE, DECIM, TARGET_RATE, _Decimator

rng = np.random.default_rng(7)
n = CAPTURE_RATE * 2
t = np.arange(n) / CAPTURE_RATE
sig = (0.6 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)

# 1. Splitting the input into blocks must not change the output by one sample.
#    This is the whole point of carrying `tail` and `phase` between calls.
whole = _Decimator()(sig.copy())

blocked_parts = []
d = _Decimator()
i = 0
while i < n:                       # deliberately uneven blocks
    size = int(rng.integers(160, 1200))
    blocked_parts.append(d(sig[i:i + size].copy()))
    i += size
blocked = np.concatenate(blocked_parts)

assert len(blocked) == len(whole), (len(blocked), len(whole))
assert np.array_equal(blocked, whole), np.abs(blocked - whole).max()

# 2. The output really is at the target rate.
assert abs(len(whole) - n / DECIM) <= 1, (len(whole), n / DECIM)

# 3. The 1 kHz tone is still a 1 kHz tone, not an alias of one.
spec = np.abs(np.fft.rfft(whole * np.hanning(len(whole))))
peak = np.fft.rfftfreq(len(whole), 1 / TARGET_RATE)[spec.argmax()]
assert abs(peak - 1000) < 10, peak

# 4. No step at the block joins. A 1 kHz sine at 16 kHz moves at most
#    amplitude * 2*sin(pi*f/fs) between neighbours; a phase slip blows past it.
limit = 0.6 * 2 * np.sin(np.pi * 1000 / TARGET_RATE) * 1.3
assert np.abs(np.diff(whole)).max() < limit, np.abs(np.diff(whole)).max()

# 5. A tone above the new Nyquist (8 kHz) must be filtered out, not folded back
#    down into the speech range as a phantom. 11 kHz would alias to 5 kHz.
#    Skip the first 60 samples: the filter starts with its state zeroed, so it
#    rings for 95 input samples (~2 ms, once per launch). That is the ring, not
#    aliasing -- measured at 0.12 there and 0.0001 after it settles.
high = (0.6 * np.sin(2 * np.pi * 11000 * t)).astype(np.float32)
out = _Decimator()(high)[60:]
assert np.abs(out).max() < 0.002, np.abs(out).max()

print("OK")
