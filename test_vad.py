"""Does the recogniser hallucinate on non-speech, and does VAD catch it?"""
import sys, time, wave
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from asr_engine import GraniteCTC

RATE = 16000
rng = np.random.default_rng(1)
t = np.arange(RATE * 4) / RATE

def music():
    """Chord progression with harmonics + a kick pulse: a YouTube intro proxy."""
    out = np.zeros_like(t)
    for i, root in enumerate((220.0, 261.6, 196.0, 174.6)):
        seg = (t >= i) & (t < i + 1)
        for h, amp in ((1, .5), (2, .25), (3, .12), (5, .06)):
            out[seg] += amp * np.sin(2 * np.pi * root * h * t[seg])
    kick = np.sin(2 * np.pi * 60 * t) * (np.exp(-((t % 0.5) * 12)))
    return ((out * 0.5 + kick * 0.4) * 0.6).astype(np.float32)

clips = {
    "music (chords+beat)": music(),
    "white noise":         (rng.standard_normal(t.size) * 0.05).astype(np.float32),
    "pure tone 440Hz":     (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32),
    "applause-ish":        (rng.standard_normal(t.size) * 0.15 *
                            (0.5 + 0.5 * np.sin(2 * np.pi * 7 * t))).astype(np.float32),
    "digital silence":     np.zeros(t.size, dtype=np.float32),
}
with wave.open(r"testdata\sample.wav", "rb") as w:
    d = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
clips["REAL SPEECH"] = (d.astype(np.float32) / 32768.0)[:RATE * 4]

asr = GraniteCTC()
from silero_vad import load_silero_vad, get_speech_timestamps
vad = load_silero_vad()
import torch

print(f"{'clip':<22}{'peak dB':>9}  {'VAD speech':>11}  recogniser output")
print("-" * 95)
for name, clip in clips.items():
    rms = float(np.sqrt(np.mean(clip.astype(np.float64) ** 2)))
    db = 20 * np.log10(max(rms, 1e-9))
    words = asr.transcribe_aligned(clip)
    txt = " ".join(w.text for w in words) or "(nothing)"
    ts = get_speech_timestamps(torch.from_numpy(clip), vad, sampling_rate=RATE)
    speech = sum(x["end"] - x["start"] for x in ts) / RATE
    print(f"{name:<22}{db:8.1f}  {speech:8.2f}s    {txt[:52]}")

# cost
chunk = torch.from_numpy(clips['music (chords+beat)'])
for _ in range(3):
    get_speech_timestamps(chunk, vad, sampling_rate=RATE)
t0 = time.perf_counter()
for _ in range(10):
    get_speech_timestamps(chunk, vad, sampling_rate=RATE)
print(f"\nVAD cost on a 4s clip: {(time.perf_counter()-t0)/10*1000:.1f} ms (CPU)")
