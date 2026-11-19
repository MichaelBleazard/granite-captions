"""Verify WASAPI loopback: play TTS through the speakers and record what comes out."""
import subprocess
import sys
import time
import wave

import numpy as np

from audio_source import AudioCapture, list_devices  # noqa: E402

print(list_devices())
print()

PS = (
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$s.Speak('The quick brown fox jumps over the lazy dog. "
    "Enemy spotted near the north bridge, moving to flank. "
    "Reloading now, cover me for five seconds.')"
)

cap = AudioCapture(source="system")
cap.start()
time.sleep(1.0)
if cap.error:
    print("CAPTURE ERROR:", repr(cap.error))
    raise SystemExit(1)
print("capturing from:", cap.device_name)

proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", PS])

blocks = []
t_end = time.time() + 14.0
while time.time() < t_end:
    try:
        blocks.append(cap.q.get(timeout=0.5))
    except Exception:
        pass
    if proc.poll() is not None and time.time() > t_end - 11.0:
        break
proc.wait()
# grab whatever is still queued
while not cap.q.empty():
    blocks.append(cap.q.get())
cap.stop()

if not blocks:
    print("NO AUDIO CAPTURED")
    raise SystemExit(1)

audio = np.concatenate(blocks)
print(f"captured {audio.size} samples = {audio.size / 16000:.2f}s at 16 kHz")
for i in range(0, audio.size - 16000, 16000):
    seg = audio[i:i + 16000]
    rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    db = 20 * np.log10(max(rms, 1e-9))
    bar = "#" * max(0, int((db + 70) / 2))
    print(f"  t={i // 16000:2d}s  {db:7.1f} dBFS  {bar}")

out = r"testdata\captured_loopback.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
print("wrote", out)
