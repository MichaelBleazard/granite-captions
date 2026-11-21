"""System-audio (WASAPI loopback) and microphone capture, resampled to 16 kHz mono."""

from __future__ import annotations

import queue
import threading
import warnings

import numpy as np

from process_boost import boost_thread

warnings.filterwarnings("ignore", category=UserWarning, module="soundcard")

TARGET_RATE = 16000
CAPTURE_RATE = 48000          # WASAPI shared mode converts for us if the endpoint differs
DECIM = CAPTURE_RATE // TARGET_RATE


def _design_lowpass(num_taps: int = 96, cutoff: float = 0.45 / DECIM) -> np.ndarray:
    """Windowed-sinc low-pass, cutoff in cycles/sample of the *input* rate."""
    n = np.arange(num_taps) - (num_taps - 1) / 2.0
    taps = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(num_taps)
    return (taps / taps.sum()).astype(np.float32)


class _Decimator:
    """48 kHz -> 16 kHz polyphase decimation with state carried across blocks."""

    def __init__(self) -> None:
        self.taps = _design_lowpass()
        self.tail = np.zeros(len(self.taps) - 1, dtype=np.float32)
        self.phase = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate((self.tail, x))
        filtered = np.convolve(buf, self.taps, mode="valid")
        out = filtered[self.phase :: DECIM]
        consumed = len(filtered)
        self.phase = (self.phase - consumed) % DECIM
        self.tail = buf[len(buf) - (len(self.taps) - 1) :]
        return out.astype(np.float32)


def list_devices() -> str:
    import soundcard as sc

    lines = ["Output devices (use with --device for loopback capture):"]
    for s in sc.all_speakers():
        lines.append(f"  [out] {s.name}")
    lines.append("Input devices (use with --source mic --device ...):")
    for m in sc.all_microphones(include_loopback=False):
        lines.append(f"  [in ] {m.name}")
    return "\n".join(lines)


def _resolve(source: str, device: str | None):
    import soundcard as sc

    if source == "mic":
        if device:
            return sc.get_microphone(device, include_loopback=False)
        return sc.default_microphone()

    # Loopback: record what a speaker is playing.
    target = device or str(sc.default_speaker().name)
    loopbacks = sc.all_microphones(include_loopback=True)
    exact = [m for m in loopbacks if str(m.name) == target]
    if exact:
        return exact[0]
    partial = [m for m in loopbacks if target.lower() in str(m.name).lower()]
    if partial:
        return partial[0]
    return sc.get_microphone(target, include_loopback=True)


class AudioCapture(threading.Thread):
    """Pushes 16 kHz mono float32 blocks onto `self.q`."""

    def __init__(self, source: str = "system", device: str | None = None,
                 block_ms: int = 10, gain: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.source = source
        self.device = device
        self.block = int(CAPTURE_RATE * block_ms / 1000)
        self.gain = gain
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self.block_ms = block_ms
        self.dropped = 0
        self.error: BaseException | None = None
        self.device_name = "?"
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        boost_thread(pro_audio=True)
        try:
            mic = _resolve(self.source, self.device)
            self.device_name = str(mic.name)
            decim = _Decimator()
            # A recorder can only be entered once, so choose the channel count
            # first and open exactly one of them.
            try:
                rec_cm = mic.recorder(samplerate=CAPTURE_RATE, channels=2,
                                      blocksize=self.block)
                rec = rec_cm.__enter__()
            except Exception:
                # Mono-only or otherwise picky endpoint: let the device decide.
                rec_cm = mic.recorder(samplerate=CAPTURE_RATE, channels=None,
                                      blocksize=self.block)
                rec = rec_cm.__enter__()
            try:
                while not self._stop.is_set():
                    data = rec.record(numframes=self.block)
                    if data.ndim > 1:
                        data = data.mean(axis=1)
                    mono = decim(np.ascontiguousarray(data, dtype=np.float32))
                    if self.gain != 1.0:
                        mono = mono * self.gain
                    try:
                        self.q.put_nowait(mono)
                    except queue.Full:
                        # The recogniser is more than 2 s behind, so this block
                        # is lost and the words in it will never be captioned.
                        # Staying silent here makes a machine that cannot keep
                        # up look like a model that cannot transcribe, so count
                        # it and let the caller say so.
                        self.dropped += 1
            finally:
                rec_cm.__exit__(None, None, None)
        except BaseException as exc:  # surfaced by the caller
            self.error = exc
