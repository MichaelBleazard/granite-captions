"""Streaming voice-activity detection.

Loudness cannot tell speech from music, applause or noise, and greedy CTC will
confidently turn any of those into a stock phrase ("thank you" is the classic).
Silero VAD is trained for exactly that distinction, so it decides which parts of
the stream are speech and everything else is ignored.

It runs incrementally over arriving audio in 32 ms frames, which costs a fraction
of a millisecond per frame, rather than re-scanning the window on every pass.
"""

from __future__ import annotations

import numpy as np

RATE = 16000
FRAME = 512                 # silero v5+ requires exactly this at 16 kHz
FRAME_SEC = FRAME / RATE    # 32 ms

# Nothing ever asks about audio older than the recognition window (18 s at the
# very most) plus a trailing-silence walk. Keeping a flag per frame since
# startup grows without limit -- 112,500 an hour, and captions get left running
# all day -- so keep two minutes, which is still many times what is queried.
KEEP_FRAMES = int(120 / FRAME_SEC)


class SpeechGate:
    """Tracks which 32 ms frames of the stream contain speech."""

    def __init__(self, threshold: float = 0.5, enabled: bool = True,
                 silence_db: float = -50.0) -> None:
        self.threshold = threshold
        self.enabled = enabled
        self.silence_db = silence_db
        self.model = None
        self.torch = None
        self._rest = np.zeros(0, dtype=np.float32)
        self._flags: list[bool] = []   # one per 32 ms frame, oldest kept first
        self._base = 0                 # frames already dropped off the front
        self.error: str | None = None
        if enabled:
            try:
                import torch
                from silero_vad import load_silero_vad

                self.torch = torch
                self.model = load_silero_vad()
                self.model.eval()
            except Exception as exc:   # fall back to the old energy gate
                self.error = f"{type(exc).__name__}: {exc}"
                self.enabled = False

    def push(self, new: np.ndarray) -> None:
        """Feed newly arrived audio; blocks may be any length."""
        buf = np.concatenate((self._rest, new)) if self._rest.size else new
        n = buf.size // FRAME
        if n == 0:
            self._rest = buf
            return
        frames = buf[: n * FRAME].reshape(n, FRAME)
        self._rest = buf[n * FRAME:]
        if self.model is None:
            # Energy fallback: same per-frame flags, just a much weaker test.
            f = frames.astype(np.float64)
            db = 10.0 * np.log10(np.maximum(np.mean(f * f, axis=1), 1e-18))
            self._flags.extend(bool(x) for x in (db > self.silence_db))
        else:
            torch = self.torch
            with torch.no_grad():
                for i in range(n):
                    prob = self.model(torch.from_numpy(frames[i].copy()), RATE).item()
                    self._flags.append(prob >= self.threshold)
        if len(self._flags) > KEEP_FRAMES:
            drop = len(self._flags) - KEEP_FRAMES
            del self._flags[:drop]
            self._base += drop

    # ---- queries, all in absolute stream seconds -------------------------
    def _slice(self, t0: float, t1: float) -> list[bool]:
        if not self._flags:
            return []
        i0 = max(0, int(t0 / FRAME_SEC) - self._base)
        i1 = min(len(self._flags), int(np.ceil(t1 / FRAME_SEC)) - self._base)
        return self._flags[i0:i1] if i1 > i0 else []

    def speech_seconds(self, t0: float, t1: float) -> float:
        return sum(self._slice(t0, t1)) * FRAME_SEC

    def any_speech(self, t0: float, t1: float) -> bool:
        return any(self._slice(t0, t1))

    def trailing_silence(self, upto: float) -> float:
        """Seconds of non-speech ending at `upto`, capped by what is retained."""
        if not self._flags:
            return 0.0
        i = min(len(self._flags), int(upto / FRAME_SEC) - self._base)
        quiet = 0
        while i - 1 >= 0 and not self._flags[i - 1]:
            quiet += 1
            i -= 1
        return quiet * FRAME_SEC

    def frames_ready(self) -> float:
        """Stream seconds that have been analysed so far."""
        return (self._base + len(self._flags)) * FRAME_SEC


if __name__ == "__main__":
    import time
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    g = SpeechGate()
    print("enabled:", g.enabled, "err:", g.error)
    block = np.zeros(160, dtype=np.float32)  # a 10 ms capture block
    g.push(np.zeros(RATE, dtype=np.float32))
    t = time.perf_counter()
    for _ in range(100):
        g.push(block)
    dt = (time.perf_counter() - t) / 100 * 1000
    print(f"cost per 10 ms block: {dt:.3f} ms  "
          f"(~{dt * 100:.1f} ms per second of audio)")
