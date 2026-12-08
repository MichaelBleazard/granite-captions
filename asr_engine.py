"""Granite Speech 5.0 TurboCTC wrapped in a sliding-window streaming decoder.

The model itself is non-streaming, so we run it repeatedly over a growing audio
window and use the CTC frame alignment to decide which words are old enough to
be treated as final ("committed"). Committed words never change; the rest of the
window is shown as a live, still-mutable tail.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
import unicodedata
from dataclasses import dataclass

import numpy as np

from process_boost import boost_thread
from speech_gate import SpeechGate

MODEL_ID = "ibm-granite/granite-speech-5.0-470m-turboctc"
RATE = 16000

# Byte-level BPE uses U+0120; SentencePiece models use U+2581. Accept both so the
# word splitting keeps working if the tokenizer ever changes.
WORD_MARKERS = ("Ġ", "▁", " ")

# The model attaches punctuation and capitalisation to words, and both can change
# between passes as it sees more context ("now" -> "now,"). Word *identity* must
# therefore ignore them, or a word that gains a comma looks like a brand new word:
# the dedupe anchor stops matching and the word gets emitted twice ("now now,").
_PUNCT = ".,!?;:\"')]}’”"


def same_word(a: str, b: str) -> bool:
    return a.strip(_PUNCT).casefold() == b.strip(_PUNCT).casefold()


def _anchor_match(a: str, b: str) -> bool:
    """Looser identity, for matching the commit boundary only.

    Between passes the model also re-segments words ("enemy" comes back as "En"),
    so an exact match is not enough to recognise the word we already committed.
    """
    x, y = a.strip(_PUNCT).casefold(), b.strip(_PUNCT).casefold()
    if x == y:
        return True
    short, long_ = (x, y) if len(x) < len(y) else (y, x)
    return len(short) >= 2 and long_.startswith(short)

# CUDA-graph window bucketing: coarse enough to keep only a handful of graphs.
BUCKET_SEC = 1.0      # coarser buckets = fewer graphs = less VRAM held
MAX_GRAPH_SEC = 5.0
MAX_GRAPHS = 5

# Finished caption lines kept in memory. The display needs about a dozen and the
# transcript is drained 60 times a second, so this is far more than either can
# use -- it exists only so an all-day session does not grow without limit.
MAX_HISTORY = 1000


@dataclass
class Word:
    text: str
    start: float   # absolute stream seconds
    end: float


class GraniteCTC:
    """Thin wrapper that returns frame-aligned words instead of a bare string."""

    def __init__(self, model_id: str = MODEL_ID, device: str = "auto",
                 cuda_graphs: bool = True, english_only: bool = True) -> None:
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        if device == "cuda":
            # bfloat16 needs compute capability 8.0 (Ampere). Turing is 7.5 --
            # a GTX 1660 Ti is TU116, which has no tensor cores at all -- and
            # there bf16 is emulated and crawls. Those chips do have dedicated
            # fp16 units, so use fp16 instead. Identical size in VRAM, and the
            # decode is done in fp32 either way (`logits.float()` below).
            major = torch.cuda.get_device_capability(0)[0]
            self.dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            self.dtype = torch.float32

        # No trust_remote_code. granite_speech5_ctc is native to transformers
        # (the config has no auto_map), so the flag bought nothing -- it only
        # meant that if IBM ever added custom code to that repo it would run
        # here on the next download, unasked. This exact model id has already
        # changed under us once.
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForCTC.from_pretrained(
            model_id, dtype=self.dtype
        ).to(device).eval()

        cfg = self.model.config
        self.blank_id = getattr(cfg, "pad_token_id", 0) or 0
        self.tokenizer = self.processor.tokenizer

        # This model is launch-bound, not compute-bound: the forward costs ~31 ms
        # eager but ~4 ms replayed from a CUDA graph, almost regardless of window
        # length. Graphs need static shapes, so windows are zero-padded up to a
        # bucket boundary and one graph is captured per bucket.
        self.use_graphs = bool(cuda_graphs) and device == "cuda"
        self._graphs: dict = {}
        self.graph_status = "enabled" if self.use_graphs else "off (not requested or CPU)"

        # The model is English-only but its tokenizer is not: a third of the
        # 16384 tokens contain Greek, Arabic, Hangul or kana characters, and
        # greedy argmax on unclear audio lands on them ("マイ ael"). Work out
        # which ids those are once, then drop any word built from one.
        self._banned_ids: set[int] = set()
        self._ban_mask = None          # torch bool, for masking logits
        self._ban_np = None            # numpy bool, for the cheap CPU test
        if english_only:
            self._banned_ids = self._load_banned(model_id)
            if self._banned_ids:
                import numpy as _np
                idx = sorted(self._banned_ids)
                self._ban_np = _np.zeros(self.model.config.vocab_size, dtype=bool)
                self._ban_np[idx] = True
                self._ban_mask = torch.zeros(self.model.config.vocab_size,
                                             dtype=torch.bool, device=device)
                self._ban_mask[torch.tensor(idx, device=device)] = True

    def _scan_banned(self) -> set[int]:
        banned: set[int] = set()
        for i in range(self.tokenizer.vocab_size):
            piece = self.tokenizer.convert_ids_to_tokens([i])[0]
            for ch in piece.replace("Ġ", "").replace("▁", ""):
                if ch.isascii():
                    continue
                try:
                    if unicodedata.name(ch).startswith("LATIN"):
                        continue
                except ValueError:
                    pass
                banned.add(i)
                break
        return banned

    def _load_banned(self, model_id: str) -> set[int]:
        """Scanning 16k tokens costs ~4 s, so do it once and cache beside the code."""
        cache = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "nonlatin_tokens.json")
        # Fingerprint the tokenizer itself, not just how big it is. This exact
        # model id has already changed upstream once (it started emitting
        # punctuation). If an update keeps 16384 pieces but renumbers them, a
        # cache keyed on the size alone bans the wrong ids, and ordinary English
        # words begin vanishing from captions with no error anywhere.
        probe = "".join(self.tokenizer.convert_ids_to_tokens(
            list(range(0, self.tokenizer.vocab_size, 97))))
        fp = hashlib.sha256(probe.encode("utf-8", "replace")).hexdigest()[:16]
        key = f"{model_id}:{self.tokenizer.vocab_size}:{fp}"
        try:
            with open(cache, "r", encoding="utf-8") as fh:
                blob = json.load(fh)
            if blob.get("key") == key:
                return set(blob["ids"])
        except Exception:
            pass
        banned = self._scan_banned()
        try:
            with open(cache, "w", encoding="utf-8") as fh:
                json.dump({"key": key, "ids": sorted(banned)}, fh)
        except Exception:
            pass
        return banned

    def warmup(self) -> str:
        """Capture a graph up front so a failure is visible at startup."""
        import numpy as _np
        try:
            self.transcribe_aligned(_np.zeros(RATE, dtype=_np.float32))
        except Exception as exc:
            self.graph_status = f"warmup failed: {type(exc).__name__}: {exc}"[:160]
        free = used = 0
        try:
            free, total = self.torch.cuda.mem_get_info()
            used = total - free
        except Exception:
            pass
        return (f"cuda graphs: {self.graph_status} (captured={len(self._graphs)}) | "
                f"VRAM free {free/2**20:.0f} MiB of {(free+used)/2**20:.0f} MiB")

    def _pad_to_bucket(self, wav: np.ndarray) -> np.ndarray:
        if not self.use_graphs:
            return wav
        dur = wav.size / RATE
        if dur > MAX_GRAPH_SEC:
            return wav  # rare long window: run it eager rather than cache a graph
        target = int(np.ceil(dur / BUCKET_SEC) * BUCKET_SEC * RATE)
        if target <= wav.size:
            return wav
        return np.concatenate((wav, np.zeros(target - wav.size, dtype=np.float32)))

    def _forward(self, feats):
        """Replay a captured graph when one fits, else run eagerly."""
        torch = self.torch
        if not self.use_graphs:
            with torch.inference_mode():
                return self.model(**feats).logits

        key = tuple(feats["input_features"].shape)
        entry = self._graphs.get(key)
        if entry is None:
            if len(self._graphs) >= MAX_GRAPHS:
                with torch.inference_mode():
                    return self.model(**feats).logits
            try:
                entry = self._capture(feats)
                self._graphs[key] = entry
            except Exception as exc:
                # Capture can fail (usually VRAM pressure from a game); eager
                # still works, but at ~7x the cost, so say so loudly.
                self.use_graphs = False
                self.graph_status = f"disabled after capture failed: {type(exc).__name__}: {exc}"[:160]
                with torch.inference_mode():
                    return self.model(**feats).logits

        static, graph, out = entry
        for k, v in static.items():
            v.copy_(feats[k])
        graph.replay()
        return out

    def _capture(self, feats):
        torch = self.torch
        static = {k: v.clone() for k, v in feats.items()}
        # Warm up on a side stream first, as CUDA graph capture requires.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                with torch.no_grad():
                    self.model(**static).logits
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(graph):
                out = self.model(**static).logits
        return static, graph, out

    def _features(self, wav: np.ndarray):
        inputs = self.processor([wav], sampling_rate=RATE, return_tensors="pt")
        out = {}
        for k, v in dict(inputs).items():
            if hasattr(v, "to"):
                v = v.to(self.device)
                if v.dtype in (self.torch.float32, self.torch.float64):
                    v = v.to(self.dtype)
            out[k] = v
        return out

    @staticmethod
    def _collapse(ids: np.ndarray, blank: int) -> list[tuple[int, int]]:
        """CTC greedy collapse -> [(token_id, frame_index)]."""
        keep: list[tuple[int, int]] = []
        prev = -1
        for i, t in enumerate(ids):
            t = int(t)
            if t != blank and t != prev:
                keep.append((t, i))
            prev = t
        return keep

    def transcribe_aligned(self, wav: np.ndarray, offset: float = 0.0) -> list[Word]:
        """Greedy-decode wav, returning words timestamped from `offset`."""
        if wav.size < RATE // 20:
            return []
        real_sec = wav.size / RATE
        padded = self._pad_to_bucket(wav)
        logits = self._forward(self._features(padded))
        if logits.ndim == 3:
            logits = logits[0]
        ids = logits.float().argmax(-1).cpu().numpy()
        # Forcing an English token beats deleting the word, but masking every
        # pass means materialising a (frames x 16384) tensor for a token that
        # almost never wins. Check first, and only re-run argmax when one did.
        if self._ban_np is not None:
            bad = np.nonzero(self._ban_np[ids])[0]
            if bad.size:
                # Re-argmax ONLY the offending frames. Masking the whole
                # (frames x 16384) tensor costs ~400 ms under GPU contention,
                # and game audio is exactly where these tokens fire.
                idx = self.torch.as_tensor(bad, device=self.device,
                                           dtype=self.torch.long)
                rows = logits[idx].float()
                fixed = rows.masked_fill(self._ban_mask, float("-inf")).argmax(-1)
                ids = ids.copy()
                ids[bad] = fixed.cpu().numpy()

        n_frames = len(ids)
        if n_frames == 0:
            return []
        # Padding is appended, so frames still map linearly onto time.
        frame_sec = (padded.size / RATE) / n_frames

        pairs = self._collapse(ids, self.blank_id)
        if not pairs:
            return []
        pieces = self.tokenizer.convert_ids_to_tokens([p[0] for p in pairs])

        # This tokenizer is byte-level BPE (word marker U+0120), so pieces are not
        # directly printable; group them into words by the marker, then let the
        # tokenizer decode each group properly.
        groups: list[list] = []
        for (tid, frame), piece in zip(pairs, pieces):
            if not groups or piece.startswith(WORD_MARKERS):
                groups.append([[tid], frame, frame])
            else:
                groups[-1][0].append(tid)
                groups[-1][2] = frame

        words: list[Word] = []
        for gids, f0, f1 in groups:
            if self._banned_ids and any(g in self._banned_ids for g in gids):
                continue  # non-Latin token: the model cannot mean it
            text = self.tokenizer.decode(gids, skip_special_tokens=True).strip()
            if not text:
                continue
            start = offset + f0 * frame_sec
            if start - offset >= real_sec:
                continue  # inside the zero padding, not real audio
            words.append(Word(text, start, offset + (f1 + 1) * frame_sec))
        return words




class StreamingASR(threading.Thread):
    """Consumes 16 kHz mono blocks, publishes a live caption string."""

    def __init__(self, audio_q, asr: GraniteCTC, *,
                 step: float = 0.01, right_context: float = 0.65,
                 left_context: float = 2.5, max_window: float = 18.0,
                 silence_db: float = -50.0, silence_hold: float = 0.65,
                 min_buffer: float = 0.05, min_voiced: float = 0.032,
                 use_vad: bool = True, vad_threshold: float = 0.5,
                 min_commit: float = 1.0,
                 debug: bool = False) -> None:
        super().__init__(daemon=True)
        self.q = audio_q
        self.asr = asr
        self.step = step
        self.right_context = right_context
        self.left_context = left_context
        self.max_window = max_window
        self.silence_db = silence_db
        self.silence_hold = silence_hold
        self.min_buffer = min_buffer
        self.min_voiced = min_voiced
        self.min_commit = min_commit
        self.gate = SpeechGate(threshold=vad_threshold, enabled=use_vad,
                               silence_db=silence_db)
        self.debug = debug

        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0.0
        self.stream_time = 0.0
        self.commit_time = 0.0
        self.committed: list[str] = []
        # Finished lines, capped at MAX_HISTORY. `dropped_lines` counts what has
        # been trimmed off the front so the transcript's numbering survives it.
        self.history: list[str] = []
        self.dropped_lines = 0

        self._lock = threading.Lock()
        self._caption = ""
        self._stop = threading.Event()
        self.last_infer_ms = 0.0

        # Line breaks come from the speech gate as audio arrives, not from a
        # sample taken at inference time: a pause only slightly longer than
        # `silence_hold` can fall between two passes and be missed entirely.
        self._gap_armed = False
        self.pending_gap = False
        self.gap_cut = 0.0
        self._prev_fresh: list[tuple[str, float]] = []

    # ---- public ---------------------------------------------------------
    def caption(self) -> str:
        with self._lock:
            return self._caption

    def lines_since(self, n: int) -> tuple[list[str], int]:
        """Finished lines after the first `n` ever produced, and the new total.

        Both are read under the lock that trims `history`, so a trim landing
        between them cannot make the caller skip or repeat a line.
        """
        with self._lock:
            start = max(0, n - self.dropped_lines)
            return self.history[start:], self.dropped_lines + len(self.history)

    def stop(self) -> None:
        self._stop.set()

    def _publish(self, tail: list[str]) -> None:
        line = " ".join(self.committed + tail).strip()
        with self._lock:
            self._caption = line

    # ---- internals ------------------------------------------------------
    def _analysed_upto(self) -> float:
        """Stream time the gate has actually classified (it lags by <32 ms)."""
        return min(self.stream_time, self.gate.frames_ready())

    def _trailing_silence(self) -> float:
        return self.gate.trailing_silence(self._analysed_upto())

    def _update_gap(self) -> None:
        """Arm a line break once there has been `silence_hold` of non-speech."""
        sil = self._trailing_silence()
        if sil >= self.silence_hold:
            if not self._gap_armed:
                self._gap_armed = True
                self.pending_gap = True
                self.gap_cut = self._analysed_upto() - sil
        else:
            self._gap_armed = False

    def _voiced_seconds(self) -> float:
        """Seconds of speech in the window that has not been captioned yet.

        Measured from the last line break, not from the start of the buffer:
        the audio behind the break is deliberately retained as left context and
        must not read as something new to transcribe.
        """
        return self.gate.speech_seconds(max(self.buf_start, self.commit_time),
                                        self.stream_time)

    def _voiced(self, w: Word) -> bool:
        """True when real speech sits under this word.

        Energy alone cannot do this: music, applause and game SFX are loud, and
        greedy CTC turns them into stock phrases ("thank you"). The gate answers
        the question that actually matters - was anyone talking here?

        The gate classifies in 32 ms frames, so the newest audio is briefly
        unclassified. Rejecting words there would add a frame of lag to every
        word at the live edge, so they are allowed through provisionally; they
        sit in the rewritable tail and are re-checked once the gate catches up.
        """
        if self.gate.any_speech(w.start - 0.12, w.end + 0.12):
            return True
        ready = self.gate.frames_ready()
        if w.end <= ready:
            return False
        # Unclassified edge audio is only given the benefit of the doubt while an
        # utterance is actually in progress. Without this, every pass during
        # music has words at the edge and they leak through.
        return self.gate.any_speech(ready - 0.30, ready)

    def _new_words(self, words: list[Word]) -> list[Word]:
        """Drop words we have already committed.

        The window still contains committed audio (kept as left context), so the
        model re-transcribes those words every pass. Their frame alignment drifts
        by a few frames between passes, so filtering on timestamps alone lets a
        word sneak back in and get emitted twice. Anchor on the text of the last
        committed word instead, and only fall back to time when no anchor matches.
        """
        if not self.committed:
            if self.buf_start >= self.commit_time:
                return words        # nothing behind the mark: stream start
            # The window still holds the audio from before the last line break,
            # kept as left context. Those words are already on screen, so emit
            # only what starts after the break.
            return [w for w in words if w.start >= self.commit_time - 0.04]
        anchor = self.committed[-1]
        prev = self.committed[-2] if len(self.committed) > 1 else None
        best, best_score = None, -1
        for i, w in enumerate(words):
            if abs(w.end - self.commit_time) > 0.60 or not _anchor_match(w.text, anchor):
                continue
            # Prefer a candidate whose predecessor also matches: disambiguates
            # genuinely repeated words ("the ... the").
            score = 1 + (1 if prev and i > 0 and same_word(words[i - 1].text, prev) else 0)
            if score >= best_score:
                best, best_score = i, score
        if best is not None:
            out = words[best + 1:]
            # A drawled vowel comes back as its own token just after the word it
            # belongs to: "So" commits, then "o" spanning the rest of the drawl
            # ("So o."). That is a re-reading of the same sound, not a new word.
            # Matching on text alone would also eat a genuine "he" after "the",
            # so require the held duration that gives a drawl away -- measured
            # at 1.6 s here, against 80 ms for a real word that short.
            while out:
                frag = out[0].text.strip(_PUNCT).casefold()
                if (len(frag) <= 2 and out[0].end - out[0].start >= 0.5
                        and anchor.strip(_PUNCT).casefold().endswith(frag)):
                    out = out[1:]
                else:
                    break
            return out
        if self.debug:
            print(f"   !! ANCHOR MISS anchor={anchor!r} commit_t={self.commit_time:.2f} "
                  f"cands=" + str([(w.text, round(w.start, 2), round(w.end, 2))
                                   for w in words][-6:]), flush=True)
        return [w for w in words if w.start >= self.commit_time + 0.04]


    def _finalize(self, tail: list[str], cutoff: float) -> None:
        """End the current line at `cutoff` and drop the audio behind it."""
        text = " ".join(self.committed + tail).strip()
        if text:
            with self._lock:
                self.history.append(text)
                if len(self.history) > MAX_HISTORY:
                    drop = len(self.history) - MAX_HISTORY
                    del self.history[:drop]
                    self.dropped_lines += drop
        self.committed = []
        self._prev_fresh = []
        self.commit_time = cutoff
        # Keep `left_context` of audio from *before* the break. Cutting at the
        # gap leaves the next utterance to be read cold, and the model then
        # restarts the sentence: "...getting different dampers than if you"
        # came out as "different." / "Dampers." / "Then if you". Measured on
        # that clip -- 0 s of context gives "Dampers than", 2.5 s gives
        # "getting different dampers than", matching the offline transcript.
        #
        # This audio has already been shown, so two things keep it from being
        # transcribed a second time: `commit_time` marks the break, _new_words
        # emits nothing that starts before it, and _voiced_seconds only counts
        # speech after it. Both are needed -- without them the retained speech
        # comes back as a phantom line, which is why this used to trim to the
        # gap and why "take" once became "t".
        drop = int((max(0.0, cutoff + 0.08 - self.left_context)
                    - self.buf_start) * RATE)
        if drop > 0:
            self.buf = self.buf[drop:]
            self.buf_start += drop / RATE
        self._publish([])

    def run(self) -> None:
        boost_thread()
        next_run = 0.0
        dirty = False
        while not self._stop.is_set():
            try:
                block = self.q.get(timeout=0.2)
            except queue.Empty:
                block = None
            if block is not None:
                chunks = [block]
                while True:
                    try:
                        chunks.append(self.q.get_nowait())
                    except queue.Empty:
                        break
                new = np.concatenate(chunks)
                self.buf = np.concatenate((self.buf, new))
                self.stream_time += new.size / RATE
                self.gate.push(new)
                self._update_gap()
                dirty = True

            now = time.monotonic()
            if not dirty or now < next_run or self.buf.size < int(RATE * self.min_buffer):
                continue
            next_run = now + self.step
            dirty = False  # re-running on unchanged audio only invents words

            sil = self._trailing_silence()
            buf_sec = self.buf.size / RATE

            # Not enough actual speech in the window to say anything. This also
            # catches the sliver of a word left over after a line is finalized,
            # which CTC will otherwise expand into a whole stock phrase.
            if self._voiced_seconds() < self.min_voiced and not self.committed:
                if sil > self.silence_hold * 3:
                    # Long pause: the next utterance really is a fresh start, so
                    # let the context go rather than grow the window through the
                    # whole silence (past 5 s it stops fitting a CUDA graph).
                    keep_from = self.stream_time - 0.2
                else:
                    keep_from = max(0.0, self.commit_time - self.left_context)
                drop = int((keep_from - self.buf_start) * RATE)
                if drop > 0:
                    self.buf = self.buf[drop:]
                    self.buf_start += drop / RATE
                self._publish([])
                continue

            t0 = time.perf_counter()
            words = self.asr.transcribe_aligned(self.buf, offset=self.buf_start)
            self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
            words = [w for w in words if self._voiced(w)]

            fresh = self._new_words(words)

            if self.pending_gap:
                self.pending_gap = False
                cut = max(self.gap_cut, self.commit_time)
                line = [w.text for w in fresh if w.start < cut]
                if self.committed or line:
                    if self.debug:
                        print(f"[final {self.last_infer_ms:.0f}ms] "
                              + " ".join(self.committed + line))
                    self._finalize(line, cut)
                    continue

            cut = self.stream_time - self.right_context
            force = buf_sec > self.max_window  # runaway speech: stop waiting
            if force:
                cut = self.stream_time

            # Age alone is not enough to freeze a word. While a long word is still
            # being spoken the model may emit a short guess ("we" for "reloading")
            # whose timestamp is already older than right_context. Require the word
            # to also survive two consecutive passes unchanged before committing.
            # Display and commitment are deliberately decoupled. Inference runs
            # on very short windows so words appear fast, but freezing a word
            # that early bakes in a guess made from a fraction of a second of
            # audio. Until the window is `min_commit` long, everything stays in
            # the rewritable tail.
            can_commit = force or buf_sec >= self.min_commit
            prev = self._prev_fresh
            stable: list[Word] = []
            tail: list[str] = []
            for i, w in enumerate(fresh):
                # Matching text is not enough. The same word can be re-placed up
                # to several hundred ms later once the model sees more audio, and
                # committing it mid-drift strands a copy at the old position
                # ("Reloading now now,"). Require the alignment to have settled.
                agreed = force or (
                    i < len(prev)
                    and same_word(prev[i][0], w.text)
                    and abs(prev[i][1] - w.end) <= 0.15
                )
                if can_commit and not tail and agreed and w.end <= cut:
                    stable.append(w)
                else:
                    tail.append(w.text)
            self._prev_fresh = [(w.text, w.end) for w in fresh[len(stable):]]

            if stable:
                self.committed.extend(w.text for w in stable)
                self.commit_time = stable[-1].end
                drop_before = max(0.0, self.commit_time - self.left_context)
                drop = int((drop_before - self.buf_start) * RATE)
                if drop > 0:
                    self.buf = self.buf[drop:]
                    self.buf_start += drop / RATE

            if len(self.committed) > 60:  # never let one line grow forever
                self._finalize(tail, self.stream_time)
                continue

            self._publish(tail)
            if self.debug:
                print(f"[{self.last_infer_ms:5.0f}ms win={buf_sec:4.1f}s "
                      f"sil={sil:.2f}] {self.caption()}")
