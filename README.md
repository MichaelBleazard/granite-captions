# Granite Live Captions

Local, offline live captions overlaid on top of games and apps, using
[`ibm-granite/granite-speech-5.0-470m-turboctc`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)
(470M conformer CTC, English, Apache-2.0) on your GPU.

Captions **system audio** by default — whatever is coming out of your speakers —
so it works on games, videos, Discord, streams, anything. No audio leaves the
machine.

## Requirements

- **Windows 10/11.** It captures desktop audio through WASAPI loopback and the
  overlay is Win32 (`SetWindowRgn`, `WS_EX_TRANSPARENT`), so it is Windows-only.
- **An NVIDIA GPU.** It runs on CPU with `--device-torch cpu`, but CUDA graphs
  are GPU-only and they are what make the forward pass ~4 ms instead of ~30 ms.
- **Python 3.14** (see Environment below for the CUDA pin that forces this).
- **AutoHotkey v2**, only for the Ctrl+Win+G launch hotkey. Everything works
  without it; you just start `captions.bat` yourself.

First run downloads ~900 MB of model weights. After that it is fully offline.

## Run it

**Ctrl+Win+G** toggles captions on and off, the same way Ctrl+Win+L toggles
Windows Live Captions. That hotkey is served by `granite-captions-hotkey.ahk`,
started from a shortcut in your Startup folder, so it works after a reboot
without anything heavy running (the AutoHotkey listener is a few MB; the model
only loads while captions are actually on).

Or launch it directly:

```bat
captions.bat
```

or, to keep a console around for errors:

```bat
captions-console.bat --debug
```

### Hotkeys (work while a game has focus)

| Keys | Action |
| --- | --- |
| `Ctrl+Win+G` | **start / stop** captions (works even when not running) |
| `Ctrl+Alt+C` | hide / show the panel (instant; model stays loaded) |
| `Ctrl+Alt+` arrows | nudge the panel 40 px (any direction, remembered) |
| `Ctrl+Alt+Q` | quit |

**Grab the panel and drag it anywhere, any time**, including onto another
monitor — the same way the Windows Live Captions panel moves. The position is
saved to `overlay_pos.json`. The trade-off: a panel you can always grab also
absorbs clicks that land on it, in games included, so park it somewhere you do
not click. `Ctrl+Alt+` arrows move it without reaching for the mouse.

### Useful flags

```bat
captions.bat --style chroma          :: outlined text, no background panel
captions.bat --width-pct 0.5         :: wider panel (default 0.35 of screen)
captions.bat --lines 5               :: more history lines (default 3)
captions.bat --font-size 20          :: bigger text
captions.bat --source mic            :: caption your own microphone instead
captions.bat --list-devices          :: see capturable devices
captions.bat --device "Headset Earphone (Zone Wired)"
captions.bat --right-context 0.4     :: lower = faster captions, more rewrites
captions.bat --transcript log.txt    :: save finished lines
captions.bat --no-overlay            :: print to console instead of overlaying
```

## How it works

The model is **not** a streaming model — it transcribes a whole clip at once.
To get live captions out of it:

1. `audio_source.py` captures the speaker output via WASAPI loopback
   (`soundcard`), downmixes to mono and decimates 48 kHz → 16 kHz through a
   windowed-sinc FIR with state carried across blocks (so there are no clicks at
   block boundaries).
2. `asr_engine.py` keeps a rolling window and re-runs the model on it a few
   times a second. Instead of `generate()`, it reads the raw CTC `logits`, does
   the greedy blank-collapse itself, and keeps the **frame index** of every
   token — which gives a timestamp per word (the encoder runs at 12.5 frames/s,
   i.e. 80 ms per frame).
3. Words whose end timestamp is older than `--right-context` are **committed**:
   they are far enough from the live edge that more audio will not change them,
   so they never flicker. Newer words are shown as a live tail that may still be
   rewritten. Once committed, the audio behind them is trimmed, so the window
   stays short and inference stays fast.
   Display and commitment are deliberately decoupled: inference runs on windows
   as short as `--min-buffer` (80 ms) so words appear fast, but nothing is frozen
   until the window reaches `--min-commit` (1 s). Freezing earlier bakes in a
   guess made from a fraction of a second of audio.
4. A **speech gate** (Silero VAD) runs incrementally over arriving audio in
   32 ms frames. It decides which parts of the stream are speech, and that drives
   three things: whether to run the recogniser at all, whether a word is real,
   and where lines break. Loudness cannot do this job -- music, applause and game
   SFX are loud, and greedy CTC turns them into stock phrases. It costs about
   0.1 ms per 10 ms block (~1% of one core). `--no-vad` falls back to the old
   energy test.

`overlay.py` mimics the Windows Live Captions panel: a dark rounded box with
left-aligned text and the last 3 lines scrolling, newest at the bottom. It
reflows the finished lines into **one continuous stream** before wrapping,
rather than giving each utterance its own line. The recogniser breaks lines on
silence, and silence falls mid-sentence, so a line per utterance fills the panel
with two-word orphans ("I wanted to do something." / "For you." / "So."). Those
breaks still drive the transcript and the audio trimming; they just no longer
drive the layout. It also collapses a word repeated across a break, keeping the
later copy: a drawled "guuuys" gets read as "guys. this", which rendered as
"this This is great." On the recording this was measured from, reflow plus
collapse took the panel from 6.9% word error to 3.4%. It is a
borderless, always-on-top Tk window carrying
`WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`, so it never takes focus or appears in the
taskbar, and re-asserts topmost every 1.5 s. `WS_EX_TRANSPARENT` is deliberately
*not* set, so the panel can be grabbed and dragged at any moment the way the
Windows one can; the cost is that it absorbs clicks landing on it. The rounded
corners come from `SetWindowRgn`, because Tk cannot draw an antialiased rounded
rectangle itself.

It deliberately has **no gear/close buttons** like the real panel. The hotkeys
do that job instead.

## Measured on one machine (RTX 4070 Ti, Windows 11)

These are numbers from a single desktop, not a benchmark suite. Your mileage
will differ, and they degrade sharply when a game is competing for the GPU
(a forward pass went from ~4 ms to ~35 ms with a title running).

| | |
| --- | --- |
| Inference per pass | **~6 ms** with CUDA graphs (~30 ms eager) |
| Realtime factor | ~1100x on an 8 s window |
| VRAM | **~1016 MiB** |
| Model load | ~7 s warm |
| **Lag behind the speaker** | **median 25 ms**, p90 156 ms |
| GPU cost while captioning | ~23% of the GPU (4% idle -> ~27%) |

The forward pass is launch-bound, not compute-bound — latency barely changed
between a 1 s and an 8 s window. Capturing it into a **CUDA graph** and
replaying cuts it from ~30 ms to ~4 ms, a 7-8x win. Graphs need static shapes,
so each window is zero-padded up to a 0.5 s bucket and one graph is captured per
bucket (`--no-cuda-graphs` disables this).

Tuning history, measured on `testdata/multi.wav`:

| Settings | median lag | p90 |
| --- | --- | --- |
| block 100 ms, step 0.22 s (first version) | 188 ms | 494 ms |
| block 10 ms, step 0.02 s, CUDA graphs | 55 ms | 224 ms |
| + tight VAD gate, step 0.01 s | **25 ms** | **156 ms** |

WASAPI loopback capture itself adds nothing measurable (median lag between
wall-clock and audio received: -5 ms, queue depth 0), so these numbers are the
whole path. Verify with `bench_capture.py`.

**Under game load.** With a game running (GPU 70-90%), a pass rises from ~6 ms
to ~18 ms. `process_boost.py` (on by default, `--no-boost` to skip) opts out of
EcoQoS, raises CPU priority, puts the capture thread in MMCSS "Pro Audio" and
sets a 1 ms timer. All of that is cheap and takes nothing from the foreground.

**It no longer raises GPU scheduling priority.** It used to, and that was a
mistake: on WDDM it put captions ahead of the game's frames, so every pass --
up to 100 a second at the old default -- preempted a frame. It bought a lag
improvement nobody needed (word-to-screen lag is already negative, meaning a
word is on screen before it finishes being spoken) and paid for it in stutter,
in exactly the situation captions are for.

**The speed/GPU trade.** `--step` sets the ceiling on recognition passes per
second: the 0.04 default allows 25, and 0.01 allows 100. Lower is not better --
at 0.04, measured median lag is **-70 ms** with all tracked words caught. Raise
it further (`0.08`) if a game still loses frames.

## Self-checks

Two of these need no model, no GPU and no sound card, and finish in under a
second — run them after any change:

```bat
.venv\Scripts\python test_decimate.py  :: 48->16 kHz resampler, block-split safe
.venv\Scripts\python test_dedupe.py    :: word dedupe (drawled vowels, repeats)
```

The rest need the real machine:

```bat
.venv\Scripts\python probe_model.py    :: decode correctness + latency benchmark
.venv\Scripts\python test_capture.py   :: plays speech, records it back via loopback
.venv\Scripts\python test_stream.py    :: replays a wav and shows captions evolving
.venv\Scripts\python test_overlay.py   :: overlay flags, dragging, caption layout
.venv\Scripts\python bench_latency.py  :: word-to-screen latency, and where it goes
.venv\Scripts\python bench_graph.py    :: CUDA graph speedup per window size
.venv\Scripts\python sweep.py          :: what each engine knob costs you
```

## Notes and limits

- **English only.** That is a property of this model.
- **Fullscreen-exclusive games will not show the overlay** — no normal window
  can draw over an exclusive-fullscreen swapchain. Use *Borderless* or
  *Windowed Fullscreen*, which is what most games default to anyway.
- Captions come from whatever is on the output device you are capturing. If you
  use multiple devices, pick one with `--device`.
- First run downloads ~1 GB of weights to `%USERPROFILE%\.cache\huggingface`.
  After that it is fully offline.

## Troubleshooting

**Captions never appear, but the app is running.** You are probably in
exclusive fullscreen. Switch the game to Borderless / Windowed Fullscreen.

**`Audio capture failed: Error 0x8889...`** Another app grabbed the endpoint in
exclusive mode, or the default output device changed. Run
`captions-console.bat --list-devices` and pass the one you want with
`--device "..."`.

**Captions lag behind or words get dropped.** Something else is saturating the
GPU. Raise `--step` (fewer passes) or run `--device-torch cpu` to check.

**`WARNING: dropping audio`.** The recogniser is more than 2 seconds behind, so
captured audio is being thrown away and those words will never appear. It is a
machine that cannot keep up, not a bad model. Almost always it means the model
landed on the **CPU** — check the `Model ready on ...` line says `cuda`. On a
machine with no NVIDIA GPU there is no fix beyond raising `--step` a long way
(try `0.3`); the design assumes a forward pass costs about 6 ms, not 300 ms.
Run `captions-console.bat` to see the warning at all; `captions.bat` has no
console.

**Nothing is transcribed although audio is playing.** The level may be below the
silence gate. Run `captions-console.bat --debug` to watch the window/silence
numbers, then lower the gate (e.g. `--silence-db -60`) or raise `--gain 2.0`.

**Words flicker/rewrite too much.** Raise `--right-context` (e.g. `0.9`). Lower
it for faster, twitchier captions.

**The first word of a sentence goes missing.** This is a capture artifact, not
the recogniser: when the audio device goes fully idle and then restarts, WASAPI
loopback glitches the first buffer (`data discontinuity in recording`). With
continuous audio -- a game, a video, a call -- the device never idles and the
problem does not occur. Offline replay of the same audio transcribes it
correctly.

**Captions appear when nobody is speaking.** Greedy CTC invents stock phrases
from non-speech audio. Measured on this machine, with no speech at all:

| input | recogniser says | VAD |
| --- | --- | --- |
| music (chords + beat) | "thank" | no speech |
| applause-ish noise | **"thank you"** | no speech |
| pure 440 Hz tone | "you" | no speech |
| white noise | "i" | no speech |

Every one of those is far louder than any energy threshold would reject, which
is why the speech gate exists. If something still slips through, raise
`--vad-threshold` (e.g. `0.7`). If speech is being *missed*, lower it (e.g.
`0.3`).

## Removing it

Delete `"%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Granite Captions Hotkey.lnk"`
to disable the Ctrl+Win+G hotkey, and delete this whole folder to remove the
rest. The model cache lives in `%USERPROFILE%\.cache\huggingface`.

## Environment

Python 3.14 venv in `.venv`. Note the CUDA pin: **cu128**, not cu129 — as of
writing, cu128 is the only PyTorch channel publishing cp314 (Python 3.14)
`torchaudio` wheels, and `transformers`' Granite Speech feature extractor
requires torchaudio.

```bat
py -3.14 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```
