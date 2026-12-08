"""Live captions over anything on screen, powered by Granite Speech 5.0 TurboCTC.

  python captions.py                    # caption system audio (games, video, calls)
  python captions.py --source mic       # caption your own microphone
  python captions.py --list-devices     # see what can be captured

Hotkeys (global):  Ctrl+Alt+C hide/show   Ctrl+Alt+Up/Down move   Ctrl+Alt+Q quit
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# pythonw.exe (used by captions.bat, so no console window appears) gives this
# process no stdout at all, and printing to None raises. Send output nowhere in
# that case; otherwise force UTF-8 so captions never hit a cp1252 encode error.
for _name in ("stdout", "stderr"):
    _stream = getattr(sys, _name)
    if _stream is None:
        setattr(sys, _name, open(os.devnull, "w", encoding="utf-8"))
    else:
        _stream.reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Local live captions (IBM Granite Speech 5.0 TurboCTC).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_argument_group("audio")
    src.add_argument("--source", choices=["system", "mic"], default="system",
                     help="capture desktop audio (loopback) or a microphone")
    src.add_argument("--device", default=None,
                     help="device name; defaults to the current default device")
    src.add_argument("--list-devices", action="store_true")
    src.add_argument("--gain", type=float, default=1.0,
                     help="multiply input level before recognition")

    look = p.add_argument_group("overlay")
    look.add_argument("--style", choices=["panel", "chroma"], default="panel",
                      help="panel = Windows Live Captions look; chroma = outlined text only")
    look.add_argument("--font-size", type=int, default=15)
    look.add_argument("--font", default="Segoe UI")
    look.add_argument("--opacity", type=float, default=1.0)
    look.add_argument("--width-pct", type=float, default=0.35)
    look.add_argument("--margin", type=int, default=10,
                      help="pixels above the bottom of the screen")
    look.add_argument("--lines", type=int, default=3,
                      help="lines of scrolling history shown")
    look.add_argument("--line-spacing", type=int, default=1,
                      help="extra pixels between lines")
    look.add_argument("--color", default="#FFFFFF")
    look.add_argument("--no-overlay", action="store_true",
                      help="print captions to the console instead")

    tune = p.add_argument_group("recognition")
    tune.add_argument("--step", type=float, default=0.04,
                      help="seconds between recognition passes; lower costs "
                           "more GPU and can stutter a game")
    tune.add_argument("--right-context", type=float, default=0.65,
                      help="lower = faster captions, higher = fewer rewrites")
    tune.add_argument("--min-buffer", type=float, default=0.05,
                      help="seconds of audio before the first recognition pass")
    tune.add_argument("--block-ms", type=int, default=10,
                      help="audio capture block size; lower = less input lag")
    tune.add_argument("--min-commit", type=float, default=1.0,
                      help="window seconds required before a word is frozen")
    tune.add_argument("--no-vad", action="store_true",
                      help="disable speech detection (energy only; hallucinates on music)")
    tune.add_argument("--vad-threshold", type=float, default=0.5,
                      help="speech probability required; raise to reject more non-speech")
    tune.add_argument("--silence-db", type=float, default=-50.0)
    tune.add_argument("--silence-hold", type=float, default=0.65)
    tune.add_argument("--device-torch", default="auto", choices=["auto", "cuda", "cpu"])
    tune.add_argument("--transcript", default=None,
                      help="append finished lines to this file")
    tune.add_argument("--allow-non-latin", action="store_true",
                      help="keep Greek/CJK/Arabic tokens (the model is English-only, so these are noise)")
    tune.add_argument("--no-cuda-graphs", action="store_true",
                      help="disable CUDA graph capture (slower; use if unstable)")
    tune.add_argument("--no-boost", action="store_true",
                      help="skip CPU/GPU priority boost and EcoQoS opt-out")
    tune.add_argument("--debug", action="store_true")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # `lines[-0:]` is the whole list in Python, not none of it, so --lines 0
    # would draw every caption ever into a panel sized for nothing, and a
    # negative value gives the window a negative height.
    if args.lines < 1:
        parser.error("--lines must be at least 1")
    if not 0.0 < args.width_pct <= 1.0:
        parser.error("--width-pct must be above 0 and at most 1")

    if args.list_devices:
        from audio_source import list_devices
        print(list_devices())
        return 0

    from audio_source import AudioCapture
    from asr_engine import GraniteCTC, StreamingASR

    if not args.no_boost:
        from process_boost import boost_process
        print("Priority boost: " + (", ".join(boost_process()) or "none applied"))

    print("Loading Granite Speech 5.0 TurboCTC (first run downloads ~1 GB)...")
    t0 = time.perf_counter()
    asr = GraniteCTC(device=args.device_torch,
                     cuda_graphs=not args.no_cuda_graphs,
                     english_only=not args.allow_non_latin)
    print(f"Model ready on {asr.device} in {time.perf_counter() - t0:.1f}s")
    print(asr.warmup())

    cap = AudioCapture(source=args.source, device=args.device, gain=args.gain,
                       block_ms=args.block_ms)
    cap.start()
    time.sleep(0.8)
    if cap.error:
        print(f"Audio capture failed: {cap.error}", file=sys.stderr)
        print("Try --list-devices, or --source mic.", file=sys.stderr)
        return 1
    print(f"Capturing: {cap.device_name}  ({args.source})")

    engine = StreamingASR(
        cap.q, asr,
        step=args.step, right_context=args.right_context,
        min_buffer=args.min_buffer, min_commit=args.min_commit,
        use_vad=not args.no_vad, vad_threshold=args.vad_threshold,
        silence_db=args.silence_db, silence_hold=args.silence_hold,
        debug=args.debug,
    )
    engine.start()

    transcript = open(args.transcript, "a", encoding="utf-8") if args.transcript else None
    written = 0

    def drain_transcript() -> None:
        nonlocal written
        if transcript is None:
            return
        new, written = engine.lines_since(written)
        if not new:
            return
        transcript.write("".join(line + "\n" for line in new))
        transcript.flush()

    warned = False

    def warn_if_dropping() -> None:
        """Say it out loud when audio is being thrown away.

        The queue holds 2 s. Past that, blocks are lost and their words never
        appear -- which looks exactly like a bad model instead of a machine
        that cannot keep up. Visible with captions-console.bat.
        """
        nonlocal warned
        if cap.dropped and not warned:
            warned = True
            print(f"WARNING: dropping audio ({cap.dropped} blocks). The "
                  f"recogniser is over 2 s behind, so words will be missing. "
                  f"Raise --step, or check it is not running on the CPU.",
                  file=sys.stderr)

    # 60 fps, not 120. Re-wrapping a full panel costs 0.41 ms on the Tk thread,
    # and at 8 ms that was ~5% of a core competing with dragging and the hotkey
    # pump. Measured word-appearance lag is -57 ms (the live tail shows a word
    # before it finishes being spoken), so 8 ms more is not perceptible.
    REDRAW_MS = 16

    if args.no_overlay:
        print("Captions (Ctrl+C to quit):")
        last = ""
        try:
            while True:
                text = engine.caption()
                if text != last:
                    last = text
                    print("\r" + text[-160:].ljust(160), end="", flush=True)
                drain_transcript()
                warn_if_dropping()
                time.sleep(0.08)
        except KeyboardInterrupt:
            print()
    else:
        from overlay import CaptionOverlay
        ov = CaptionOverlay(style=args.style, font_size=args.font_size,
                            opacity=args.opacity, width_pct=args.width_pct,
                            margin=args.margin, max_lines=args.lines,
                            fg=args.color, font_family=args.font,
                            line_spacing=args.line_spacing)
        print("Overlay running.  Ctrl+Alt+C hide/show, Ctrl+Alt+Q quit.")

        def recent_lines() -> list[str]:
            # The overlay reflows these into one stream, so hand it enough
            # finished lines to fill the panel even when they are a word or
            # two each; it keeps only the last `--lines` once wrapped.
            done = engine.history[-(args.lines * 4):]
            live = engine.caption()
            return done + [live] if live else done

        stopping = False

        def quit_now() -> None:
            nonlocal stopping
            stopping = True

        ov.on_quit = quit_now

        def tick() -> None:
            if stopping or cap.error:
                ov.close()
                return
            ov.render(recent_lines())
            drain_transcript()
            warn_if_dropping()
            ov.root.after(REDRAW_MS, tick)

        ov.root.after(REDRAW_MS, tick)
        try:
            ov.root.mainloop()
        except KeyboardInterrupt:
            ov.close()

    engine.stop()
    cap.stop()
    drain_transcript()
    if transcript:
        transcript.close()
    if cap.dropped:
        lost = cap.dropped * cap.block_ms / 1000.0
        print(f"Dropped {cap.dropped} audio blocks ({lost:.1f}s never "
              f"transcribed) because the recogniser could not keep up.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
