"""Always-on-top, draggable caption overlay for Windows.

Styled after the Windows Live Captions panel: a dark rounded box with
left-aligned text and a few lines of scrolling history, newest at the bottom.

Drag it anywhere with the mouse, including onto another monitor, the way the
Windows panel does. The position is remembered. Being grabbable at all times
means it also swallows clicks that land on it, in games included -- that is
the trade for matching Live Captions' feel.

Styles:
  panel  - the Live Captions look (default)
  chroma - outlined text floating directly on the game, no background
"""

from __future__ import annotations

import ctypes
import json
import os
import tkinter as tk
import tkinter.font as tkfont
from ctypes import wintypes

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
user32.GetAncestor.restype = wintypes.HWND
user32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
# Declaring these matters. Without argtypes ctypes passes the handles as 32-bit
# ints, the x64 ABI reads hWndInsertAfter as a garbage pointer, and SetWindowPos
# fails and returns 0 -- silently, since nothing checks the return.
user32.SetWindowPos.restype = wintypes.BOOL
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_uint]

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080

HWND_TOPMOST = wintypes.HWND(-1)
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010
SW_SHOWNOACTIVATE = 4
GA_ROOT = 2

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001

HK_TOGGLE, HK_QUIT, HK_UP, HK_DOWN, HK_LEFT, HK_RIGHT = 1, 2, 3, 4, 5, 6
NUDGE = 40

# Virtual-desktop metrics, so the panel can be dragged onto any monitor.
SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN = 76, 77
SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN = 78, 79

CORNER_RADIUS = 14

# Local copy rather than importing from asr_engine: that module pulls in torch,
# and the overlay must stay startable (and testable) without it.
_PUNCT = ".,!?;:\"')]}’”"


def _same_word(a: str, b: str) -> bool:
    return a.strip(_PUNCT).casefold() == b.strip(_PUNCT).casefold()

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "overlay_pos.json")

if hasattr(user32, "SetWindowLongPtrW"):
    _set_long = user32.SetWindowLongPtrW
    _get_long = user32.GetWindowLongPtrW
    _set_long.restype = ctypes.c_longlong
    _get_long.restype = ctypes.c_longlong
    _set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_longlong]
    _get_long.argtypes = [wintypes.HWND, ctypes.c_int]
else:  # 32-bit Python
    _set_long, _get_long = user32.SetWindowLongW, user32.GetWindowLongW


class CaptionOverlay:
    def __init__(self, *, style: str = "panel", font_size: int = 15,
                 opacity: float = 1.0, width_pct: float = 0.35,
                 margin: int = 90, max_lines: int = 3,
                 fg: str = "#FFFFFF", bg: str = "#2B2B2B",
                 font_family: str = "Segoe UI",
                 line_spacing: int = 1) -> None:
        self.style = style
        self.max_lines = max_lines
        self.fg = fg
        self.bg = bg
        self.visible = True
        self.on_quit = None
        self._drag: tuple[int, int] | None = None

        self.root = tk.Tk()
        self.root.withdraw()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)

        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.width = int(sw * width_pct)
        self.font = tkfont.Font(family=font_family, size=font_size)
        self.line_h = self.font.metrics("linespace") + line_spacing
        self.pad_x = 24
        self.pad_y = 18
        self.height = self.max_lines * self.line_h + self.pad_y * 2

        self.vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        self.vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        self.vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
        self.vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)

        self.x, self.y = self._load_pos((sw - self.width) // 2,
                                        sh - self.height - margin)

        chroma = "#FF00FE"  # a colour no caption will ever use
        self.canvas_bg = chroma if style == "chroma" else bg
        self.canvas = tk.Canvas(self.root, width=self.width, height=self.height,
                                highlightthickness=0, bd=0, bg=self.canvas_bg)
        self.canvas.pack()
        self.canvas.configure(cursor="fleur")   # it can be grabbed; show that
        self.canvas.bind("<Button-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag_to)
        self.canvas.bind("<ButtonRelease-1>", self._release)

        self.root.attributes("-alpha", 1.0 if style == "chroma" else opacity)
        if style == "chroma":
            self.root.attributes("-transparentcolor", chroma)

        self._place()
        self.root.deiconify()
        self.root.update_idletasks()
        user32.ShowWindow(self._hwnd(), SW_SHOWNOACTIVATE)
        self._apply_styles()
        self._round_corners()
        self._register_hotkeys()
        self.root.after(60, self._pump)
        self.root.after(1500, self._keep_on_top)
        self._last: tuple = ()
        self.render([])

    # ---- window plumbing -------------------------------------------------
    def _hwnd(self) -> int:
        """The real top-level window.

        Tk (9.x especially) puts the widget HWND returned by winfo_id() inside a
        wrapper window. Ex-styles, ShowWindow and SetWindowPos must be applied to
        the outermost ancestor or they silently affect a clipped child instead.
        """
        return user32.GetAncestor(self.root.winfo_id(), GA_ROOT) or self.root.winfo_id()

    def _clamp(self) -> None:
        self.x = max(self.vx, min(self.vx + self.vw - self.width, self.x))
        self.y = max(self.vy, min(self.vy + self.vh - self.height, self.y))

    def _place(self) -> None:
        """Move the window.

        root.geometry() rather than SetWindowPos: measured at 0.001 ms against
        0.674 ms, because Tk only queues the request and coalesces the repaint
        into its event loop, whereas SetWindowPos repaints the layered window
        synchronously on every call. Fine for one nudge, 670x too expensive at
        mouse-motion rates.
        """
        self._clamp()
        self.root.geometry(f"{self.width}x{self.height}+{self.x}+{self.y}")

    def _round_corners(self) -> None:
        """Clip the window to a rounded rectangle, the way the Windows panel is.

        Tk cannot draw an antialiased rounded rectangle, so let the window
        manager do the clipping instead. The region is owned by the window after
        SetWindowRgn, so it must not be deleted here.
        """
        if self.style == "chroma":
            return
        rgn = gdi32.CreateRoundRectRgn(0, 0, self.width + 1, self.height + 1,
                                       CORNER_RADIUS * 2, CORNER_RADIUS * 2)
        user32.SetWindowRgn(self._hwnd(), rgn, True)

    def _apply_styles(self) -> None:
        """Re-assert the ex-styles.

        Tk rewrites the ex-style whenever it touches window attributes, so this
        runs periodically rather than being assumed to stick. WS_EX_TRANSPARENT
        is deliberately cleared: the panel is grabbable at all times, like the
        Windows one, so the mouse must not pass through it.
        """
        hwnd = self._hwnd()
        style = _get_long(hwnd, GWL_EXSTYLE)
        style |= WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        style &= ~WS_EX_TRANSPARENT
        _set_long(hwnd, GWL_EXSTYLE, style)

    def _keep_on_top(self) -> None:
        hwnd = self._hwnd()
        # Not mid-drag: rewriting EXSTYLE repaints the layered window, which
        # shows up as a hitch in the drag once every 1.5 s.
        if self.visible and not self._drag:
            # A parent launched minimized (or a fullscreen app) can leave the
            # window hidden; show it without stealing focus.
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
            self._apply_styles()
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        self.root.after(1500, self._keep_on_top)

    # ---- moving ----------------------------------------------------------
    def _press(self, event) -> None:
        self._drag = (event.x_root - self.x, event.y_root - self.y)

    def _drag_to(self, event) -> None:
        if self._drag:
            self.x = event.x_root - self._drag[0]
            self.y = event.y_root - self._drag[1]
            self._place()

    def _release(self, _event) -> None:
        if self._drag:
            self._drag = None
            self._save_pos()
            # No forced redraw: render() bailed out before updating _last, so
            # the next call from the caption loop repaints if anything changed.

    def nudge(self, dx: int, dy: int) -> None:
        self.x += dx
        self.y += dy
        self._place()
        self._save_pos()

    # ---- hotkeys ---------------------------------------------------------
    def _register_hotkeys(self) -> None:
        mods = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
        for hk, vk in ((HK_TOGGLE, 0x43), (HK_QUIT, 0x51),
                       (HK_UP, 0x26), (HK_DOWN, 0x28),
                       (HK_LEFT, 0x25), (HK_RIGHT, 0x27)):
            user32.RegisterHotKey(None, hk, mods, vk)

    def _pump(self) -> None:
        msg = wintypes.MSG()
        while user32.PeekMessageW(ctypes.byref(msg), None,
                                  WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
            hk = msg.wParam
            if hk == HK_TOGGLE:
                self.toggle()
            elif hk == HK_QUIT:
                if self.on_quit:
                    self.on_quit()
                self.close()
                return
            elif hk == HK_UP:
                self.nudge(0, -NUDGE)
            elif hk == HK_DOWN:
                self.nudge(0, NUDGE)
            elif hk == HK_LEFT:
                self.nudge(-NUDGE, 0)
            elif hk == HK_RIGHT:
                self.nudge(NUDGE, 0)
        self.root.after(60, self._pump)

    def toggle(self) -> None:
        self.visible = not self.visible
        if self.visible:
            self.root.deiconify()
            self._apply_styles()
            self._round_corners()
        else:
            self.root.withdraw()

    # ---- persistence -----------------------------------------------------
    def _load_pos(self, dx: int, dy: int) -> tuple[int, int]:
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            return int(saved["x"]), int(saved["y"])
        except Exception:
            return dx, dy

    def _save_pos(self) -> None:
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
                json.dump({"x": self.x, "y": self.y}, fh)
        except Exception:
            pass

    # ---- drawing ---------------------------------------------------------
    def _wrap(self, text: str) -> list[str]:
        avail = self.width - self.pad_x * 2
        lines: list[str] = []
        cur = ""
        for word in text.split():
            trial = word if not cur else cur + " " + word
            if self.font.measure(trial) <= avail:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines

    def render(self, paragraphs: list[str]) -> None:
        """Draw the most recent lines, newest at the bottom."""
        # captions.py calls this every 8 ms. A full canvas rebuild 125 times a
        # second competes with the drag for the Tk event loop, so hold off
        # while the panel is being moved; the next call after release redraws.
        if self._drag:
            return
        key = tuple(paragraphs)
        if key == self._last:
            return
        self._last = key

        # One continuous flow, not a line per utterance. The recogniser breaks
        # lines on silence, and silence does not fall on sentence boundaries:
        # "I wanted to do something." / "For you." / "So." each claimed a whole
        # line, leaving the panel full of two-word orphans. Joining first lets
        # the text fill each line the way the Windows panel does. The breaks
        # still matter -- they are what keeps the transcript and the audio
        # trimming correct -- they just stop driving the layout.
        flow = " ".join(p.strip() for p in paragraphs if p and p.strip())
        # The recogniser can emit a word twice across a line break when it
        # mis-reads a drawled word -- a held "guuuys" came back as "guys. this",
        # so the panel read "this This is great." Collapse an immediate repeat,
        # keeping the *later* copy: it was produced with more audio, and it is
        # the one carrying the sentence-start capital ("this This" -> "This").
        # Display only: the transcript still records what was recognised.
        words = flow.split()
        flow = " ".join(w for i, w in enumerate(words)
                        if i == len(words) - 1 or not _same_word(w, words[i + 1]))
        lines = self._wrap(flow)[-self.max_lines:]

        self.canvas.delete("all")
        if self.style == "panel":
            self.canvas.create_rectangle(0, 0, self.width, self.height,
                                         fill=self.canvas_bg, outline="")
        if not lines:
            return

        # Bottom-anchored so the newest line always sits in the same place.
        first_y = self.height - self.pad_y - len(lines) * self.line_h
        for i, line in enumerate(lines):
            y = first_y + i * self.line_h + self.line_h // 2
            if self.style == "chroma":
                for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2),
                               (-2, -2), (2, -2), (-2, 2), (2, 2)):
                    self.canvas.create_text(self.pad_x + dx, y + dy, text=line,
                                            font=self.font, fill="#000000",
                                            anchor="w")
            self.canvas.create_text(self.pad_x, y, text=line, font=self.font,
                                    fill=self.fg, anchor="w")

    def close(self) -> None:
        for hk in (HK_TOGGLE, HK_QUIT, HK_UP, HK_DOWN, HK_LEFT, HK_RIGHT):
            user32.UnregisterHotKey(None, hk)
        try:
            self.root.destroy()
        except Exception:
            pass
