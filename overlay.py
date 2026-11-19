"""Always-on-top, click-through caption overlay for Windows.

Styled after the Windows Live Captions panel: a dark rounded box with
left-aligned text and a few lines of scrolling history, newest at the bottom.

The panel ignores the mouse so it never steals clicks from a game. Press
Ctrl+Alt+M to unlock it, drag it anywhere (including onto another monitor),
then press Ctrl+Alt+M again to lock it. The position is remembered.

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

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080

HWND_TOPMOST = -1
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

HK_TOGGLE, HK_QUIT, HK_UP, HK_DOWN, HK_MOVE, HK_LEFT, HK_RIGHT = 1, 2, 3, 4, 5, 6, 7
NUDGE = 40

# Virtual-desktop metrics, so the panel can be dragged onto any monitor.
SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN = 76, 77
SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN = 78, 79

CORNER_RADIUS = 14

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
        self.move_mode = False
        self.on_quit = None
        self._drag: tuple[int, int] | None = None
        self._paragraphs: list[str] = []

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

    def _place(self) -> None:
        self.x = max(self.vx, min(self.vx + self.vw - self.width, self.x))
        self.y = max(self.vy, min(self.vy + self.vh - self.height, self.y))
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
        """Keep the ex-styles matching the current mode.

        Tk rewrites the ex-style whenever it touches window attributes, so this
        runs periodically rather than being assumed to stick. While unlocked the
        panel must NOT be WS_EX_TRANSPARENT, or the mouse would pass straight
        through it and it could not be dragged.
        """
        hwnd = self._hwnd()
        style = _get_long(hwnd, GWL_EXSTYLE)
        style |= WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        if self.move_mode:
            style &= ~WS_EX_TRANSPARENT
        else:
            style |= WS_EX_TRANSPARENT
        _set_long(hwnd, GWL_EXSTYLE, style)

    def _keep_on_top(self) -> None:
        hwnd = self._hwnd()
        if self.visible:
            # A parent launched minimized (or a fullscreen app) can leave the
            # window hidden; show it without stealing focus.
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
            self._apply_styles()
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        self.root.after(1500, self._keep_on_top)

    # ---- moving ----------------------------------------------------------
    def toggle_move(self) -> None:
        self.move_mode = not self.move_mode
        self._apply_styles()
        self.render(list(self._paragraphs))

    def _press(self, event) -> None:
        if self.move_mode:
            self._drag = (event.x_root - self.x, event.y_root - self.y)

    def _drag_to(self, event) -> None:
        if self.move_mode and self._drag:
            self.x = event.x_root - self._drag[0]
            self.y = event.y_root - self._drag[1]
            self._place()

    def _release(self, _event) -> None:
        if self._drag:
            self._drag = None
            self._save_pos()

    def nudge(self, dx: int, dy: int) -> None:
        self.x += dx
        self.y += dy
        self._place()
        self._save_pos()

    # ---- hotkeys ---------------------------------------------------------
    def _register_hotkeys(self) -> None:
        mods = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
        for hk, vk in ((HK_TOGGLE, 0x43), (HK_QUIT, 0x51), (HK_MOVE, 0x4D),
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
            elif hk == HK_MOVE:
                self.toggle_move()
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
        key = (tuple(paragraphs), self.move_mode)
        if key == self._last:
            return
        self._last = key
        self._paragraphs = list(paragraphs)

        lines: list[str] = []
        for para in paragraphs:
            if para and para.strip():
                lines.extend(self._wrap(para))
        lines = lines[-self.max_lines:]

        self.canvas.delete("all")
        if self.style == "panel":
            self.canvas.create_rectangle(0, 0, self.width, self.height,
                                         fill=self.canvas_bg, outline="")
        if self.move_mode:
            self.canvas.create_rectangle(1, 1, self.width - 2, self.height - 2,
                                         outline="#4CC2FF", width=2)
            if not lines:
                lines = ["drag me  --  Ctrl+Alt+M to lock"]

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
        for hk in (HK_TOGGLE, HK_QUIT, HK_UP, HK_DOWN, HK_MOVE, HK_LEFT, HK_RIGHT):
            user32.UnregisterHotKey(None, hk)
        try:
            self.root.destroy()
        except Exception:
            pass
