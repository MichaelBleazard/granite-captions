import ctypes, time
from ctypes import wintypes
from overlay import CaptionOverlay, HWND_TOPMOST
u = ctypes.windll.user32
ov = CaptionOverlay()
ov.render(["i mean it looks way faster already",
           "and does it seem like it is accurate too",
           "you should tell it to have the same interface"])

def ex():
    return u.GetWindowLongW(ov._hwnd(), -20) & 0xFFFFFFFF

def rect():
    """Where Windows actually thinks the window is."""
    r = wintypes.RECT()
    u.GetWindowRect(ov._hwnd(), ctypes.byref(r))
    return r.left, r.top

def report(tag):
    e = ex()
    print(f"{tag:<16} ex=0x{e:08X} transparent={bool(e & 0x20)} "
          f"want=({ov.x},{ov.y}) actual={rect()}", flush=True)

class Ev:
    """Enough of a Tk event for the drag handlers."""
    def __init__(self, x, y):
        self.x_root, self.y_root = x, y

def seq():
    # The panel must never be WS_EX_TRANSPARENT: it is draggable at all times,
    # like the Windows panel, and that flag would make the mouse pass through.
    report("start")
    assert not (ex() & 0x20), "panel is click-through, so it cannot be dragged"

    # ctypes marshals a bare Python -1 as a 32-bit int, which makes every
    # SetWindowPos call fail silently on x64. overlay.py declares argtypes and
    # a real HWND to stop that; this is the guard against it coming back.
    assert u.SetWindowPos(ov._hwnd(), HWND_TOPMOST, 0, 0, 0, 0,
                          0x0002 | 0x0001 | 0x0010), \
        "SetWindowPos failed -- HWND marshalling regression"

    # Drag it: press 50,20 into the panel, then 60 motion events as a real drag.
    x0, y0 = ov.x, ov.y
    ov._press(Ev(x0 + 50, y0 + 20))
    t0 = time.perf_counter()
    for i in range(1, 61):
        ov._drag_to(Ev(x0 + 50 - i * 8, y0 + 20 - i * 3))
    per = (time.perf_counter() - t0) / 60 * 1000
    assert ov._drag, "drag ended early"
    # Captions must not repaint mid-drag; that is what competed with the move.
    ov.render(["something new entirely"])
    assert ov._last != ("something new entirely",), "render() repainted mid-drag"
    ov.root.update_idletasks()      # Tk coalesces the queued geometry requests
    report("dragged")
    print(f"  {per:.4f} ms per motion event", flush=True)
    assert rect() == (ov.x, ov.y), f"window is not where the drag put it: {rect()}"

    ov._release(Ev(0, 0))
    ov.root.update_idletasks()
    report("released")
    assert rect() == (ov.x, ov.y), f"release moved it: {rect()} != {(ov.x, ov.y)}"

    ov.nudge(-300, -120)
    ov.root.update_idletasks()
    report("nudged")
    # _keep_on_top re-applies the ex-styles every 1.5 s; it must not put the
    # flag back, which is how click-through would silently return.
    ov._keep_on_top()
    report("after re-assert")
    assert not (ex() & 0x20), "_keep_on_top re-added WS_EX_TRANSPARENT"

    # Short utterances must share a line, not each claim one. The recogniser
    # breaks lines on silence, which lands mid-sentence, so a line per
    # utterance fills the panel with two-word orphans.
    short = ["I wanted to do something.", "For you.", "So.", "Thanks, guys."]
    ov.render(short)
    drawn = [i["text"] for i in
             (ov.canvas.itemconfig(h) for h in ov.canvas.find_all())
             if "text" in i]
    drawn = [t[-1] for t in drawn if t[-1]]
    print("flowed ->", drawn, flush=True)
    assert len(drawn) == 1, f"short utterances did not share a line: {drawn}"
    assert drawn[0].startswith("I wanted to do something. For you. So."), drawn[0]

    # A word repeated across a line break must collapse: the recogniser reads a
    # drawled "guuuys" as "guys. this", which rendered as "this This is great."
    ov.render(["Thanks, guys. this", "This is great."])
    got = [i["text"][-1] for i in
           (ov.canvas.itemconfig(h) for h in ov.canvas.find_all())
           if "text" in i and i["text"][-1]]
    print("deduped ->", got, flush=True)
    assert got == ["Thanks, guys. This is great."], got

    t0 = time.perf_counter()
    for _ in range(200):
        ov._wrap(" ".join(short * 3))
    print(f"  _wrap on a full panel: {(time.perf_counter()-t0)/200*1000:.3f} ms",
          flush=True)

    print("virtual desktop:", ov.vx, ov.vy, ov.vw, ov.vh, flush=True)
    print("OK", flush=True)

ov.root.after(500, seq)
ov.root.after(4000, ov.close)
ov.root.mainloop()
