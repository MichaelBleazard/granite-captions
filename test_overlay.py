import ctypes, sys
from overlay import CaptionOverlay
u = ctypes.windll.user32
ov = CaptionOverlay()
ov.render(["i mean it looks way faster already",
           "and does it seem like it is accurate too",
           "you should tell it to have the same interface"])

def ex():
    return u.GetWindowLongW(ov._hwnd(), -20) & 0xFFFFFFFF

def report(tag):
    e = ex()
    print(f"{tag:<14} ex=0x{e:08X} transparent={bool(e & 0x20)} "
          f"pos=({ov.x},{ov.y}) move_mode={ov.move_mode}", flush=True)

def seq():
    report("locked")
    ov.toggle_move();  report("unlocked")     # must clear WS_EX_TRANSPARENT
    ov.nudge(-300, -120); report("nudged")
    ov.toggle_move();  report("re-locked")    # must restore it
    print("virtual desktop:", ov.vx, ov.vy, ov.vw, ov.vh, flush=True)

ov.root.after(500, seq)
ov.root.after(4000, ov.close)
ov.root.mainloop()
