"""Keep captions responsive while a game owns the foreground.

Windows treats a background window as low-value: it applies EcoQoS (efficiency
mode -- slower clocks, E-core preference) and coarse timer resolution. Opting
out of those is cheap and costs the foreground app nothing.

GPU scheduling priority is deliberately NOT raised any more. It used to be, to
keep a pass at ~6 ms instead of ~20 ms while a game ran -- but that works by
preempting the game's frames, and the cost is stutter in the very situation
captions are for. See boost_process.

Everything here is per-process, needs no admin, and ends when the process exits.
Each call is best-effort: on failure it is reported and skipped.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

_IS_WIN = sys.platform == "win32"

ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
THREAD_PRIORITY_HIGHEST = 2
ProcessPowerThrottling = 4
PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4
# D3DKMT_SCHEDULINGPRIORITYCLASS
_GPU_PRIORITY = {"high": 4, "above_normal": 3}


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG),
                ("ControlMask", wintypes.ULONG),
                ("StateMask", wintypes.ULONG)]


def _kernel32():
    # Pseudo-handles are -1/-2; without argtypes ctypes cannot pass them.
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetCurrentThread.restype = wintypes.HANDLE
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                          ctypes.c_void_p, wintypes.DWORD]
    k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
    return k32


def boost_process(gpu: bool = False) -> list[str]:
    """Raise this process's CPU priority and opt it out of EcoQoS.

    `gpu` defaults to OFF and should stay off. Raising our GPU scheduling
    class puts captions AHEAD OF THE GAME in the WDDM queue, so every pass --
    up to 100 a second -- preempts a frame. That is felt as stutter, and it
    bought latency nobody needed: measured word-to-screen lag is already
    negative, meaning a word reaches the screen before it finishes being
    spoken. Captions are watched while playing; making the game worse to
    shave milliseconds off a benchmark is the wrong trade.
    """
    if not _IS_WIN:
        return []
    k32 = _kernel32()
    proc = k32.GetCurrentProcess()
    done: list[str] = []

    if k32.SetPriorityClass(proc, ABOVE_NORMAL_PRIORITY_CLASS):
        done.append("cpu=above_normal")

    # ControlMask set + StateMask clear = "never throttle me", even in background.
    state = _PowerThrottlingState(
        PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED
        | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        0)
    if k32.SetProcessInformation(proc, ProcessPowerThrottling,
                                 ctypes.byref(state), ctypes.sizeof(state)):
        done.append("ecoqos=off")

    try:
        if ctypes.WinDLL("winmm").timeBeginPeriod(1) == 0:
            done.append("timer=1ms")
    except OSError:
        pass

    if gpu:
        # On WDDM, CUDA work goes through the same GPU scheduler as the game's
        # D3D frames; this raises our place in that queue. HIGH may need a
        # privilege the user lacks, so fall back to ABOVE_NORMAL.
        try:
            fn = ctypes.WinDLL("gdi32").D3DKMTSetProcessSchedulingPriorityClass
            fn.argtypes = [wintypes.HANDLE, ctypes.c_int]
            for name, level in _GPU_PRIORITY.items():
                if fn(proc, level) == 0:  # NTSTATUS success
                    done.append(f"gpu={name}")
                    break
        except (OSError, AttributeError):
            pass
    return done


def boost_thread(pro_audio: bool = False) -> None:
    """Raise the calling thread's priority; pro_audio also joins MMCSS."""
    if not _IS_WIN:
        return
    k32 = _kernel32()
    if pro_audio:
        # MMCSS gives audio threads guaranteed CPU slices even under full load.
        try:
            avrt = ctypes.WinDLL("avrt")
            avrt.AvSetMmThreadCharacteristicsW.restype = wintypes.HANDLE
            task = wintypes.DWORD(0)
            if avrt.AvSetMmThreadCharacteristicsW("Pro Audio", ctypes.byref(task)):
                return
        except OSError:
            pass
    k32.SetThreadPriority(k32.GetCurrentThread(), THREAD_PRIORITY_HIGHEST)
