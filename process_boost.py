"""Keep captions responsive while a game owns the foreground.

Windows treats a background window as low-value: it applies EcoQoS (efficiency
mode -- slower clocks, E-core preference), coarse timer resolution, and normal
GPU scheduling priority. A game at ~70% GPU then makes every CUDA pass queue
behind its frames. Measured with War Dogs running: a pass went from ~6 ms to
~20 ms and median lag from 25 ms to 60 ms.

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


def boost_process(gpu: bool = True) -> list[str]:
    """Raise this process's CPU/GPU priority and opt it out of EcoQoS."""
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
