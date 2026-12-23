"""Checks the computer before heavy work, so a run never competes with other programs.

  python -B -m training.resources        print free memory and idle cores
"""
import ctypes
import os
import sys
import time
from pathlib import Path

WINDOWS = sys.platform == "win32"


def free_memory_gb():
    if not WINDOWS:
        fields = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
        return int(fields["MemAvailable"].split()[0]) / 1024**2

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ("total", "free", "page_total", "page_free", "virtual_total",
                                                    "virtual_free", "extended")]

    s = Status()
    s.length = ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise OSError("cannot read memory status")
    return s.free / 1024**3


def _cpu_times():
    """(idle, total) time of all cores since start, in one common unit."""
    if not WINDOWS:
        t = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
        return t[3] + t[4], sum(t)
    idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise OSError("cannot read processor times")
    return idle.value, kernel.value + user.value  # kernel time includes idle time


def idle_cores(seconds=5.0):
    """Average number of unused logical cores over the next `seconds`."""
    idle0, total0 = _cpu_times()
    time.sleep(seconds)
    idle1, total1 = _cpu_times()
    return os.cpu_count() * (idle1 - idle0) / max(1, total1 - total0)


def enough(memory_gb, cores, free_gb, idle):
    return free_gb >= memory_gb and idle >= cores


def wait(memory_gb, cores, limit_s=0, every_s=60, probe=lambda: (free_memory_gb(), idle_cores()), sleep=time.sleep,
         clock=time.monotonic):
    """Return once this much is free in two readings in a row; stop with an error after limit_s seconds."""
    start, good = clock(), 0
    while True:
        free_gb, idle = probe()
        good = good + 1 if enough(memory_gb, cores, free_gb, idle) else 0
        if good == 2:
            return free_gb, idle
        if good == 0:
            if clock() - start >= limit_s:
                raise RuntimeError(f"computer busy: {free_gb:.1f} GB and {idle:.1f} cores free, "
                                   f"need {memory_gb} GB and {cores} cores")
            sleep(every_s)


def low_priority():
    """Give way to every other program. Processes started from this one inherit the setting."""
    if WINDOWS:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x4000):  # below normal
            raise OSError("cannot lower priority")
    else:
        os.nice(10)


if __name__ == "__main__":
    print(f"free memory {free_memory_gb():.1f} GB, idle cores {idle_cores():.1f} of {os.cpu_count()}")
