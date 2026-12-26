"""Read one owned subprocess's current working set. Never treat a failed sample as free RAM."""
import ctypes
from functools import lru_cache
from pathlib import Path
import sys

from voice_studio.core.host_limits import MIB


@lru_cache(maxsize=1)
def _mac_reader():
    """Bind proc_pidinfo once. PROC_PIDTASKINFO starts with virtual and resident byte counts."""
    proc_info = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    proc_info.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    proc_info.restype = ctypes.c_int
    return proc_info


def _windows_bytes(pid):
    """Query the process working set and release the handle after every read."""
    from ctypes import wintypes as wt

    class Counters(ctypes.Structure):
        """PROCESS_MEMORY_COUNTERS uses eight pointer-sized counters after two DWORDs."""
        _fields_ = [("size", wt.DWORD), ("faults", wt.DWORD),
                    ("peak", ctypes.c_size_t), ("working", ctypes.c_size_t),
                    ("rest", ctypes.c_size_t * 6)]

    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = wt.HANDLE
    handle = kernel.OpenProcess(0x1000, 0, pid)
    if not handle:
        return None
    try:
        info = Counters()
        info.size = ctypes.sizeof(info)
        if ctypes.WinDLL("psapi").GetProcessMemoryInfo(wt.HANDLE(handle), ctypes.byref(info), info.size):
            return info.working
    finally:
        kernel.CloseHandle(wt.HANDLE(handle))
    return None


def resident_mib(pid):
    """Return RSS rounded up in MiB, or None for exited or inaccessible processes."""
    if type(pid) is not int or pid <= 0:
        return None
    try:
        if sys.platform == "darwin":
            buffer = (ctypes.c_uint64 * 32)()
            if _mac_reader()(pid, 4, 0, buffer, ctypes.sizeof(buffer)) < 16:
                return None
            size = buffer[1]
        elif sys.platform == "win32":
            size = _windows_bytes(pid)
        elif sys.platform.startswith("linux"):
            for line in Path(f"/proc/{pid}/status").read_bytes().splitlines():
                if line.startswith(b"VmRSS:"):
                    size = int(line.split()[1]) * 1024
                    break
            else:
                return None
        else:
            return None
        if size and size > 0:
            return (size + MIB - 1) // MIB
    except (OSError, AttributeError, ValueError, IndexError, OverflowError, ctypes.ArgumentError):
        pass
    return None
