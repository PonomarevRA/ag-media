"""Detect process-visible resources without importing model libraries."""
import os
from pathlib import Path
import platform
import sys

MIB = 1024 ** 2


def windows_memory():
    """Return physical total and available MiB from the Windows kernel."""
    import ctypes

    class Status(ctypes.Structure):
        """MEMORYSTATUSEX layout uses fixed-width integers on both Windows ABIs."""
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                    ("other", ctypes.c_uint64 * 5)]

    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return max(1, status.total // MIB), status.available // MIB


def cpu_count():
    """Respect process affinity before applying administrator and container ceilings."""
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    try:
        if hasattr(os, "sched_getaffinity"):
            count = min(count, len(os.sched_getaffinity(0)))
        elif sys.platform == "win32":
            import ctypes
            kernel = ctypes.windll.kernel32
            mask, system = ctypes.c_size_t(), ctypes.c_size_t()
            if kernel.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)):
                count = min(count, mask.value.bit_count())
    except (AttributeError, OSError):
        pass
    return max(1, count)


def read(path):
    """Treat unavailable controller files as absent, including on restricted hosts."""
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def integer(value):
    """Handle cgroup unlimited sentinels and damaged counters conservatively."""
    try:
        n = int(value)
        return n if 0 <= n < 2 ** 60 else None
    except ValueError:
        return None


def controller_dirs(root, membership, controller):
    """Walk nested unified groups and conventional v1 controller mounts up to their root."""
    yield root
    for line in membership.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, names, group = fields
        if names and controller not in names.split(","):
            continue
        relative = Path(group.lstrip("/"))
        if ".." in relative.parts or "/" in names or "\\" in group:
            continue
        bases = [root] if not names else [root / controller, root / names]
        for base in bases:
            current = base / relative
            while current != base:
                yield current
                current = current.parent
            if base != root:
                yield base


def linux_ceilings(controller, root=Path("/sys/fs/cgroup"), membership=None):
    """Return CPU slots or memory limits and headroom, including stricter parents."""
    if membership is None:
        membership = read(Path("/proc/self/cgroup"))
    limits, free = [], []
    for folder in dict.fromkeys(controller_dirs(root, membership, controller)):
        if controller == "cpu":
            pair = read(folder / "cpu.max").split()
            if not pair:
                pair = [read(folder / name) for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us")]
            if len(pair) == 2:
                quota, period = map(integer, pair)
                if quota and period:
                    limits.append(max(1, quota // period))
            continue
        limit = integer(read(folder / "memory.max"))
        used_file = "memory.current"
        if limit is None:
            limit = integer(read(folder / "memory.limit_in_bytes"))
            used_file = "memory.usage_in_bytes"
        if limit is not None:
            limits.append(max(1, limit // MIB))
            used = integer(read(folder / used_file))
            if used is not None:
                free.append(max(0, (limit-used) // MIB))
    return min(limits, default=None), min(free, default=None)


def slots():
    """Round fractional Linux CPU quotas down to avoid oversubscribing workers."""
    n = cpu_count()
    if sys.platform == "linux":
        n = min(n, linux_ceilings("cpu")[0] or n)
    return n


def memory():
    """Return total and available MiB, accounting for virtualized or limited hosts."""
    try:
        if sys.platform == "win32":
            return windows_memory()
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // MIB
        if total <= 0:
            total = 4096
    except (OSError, AttributeError, ValueError):
        total = 4096
    if sys.platform != "linux":
        return total, total
    limit, headroom = linux_ceilings("memory")
    total = min(total, limit or total)
    available = total if headroom is None else min(total, headroom)
    for line in read(Path("/proc/meminfo")).splitlines():
        if line.startswith("MemAvailable:"):
            kib = integer(line.split(":", 1)[1].split("kB")[0].strip())
            if kib is not None:
                available = min(available, kib // 1024)
            break
    return total, available


def cpu_identity():
    """Fingerprint the CPU family without collecting machine IDs or serial numbers."""
    if sys.platform == "linux":
        fields = {}
        for row in read(Path("/proc/cpuinfo")).splitlines():
            key, _, value = row.partition(":")
            if key.strip() in {"model name", "CPU part", "CPU implementer", "Hardware"}:
                fields[key.strip()] = value.strip()
        return sorted(fields.items())
    return os.getenv("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine()
