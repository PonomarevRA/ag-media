"""Local cooperative admission in MiB, shared by Studio and the container SDK.

Both distributions ship this standalone module. Use the same private, local
AG_MEMORY_BUDGET_DIR on the launch host. All participants need one kernel and
local file locks. Charge Docker on the host, never across a VM bind mount.
AG_MEMORY_BUDGET_MIB can only lower the live allowance. A reservation estimates
a working set. It does not enforce RSS, replace cgroups or cover other programs.
"""
from contextlib import contextmanager
import ctypes
import errno
import os
from pathlib import Path
import stat
from struct import Struct, error as RecordError
import sys
import time
from uuid import uuid4
from weakref import WeakSet


_MIB = 1 << 20
# One record per live reservation. Byte zero is reserved for Windows locking.
_RECORD = Struct("!QQQ")  # peak charge, owner's configured limit, initial headroom
_OPEN = WeakSet()


class MemoryBudgetError(ValueError):
    """Admission failed. Numeric capacity is available only for a measured refusal."""

    def __init__(self, required_mib=None, available_mib=None):
        self.required_mib = required_mib
        self.available_mib = available_mib
        message = "Общий бюджет памяти недоступен."
        if available_mib is not None:
            message = f"Для запуска нужно {required_mib} МиБ, в общем бюджете доступно {available_mib} МиБ."
        super().__init__(message)


def _darwin_free():
    """Match vm_stat free + inactive counts using Mach's page size even under Rosetta."""
    lib = ctypes.CDLL(None)
    host = lib.mach_host_self()
    try:
        counters = (ctypes.c_uint32 * 32)()
        count = ctypes.c_uint32(len(counters))
        page = ctypes.c_uint32()
        # HOST_VM_INFO begins with free_count, active_count and inactive_count.
        if (lib.host_page_size(host, ctypes.byref(page))
                or lib.host_statistics(host, 2, counters, ctypes.byref(count)) or count.value < 3):
            raise MemoryBudgetError()
        return (counters[0] + counters[2]) * page.value // _MIB
    finally:
        task = ctypes.c_uint32.in_dll(lib, "mach_task_self_")
        lib.mach_port_deallocate(task, host)


def _memory_groups(root, controllers, group):
    """Include conventional v1 aliases, combined mounts and every visible ancestor."""
    relative = Path(group.lstrip("/"))
    # A namespaced container may expose only the mount root.
    if ".." in relative.parts:
        relative = Path()
    if "/" in controllers or "\\" in controllers:
        raise MemoryBudgetError()
    bases = (root / "memory", root / controllers) if controllers else (root,)
    for base in dict.fromkeys(bases):
        path = base / relative
        while path != base:
            yield path
            path = path.parent
        yield base


def _linux_free(proc=Path("/proc"), root=Path("/sys/fs/cgroup")):
    """Intersect MemAvailable with finite v1/v2 limits in this cgroup and its parents."""
    for row in (proc / "meminfo").read_text().splitlines():
        if row.startswith("MemAvailable:"):
            free = int(row.split()[1]) * 1024
            break
    else:
        raise MemoryBudgetError()
    for row in (proc / "self/cgroup").read_text().splitlines():
        _, controllers, group = row.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        limit, usage = ("memory.limit_in_bytes", "memory.usage_in_bytes") if controllers else (
            "memory.max", "memory.current")
        for path in _memory_groups(root, controllers, group):
            try:
                value = (path / limit).read_text().strip()
            except FileNotFoundError:
                continue
            if value != "max":
                free = min(free, int(value) - int((path / usage).read_text()))
    return max(0, free // _MIB)


def _free():
    """Reject missing telemetry. Never replace current headroom with installed RAM."""
    if sys.platform == "darwin":
        return _darwin_free()
    if sys.platform == "linux":
        return _linux_free()
    if sys.platform == "win32":
        # MEMORYSTATUSEX has two DWORDs then seven 64-bit counters.
        info = (ctypes.c_uint64 * 8)()
        info[0] = ctypes.sizeof(info)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            return info[2] // _MIB
    raise MemoryBudgetError()


def _directory():
    """Keep lock files outside projects, bundles and worker-specific temporary roots."""
    setting = os.getenv("AG_MEMORY_BUDGET_DIR")
    root = Path(setting) if setting is not None else Path.home() / ".ag-memory-budget"
    if not root.is_absolute():
        raise MemoryBudgetError()
    root = root / "v1"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise MemoryBudgetError()
    if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise MemoryBudgetError()
    _check_platform(root)
    return root


def _check_platform(root):
    """Reject guest/host mixing before any foreign lease can be treated as stale.

    Docker Desktop exposes host files but does not forward flock between kernels.
    Publish the platform with an atomic link so simultaneous first users of an
    empty directory cannot both establish ownership. Same-OS VMs need separate roots.
    """
    marker = root / "platform"
    platform = sys.platform.encode("ascii")
    try:
        owner = marker.read_bytes()
    except FileNotFoundError:
        candidate = root / uuid4().hex
        try:
            candidate.write_bytes(platform)
            try:
                os.link(candidate, marker)
            except FileExistsError:
                pass
        finally:
            candidate.unlink(missing_ok=True)
        owner = marker.read_bytes()
    if owner != platform:
        raise MemoryBudgetError()


def _close_inherited():
    """A forked child must not keep its parent's leases or gate alive."""
    for stream in list(_OPEN):
        stream.close()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_close_inherited)


def _open(path, mode):
    """Register each non-inheritable descriptor for fork cleanup as well as exec."""
    stream = path.open(mode, buffering=0)
    _OPEN.add(stream)
    return stream


def _lock(stream):
    """Try one OS lock. Only an actual contention error means the file is in use."""
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            return False
        raise
    return True


@contextmanager
def _gate(root):
    """Serialize scan and publication, never holding the gate during inference."""
    with _open(root / "admission.lock", "a+b") as stream:
        deadline = time.monotonic() + 1
        while not _lock(stream):
            if time.monotonic() >= deadline:
                raise MemoryBudgetError()
            time.sleep(.005)
        yield


def _capacity(root):
    """Charge pending work once against baseline, and recheck live free RAM on every grant."""
    setting = os.environ.get("AG_MEMORY_BUDGET_MIB", "2147483647")
    if not setting.isascii() or not setting.isdecimal() or not 1 <= int(setting) < 2**31:
        raise MemoryBudgetError()
    ceiling = own_limit = int(setting)
    used, baseline = 0, None
    for path in root.iterdir():
        if path.suffix != ".lease" or len(path.stem) != 32 or path.stem.strip("0123456789abcdef"):
            continue
        if not stat.S_ISREG(path.lstat().st_mode):
            raise MemoryBudgetError()
        with _open(path, "r+b") as stream:
            if not _lock(stream):
                stream.seek(1)
                charge, limit, initial = _RECORD.unpack(stream.read(_RECORD.size))
                if min(charge, limit, initial) == 0:
                    raise MemoryBudgetError()
                used += charge
                ceiling = min(ceiling, limit)
                baseline = initial if baseline is None else min(baseline, initial)
                continue
        # Closing the descriptor releases the charge even on process death.
        # No PID checks or TTLs can reclaim a slow but still active worker.
        path.unlink()
    free = _free()
    if baseline is None:
        baseline = free
    return max(0, min(free, baseline - used, ceiling - used)), own_limit, baseline


class Lease:
    """Hold a reservation until explicit release or context exit, including idle reuse."""

    def __init__(self, root, amount, limit, baseline):
        self._root = root
        self._limit = limit
        self._baseline = baseline
        self._stream = _open(root / f"{uuid4().hex}.lease", "x+b")
        try:
            if not _lock(self._stream):
                raise MemoryBudgetError()
            self._publish(amount)
        except BaseException:
            self.release()
            raise

    def _publish(self, amount):
        """Publish under the gate. A failed or partial write cannot become a valid grant."""
        self._stream.seek(1)
        if self._stream.write(_RECORD.pack(amount, self._limit, self._baseline)) != _RECORD.size:
            raise MemoryBudgetError()
        self.mib = amount

    def observe_peak(self, mib):
        """Charge a higher measured RSS against future grants, even beyond the estimate."""
        if type(mib) is not int or not 1 <= mib < 2**31:
            raise ValueError("Expected a positive peak in MiB")
        if mib > self.mib:
            with _gate(self._root):
                if not self._stream.closed and mib > self.mib:
                    self._publish(mib)

    def release(self):
        """Close exactly once. The next scan removes the now-unlocked metadata."""
        self._stream.close()

    def __enter__(self):
        if self._stream.closed:
            raise MemoryBudgetError()
        return self

    def __exit__(self, *_):
        self.release()


def _admit(request, minimum):
    """Return a snapshot or atomically issue one lease. Never fall back to a local counter."""
    try:
        root = _directory()
        with _gate(root):
            available, limit, baseline = _capacity(root)
            if request is None:
                return available
            if minimum > available:
                raise MemoryBudgetError(minimum, available)
            return Lease(root, min(request, available), limit, baseline)
    except MemoryBudgetError:
        raise
    except (OSError, ValueError, RuntimeError, AttributeError, ImportError,
            IndexError, ctypes.ArgumentError, RecordError) as exc:
        raise MemoryBudgetError() from exc


def available_mib() -> int:
    """Preview headroom. A separate reserve call is always required before launching."""
    return _admit(None, None)


def reserve(mib: int, *, minimum_mib: int | None = None) -> Lease:
    """Reserve now or raise MemoryBudgetError. Only staged callers may supply a lower floor."""
    minimum = mib if minimum_mib is None else minimum_mib
    if type(mib) is not int or type(minimum) is not int or not 1 <= minimum <= mib < 2**31:
        raise ValueError("Expected 1 <= minimum_mib <= mib <= 2147483647")
    return _admit(mib, minimum)
