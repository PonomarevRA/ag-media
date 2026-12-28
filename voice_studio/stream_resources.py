"""Local streaming budget and aggregate RSS telemetry, isolated to the Studio tree."""
import os
import subprocess
import sys
from voice_studio.core import container_sdk
from voice_studio.core.media_resources import resource_override

from voice_studio import inference_pilot as pilot
from voice_studio.core import host_limits


def target_mib():
    """Enable adaptive operation only for a positive, explicit pilot target."""
    if not container_sdk.allowed() or not pilot.enabled():
        return 0
    try:
        value = int(os.getenv("AG_DAG_RSS_MIB", "0"))
    except ValueError:
        return 0
    return value if 0 < value <= 2**30 else 0


def tree_mib(root):
    """Estimate aggregate RSS including native children without collecting their arguments."""
    try:
        import psutil
    except ImportError:
        if os.name != "posix":
            return None
    else:
        try:
            parent = psutil.Process(root)
            total = parent.memory_info().rss
            for child in parent.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            return (total + 1048575) // 1048576
        except (psutil.Error, OSError):
            return None
    try:
        rows = subprocess.check_output(["ps", "-ax", "-o", "pid=,ppid=,rss="],
                                       stderr=subprocess.DEVNULL, timeout=1)
        groups, sizes = {}, {}
        for line in rows.splitlines():
            proc, parent, size = map(int, line.split())
            groups.setdefault(parent, []).append(proc)
            sizes[proc] = size
        if root not in sizes:
            return None
        stack, seen = [root], set()
        while stack:
            proc = stack.pop()
            if proc not in seen:
                seen.add(proc)
                stack.extend(groups.get(proc, ()))
        return (sum(sizes[item] for item in seen) + 1023) // 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def host_root():
    """Include the native desktop host only when Studio was started with its status file."""
    return os.getppid() if os.environ.get("VOICE_DESKTOP_STATUS_FILE") else os.getpid()


def frame_limit(ceiling):
    """Re-evaluate available space when a scene child is ready to retain its first images."""
    target = target_mib()
    if not target or not ceiling:
        return ceiling
    from ag_container.stream_budget import pool_plan

    _, available = host_limits.memory()
    resident = tree_mib(os.getppid())
    # This child is already visible. Reserve for still-loading OCR and speaker workers.
    result = pool_plan(ceiling, available, target, resident, min(1536, target // 3))
    pilot.event("stream_cache", cache_mib=result.cache_mib, resident_mib=resident, target_mib=target)
    return result.cache_mib


def scoring_lanes(width, state, plan, command):
    """Reuse already admitted workers rather than allocating another on a narrower plan.

    Each prepared session has reserved its full scoring capacity. Require physical
    headroom as well as room for the two future clothing processes. A user cap
    or a missing forecast always wins.
    """
    from voice_studio.model_manager import available_mib
    from voice_studio.core import memory_budget

    target = target_mib()
    if not target or not state or not state.get("scene_requested") or state.get("taken"):
        return width
    if plan != state["plan"] or command != state["command"]:
        return width
    count = len(state["workers"])
    fit = max(1, (target - 1024) // 1664)
    limited = min(width, fit, count)
    if keep_prepared(state, target, width):
        pilot.event("overlap_retain", lanes=count, target_mib=target)
        return count
    if width == 1 and count >= 2 and fit >= 2 and os.getenv("VOICE_VIDEO_PARALLEL", "1") == "1":
        try:
            if (host_limits.slots() >= 12 and available_mib(strict=True) >= 4096
                    and memory_budget.available_mib() >= 1024):
                limited = 2
        except memory_budget.MemoryBudgetError:
            pass
    return resource_override("AG_MEDIA_ACTIVITY_LANES", limited)


def keep_prepared(state, target, width):
    """Reuse existing reservations only for a bounded, fully prepared three-lane plan."""
    from voice_studio.model_manager import available_mib
    from voice_studio.core import memory_budget

    workers = state["workers"]
    if (os.getenv("AG_DAG_KEEP_PREPARED") != "1" or not pilot.enabled()
            or len(workers) != 3 or sys.platform != "darwin"
            or target < 3 * 1152 + 1024 or width < 2
            or os.getenv("VOICE_VIDEO_PARALLEL", "1") != "1"
            or resource_override("AG_MEDIA_ACTIVITY_LANES", 3) < 3
            or resource_override("VOICE_CPU_BUDGET", host_limits.slots()) < 14):
        return False
    if not all(worker.env.get("MallocLargeCache") == "0" and worker.prepared for worker in workers):
        return False
    try:
        return available_mib(strict=True) >= 6144 and memory_budget.available_mib() >= 2048
    except memory_budget.MemoryBudgetError:
        return False


def prepare_scoring(lanes):
    """Retire only idle diarization before overlapping heavy visual workers under pressure."""
    target = target_mib()
    if not target:
        return
    from ag_container.stream_budget import pool_plan
    from voice_studio.model_manager import MANAGER

    resident = tree_mib(host_root())
    _, available = host_limits.memory()
    plan = pool_plan(96, available, target, resident, lanes * 1536 + 1024)
    if plan.retire_idle:
        MANAGER.retire_idle("diarization")
    pilot.event("stream_admission", lanes=lanes, retire_idle=plan.retire_idle,
                resident_mib=resident, target_mib=target)
