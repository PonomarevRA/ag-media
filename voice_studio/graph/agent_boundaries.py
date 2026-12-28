"""Optional bounded second look at graph cuts. Preserve every original reference."""
from bisect import bisect_left
from functools import lru_cache
from math import sqrt
import re
import subprocess
from threading import BoundedSemaphore

from voice_studio.core.analysis_cancel import run_analysis_process
from voice_studio.core.media_source import FORMATS
from voice_studio.graph.media_graph_store import checked_source, signature

SIZE = 48 * 27
MAX_FRAMES = 960
DECODERS = BoundedSemaphore(2)


def _sample(path, start, end):
    """Decode low-resolution luma with real presentation times, including nearby context."""
    left = max(0, start - 250)
    filters = f"trim=end={(end+250)/1000:.3f},scale=48:27:flags=area,format=gray,showinfo"
    proc = run_analysis_process([
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info",
        "-copyts", "-start_at_zero", "-ss", f"{left/1000:.3f}",
        "-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS,
        "-max_pixels", "67108864", "-threads", "2", "-i", str(path),
        "-map", "0:V:0", "-an", "-sn", "-filter_threads", "1", "-vf", filters,
        "-frames:v", str(MAX_FRAMES), "-threads:v", "1", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-"], timeout=15, check=True, capture_output=True)
    times = [round(float(t)*1000) for t in re.findall(rb'Parsed_showinfo[^\n]+?pts_time:\s*([0-9.e+-]+)', proc.stderr)]
    if not times or len(times)*SIZE != len(proc.stdout) or times != sorted(times):
        raise ValueError("Cannot align preview frames to the source timeline.")
    return times, memoryview(proc.stdout)


def _correlation(data, i, j):
    """Return zero-centred spatial similarity. Flat frames lack structural evidence."""
    a = data[i*SIZE:(i+1)*SIZE]
    b = data[j*SIZE:(j+1)*SIZE]
    x, y = sum(a), sum(b)
    xx = sum(v*v for v in a)*SIZE - x*x
    yy = sum(v*v for v in b)*SIZE - y*y
    if min(xx, yy) < 9*SIZE*SIZE:
        return None
    return round((sum(p*q for p,q in zip(a,b))*SIZE-x*y)/sqrt(xx*yy), 3)


def _inspect(shot, times, data):
    """Flag brightness changes with similar structure for visual review."""
    stamp = shot['startMs']
    i = bisect_left(times, stamp-1)
    if not 0 < i < len(times) or abs(times[i]-stamp)>50 or times[i]-times[i-1]>150:
        shot['basis'] = 'insufficient-pts'
        return
    corr = _correlation(data, i-1, i)
    shot.update(ptsMs=[times[i-1],times[i]], similarity=corr)
    if corr is not None and corr >= 0.7:
        shot.update(status='review', basis='spatial-continuity')
    elif i >= 3 and i+2 < len(times) and times[i+2]-times[i-3] <= 300:
        # A transient graphic can obscure the entire boundary for a frame or two.
        surrounding = _correlation(data, i-3, i+2)
        if surrounding is not None and corr is not None and surrounding >= .6 and surrounding-corr > .25:
            shot.update(status='review', basis='structure-returns', surrounding=surrounding)


@lru_cache(maxsize=32)
def _scores(path, fingerprint, start, end, stamps):
    """Cache numerical evidence only, never decoded frames, paths in responses or user notes."""
    with DECODERS:
        times, data = _sample(path, start, end)
    if tuple(signature(path)) != fingerprint:
        raise ValueError("The original changed while checking cuts.")
    results = []
    for stamp in stamps:
        score = {"startMs": stamp}
        _inspect(score, times, data)
        results.append(score)
    return results


def inspect_cuts(store, snapshot_id, start, end, shots):
    """Limit optional checks to short excerpts. Stale originals never serve cached scores."""
    if end-start > 12000:
        return 'request-up-to-12s'
    targets = [s for s in shots if start < s['startMs'] < end]
    if not targets:
        return 'no-boundaries'
    with store.database(snapshot_id) as db:
        source = store.manifest(db)['source']
    try:
        path = checked_source(source)
        scores = _scores(path, tuple(signature(path)), start, end,
                         tuple(s['startMs'] for s in targets))
        checked_source(source)
    except (ValueError, OSError, subprocess.SubprocessError):
        return 'unavailable'
    for shot, score in zip(targets, scores):
        shot.update(score)
    return 'sampled'
