"""Reconstruct a sampled screen path. A visible transition does not prove input or success."""
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from typing import NamedTuple

from voice_studio.graph.agent_evidence import coverage_summary, normalized_box, snapshot_info
from voice_studio.graph.speech_screen_evidence import tokens
from voice_studio.graph.ui_regions import region_events


class Observation(NamedTuple):
    """Keep OCR inside the process. Only IDs and normalized geometry leave this module."""
    key: str
    caption: tuple
    box: list | None
    role: str


def _samples(db, start, end):
    """Group existing OCR and UI element nodes by source time."""
    frames = defaultdict(list)
    cursor = db.execute("""SELECT id,start_ms,label,data FROM nodes
        WHERE kind IN ('text_observation','ui_element') AND start_ms>=? AND start_ms<?
        ORDER BY start_ms,seq LIMIT 12001""", (start, end))
    for index, row in enumerate(cursor):
        if index == 12000:
            raise ValueError("Too many observations. Shorten the interval.")
        data = json.loads(row["data"])
        caption = tokens(data.get("text") or row["label"])
        if caption:
            frames[row["start_ms"]].append(Observation(
                row['id'], caption, normalized_box(data.get('box')), data.get('role', 'text')))
    return frames


def _speech_links(db, start, end):
    """Reuse the original lexical edges. No second matcher, speaker inference or text output."""
    links = defaultdict(list)
    rows = db.execute("""SELECT e.target,u.id,u.start_ms,u.end_ms FROM edge_refs e
        JOIN nodes u ON u.id=e.source WHERE e.relation='screen_evidence'
        AND u.kind='utterance' AND u.start_ms<? AND u.end_ms>? LIMIT 4001""", (end, start))
    for count, row in enumerate(rows):
        if count == 4000:
            raise ValueError("Too many speech references. Shorten the interval.")
        links[row['target']].append((row['id'], row['start_ms'], row['end_ms']))
    return links


def _scroll(before, after):
    """Recognize coherent vertical motion of distinct anchors, excluding duplicate captions."""
    positions = []
    for rows in (before, after):
        counts = Counter(r.caption for r in rows)
        positions.append({r.caption:r.box for r in rows if counts[r.caption]==1 and r.box})
    old, new = positions
    shifts = []
    for key in old.keys() & new.keys():
        if abs(old[key][0]-new[key][0]) < .025:
            shifts.append(round((new[key][1]-old[key][1]) * 50))
    if len(shifts)<2:
        return False
    mode, count = Counter(shifts).most_common(1)[0]
    return abs(mode)>=2 and count>=.7*len(shifts)


def _targets(before, prior, stamp, links):
    """Only a control visible before a transition can be an input candidate."""
    candidates = []
    for obs in before:
        if obs.role != 'button_candidate':
            continue
        speech = [key for key, start, end in links.get(obs.key, ()) if start < stamp and end > prior]
        if speech:
            candidates.append(dict(nodeId=obs.key, box=obs.box, speechIds=speech[:3]))
    return candidates


def _compare(previous, current, cuts, links, missing):
    """Separate discontinuities, scroll and substantial changes from OCR jitter."""
    prior, before = previous
    stamp, after = current
    # Missing source coverage also breaks continuity between closely sampled frames.
    # The bisect skips gaps ending on or before the previous observation.
    gap = bisect_right(missing, prior, key=lambda span: span[1])
    if gap < len(missing) and missing[gap][0] <= stamp:
        return 'gap', {'fromMs':prior, 'toMs':stamp, 'basis':'unobserved-interval'}
    if stamp-prior > 1500 or any(prior < t <= stamp for t in cuts):
        return 'gap', {'fromMs':prior,'toMs':stamp,'basis':'cut-or-sampling-gap'}
    if _scroll(before, after):
        return 'scroll', dict(beforeMs=prior,afterMs=stamp,basis='vertical-motion')
    old = {r.caption for r in before}
    new = {r.caption for r in after}
    delta = len(new ^ old)
    # Keep equal shares when several independent labels change together.
    if delta <= 1 or 2 * delta < len(new | old):
        return 'stable', None
    src = next((r for r in before if r.caption not in new), before[0])
    dst = next((r for r in after if r.caption not in old), after[0])
    candidates = _targets(before, prior, stamp, links)
    # Never pick one of several controls with the same caption as the user's target.
    labels = Counter(r.caption for r in before if r.role == 'button_candidate')
    if any(labels[r.caption] > 1 and r.key in links for r in before):
        candidates = []
    return 'transition', dict(beforeMs=prior, afterMs=stamp, beforeId=src.key,
                              afterId=dst.key, beforeBox=src.box, afterBox=dst.box,
                              action='unknown', outcome='unknown', candidates=candidates[:4],
                              omittedCandidates=max(0,len(candidates)-4), basis='changed-visible-text')


def ui_path(store, snapshot_id, start_ms, end_ms):
    """Return bounded visits and links on the original clock without raw text or images."""
    result = snapshot_info(store, snapshot_id, start_ms, end_ms, 'ui')
    with store.database(snapshot_id) as db:
        spans = store.manifest(db).get('coverage', {}).get('scene', [])
        # Older imports can have valid nodes with no coverage metadata at all.
        missing = coverage_summary(spans, start_ms, end_ms, max_gaps=None)['gaps'] if spans else []
        frames = _samples(db, start_ms, end_ms)
        links = _speech_links(db, start_ms, end_ms)
        cuts = [r[0] for r in db.execute("SELECT start_ms FROM nodes WHERE kind='shot' "
                                         "AND start_ms>? AND start_ms<?", (start_ms,end_ms))]
    groups = {'transition':[], 'gap':[], 'scroll':[]}
    visits, steps = [], []
    previous = None
    for stamp, rows in frames.items():
        kind = 'first'
        if previous:
            kind, event = _compare(previous, (stamp,rows), cuts, links, missing)
            if kind != 'stable':
                groups[kind].append(event)
        steps.append(kind)
        if kind == "transition":
            # A pair of visible states supports a visual change only, even with speech.
            event["fromVisit"] = len(visits) - 1
            event["toVisit"] = len(visits)
            event["status"] = "observed" if event["beforeBox"] and event["afterBox"] else "review"
            if not spans or result["partial"] or "partial" in result["coverage"]["scene"]["states"]:
                event["status"] = "review"
        if kind in ('first', 'gap', 'transition'):
            visits.append(dict(firstMs=stamp, lastMs=stamp))
        visits[-1]['lastMs'] = stamp
        previous = (stamp, rows)
    regions = region_events(frames, steps)
    result["regionChanges"] = regions
    result["observationStatus"] = "sampled" if frames else "unobserved"
    result['interpretation'] = 'sampled-state-changes-only'
    # A transition must never reference a visit outside the bounded view.
    visible = [e for e in groups["transition"] if e["toVisit"] < 61]
    result.update(transitions=visible, visits=visits[:61], gaps=groups['gap'][:60],
                  scrolls=groups['scroll'][:60], sampleCount=len(frames),
                  truncated=len(visits)>61 or len(groups['scroll'])>60 or regions['omitted']>0)
    return result
