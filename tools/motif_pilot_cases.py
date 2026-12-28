"""Fixed synthetic inputs for one local project, interpreted by the real Studio readers."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from voice_studio.graph import editor_ledger as ledger
from voice_studio.graph.agent_ui import ui_path
from voice_studio.graph.editor_context import context
from voice_studio.graph.media_graph_store import MediaGraphStore, identify
from voice_studio.graph.production_map import production_view


# Case 0 is the query. Case 7 has the same visible pattern but incomplete evidence.
SCENARIOS = ("ABC", "AC", "ABC", "BAC", "CBA", "ABC", "AFC", "ABC", "ABC")
POSITIVES = (2, 5, 8)


@dataclass(frozen=True)
class Chain:
    """An ordered structural projection with local evidence pins and no media payloads."""

    project: str
    route: str
    case: int
    steps: tuple
    times: tuple
    pins: tuple
    gap: str = ""


def _snapshot(store, source):
    """
    Give each scenario a separate source window. Its box positions encode UI regions.
    """
    nodes, spans = [], []
    for index, states in enumerate(SCENARIOS):
        base = index * 1000
        if index == 7:
            spans.extend([dict(startMs=base, endMs=base+160, status="sampled"),
                          dict(startMs=base+280, endMs=base+1000, status="sampled")])
        else:
            spans.append(dict(startMs=base, endMs=base+1000, status="sampled"))
        for i, state in enumerate(states):
            time = base + 50 + i * (240 + 7 * index)
            box = [0.05 + "ABCF".index(state) * .25, .2, .1, .1]
            nodes.append(dict(id=f"region-{index}-{i}", kind="ui_element", startMs=time, endMs=time+1,
                              label="panel " + state, data=dict(box=box, role="panel")))
    graph = dict(nodes=nodes, edges=[], coverage=dict(scene=spans))
    media = dict(kind="video", durationMs=1000 * len(SCENARIOS))
    return store.publish(identify(source), media, graph, "en", {})["snapshotId"]


def _ui(store, scope, index):
    """
    Project observed regions in visit order, rejecting uncertain and disconnected steps.
    """
    base = index * 1000
    view = ui_path(store, scope["snapshot_id"], base, base + 1000)
    gap = "gap" if view["gaps"] or view["truncated"] else ""
    steps, times, pins = [], [], []
    for i, event in enumerate(view["transitions"]):
        if event["status"] != "observed" or (event["fromVisit"], event["toVisit"]) != (i, i + 1):
            gap = gap or "review"
            break
        if not i:
            steps.append(("region", int(4 * event["beforeBox"][0])))
            times.append(event["beforeMs"])
            pins.append(event["beforeId"])
        steps.append(("region", int(4 * event["afterBox"][0])))
        times.append(event["afterMs"])
        pins.append(event["afterId"])
    return Chain(scope["project"], "ui", index, tuple(steps), tuple(times), tuple(pins), gap)


def _package(scope, version, index):
    """
    Prepare an unpublished cut with evidence, a technique hypothesis and original material.
    """
    states = SCENARIOS[index]
    boundaries = [0, 800 + 25 * index]
    if len(states) == 3:
        boundaries.append(1750 + 30 * index)
    boundaries.append(3000)
    clips, techniques, ids = [], {}, []
    for i, state in enumerate(states):
        name = f"scene-{index}-{i}"
        ids.append(name)
        start, end = boundaries[i:i + 2]
        ref = dict(start_ms=index * 1000, end_ms=index * 1000 + 1000,
                   node_ids=[f"region-{index}-{i}"])
        if state == "C":
            ref = dict(original=True)
        if state in ("B", "F"):
            techniques[name] = "contrast" if state == "B" else "hold"
        clip = dict(track="video", reference=ref, start_ms=start, end_ms=end)
        if index == 7 and i == 1:
            clip["shot_id"] = "needed"
        else:
            clip.update(asset_id="stock", asset_start_ms=start, asset_end_ms=end)
        clips.append(clip)
    asset = dict(id="stock", kind="video", duration_ms=3000, sha256="f"*64, permitted=True)
    return dict(plan=dict(duration_ms=3000, assets=[asset], clips=clips),
                editorial=dict(scope=scope, version=version, clip_ids=ids), techniques=techniques)


def _production(store, scope, version, index):
    """
    Extract ordered scene types from validated output spans, keeping hypotheses separate.
    """
    view = production_view(store, scope["snapshot_id"], _package(scope, version, index))
    if not view["validation"]["valid"] or view["published"]:
        raise ValueError("Fixture must produce a valid read-only view")
    scenes = sorted(view["scenes"], key=lambda item: item["output_ms"][0])
    steps = tuple((s["track"], s["basis"], s["technique"]) for s in scenes)
    times = tuple(s["output_ms"][0] for s in scenes)
    pins = tuple(s["id"] for s in scenes)
    gap = "" if view["validation"]["ready"] else "missing_material"
    return Chain(scope["project"], "production", index, steps, times, pins, gap)


def examples():
    """
    Read both routes in one scratch project and delete the temporary catalog on return.
    """
    with TemporaryDirectory() as folder:
        source = Path(folder) / "clip"
        source.write_bytes(b"synthetic")
        store = MediaGraphStore(Path(folder) / "graphs")
        scope = dict(workspace="lab", project="motifs", draft="preview", duration_ms=3000,
                     snapshot_id=_snapshot(store, source))
        draft = ledger.resolve(store, **scope)
        # The simulated local approval only anchors the start of this test output.
        ledger.append(store, draft, dict(action="set", expected_revision=0, request_id="fixture",
                      object_id="film", field="start_ms", value=0), trusted=True)
        version = context(store, scope)["version"]
        return {"ui": [_ui(store, scope, i) for i in range(len(SCENARIOS))],
                "production": [_production(store, scope, version, i) for i in range(len(SCENARIOS))]}
