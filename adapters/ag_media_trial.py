"""Paired B/D video experiments using a caller-supplied Responses transport."""

from time import perf_counter

from adapters.ag_media_video import handle_video_call
from voice_studio.graph.media_attention import attention_map
from voice_studio.graph.media_graph_store import encode


def trial_input(store, snapshot_id, question, window, guided):
    """Use the same reference and question, optionally attaching measured times but no local paths."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A test question is required.")
    start, end = window
    plan = attention_map(store, snapshot_id, start, end)
    prompt = f"Inspect [{start}, {end}) milliseconds. Cite source times for observations. {question}"
    if guided:
        hints = [{"ms": sample["atMs"], "signals": sample["reasons"],
                  "regions": [region["box"] for region in sample["regions"]]}
                 for sample in plan["samples"]]
        prompt += "\nLocal candidates only; verify in source. Normalized xywh: " + encode(hints)
    return [{"role": "user", "content": [
        {"type": "input_video_reference", "execution": "client", "video_id": "clip"},
        {"type": "input_text", "text": prompt},
    ]}]


def run_trial(store, snapshot_id, question, window, respond, *, guided, max_rounds=6):
    """Run one stateless trial. The provided transport receives media and returns plain response dicts.

    The window focuses the question, not access: authorize the whole snapshot before using
    an external service. Responses include raw usage counters for independent scoring.
    """
    if type(max_rounds) is not int or not 1 <= max_rounds <= 12 or type(guided) is not bool:
        raise ValueError("Use 1–12 rounds and a boolean guided flag.")
    started = perf_counter()
    history = trial_input(store, snapshot_id, question, window, guided)
    report = {"arm": "D" if guided else "B", "usage": [], "reads": [], "status": "round-limit"}
    data_chars = 0
    for _ in range(max_rounds):
        response = respond(model="gpt-6.3-astra", store=False, include=["reasoning.encrypted_content"],
                           tools=[{"type": "video_read", "execution": "client"}], input=list(history))
        report["usage"].append(response.get("usage"))
        output = response["output"]
        history.extend(output)
        calls = [item for item in output if item["type"] in ("video_metadata_call", "video_read_call")]
        if not calls:
            report.update(status=response.get("status", "completed"),
                          messages=[item for item in output if item["type"] == "message"])
            break
        if len(report["reads"]) + len(calls) > 16:
            report["status"] = "read-limit"
            break
        for call in calls:
            item = handle_video_call(store, {"clip": snapshot_id}, call)
            media = item["output"]
            details = {"callId": call["call_id"], "type": call["type"]}
            if isinstance(media, str):
                details["diagnostic"] = media
            else:
                frames = media.get("frames", [])
                details["timestamps"] = [frame["timestamp_seconds"] for frame in frames]
                details["urlChars"] = sum(len(frame["image_url"]) for frame in frames)
                details["urlChars"] += len(media.get("audio", {}).get("audio_url", ""))
                data_chars += details["urlChars"]
            report["reads"].append(details)
            if data_chars > 48 * 1024 * 1024:
                report["status"] = "media-limit"
                report["elapsedMs"] = round((perf_counter() - started) * 1000, 2)
                return report
            history.append(item)
    report["elapsedMs"] = round((perf_counter() - started) * 1000, 2)
    return report
