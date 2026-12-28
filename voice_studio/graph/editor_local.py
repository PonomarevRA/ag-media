"""Interactive workstation entry point for one local editorial decision."""

import argparse
import json
from pathlib import Path
import sys

from voice_studio.graph.editor_ledger import append, resolve, table, transaction
from voice_studio.graph.media_graph_store import MediaGraphStore


def main():
    """Require a terminal confirmation of exact data. Input JSON is untrusted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph_root", type=Path)
    parser.add_argument("request", type=Path, help="JSON with scope and change")
    args = parser.parse_args()
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("Use a local interactive terminal")
    request = json.loads(args.request.read_text(encoding="utf-8"))
    store = MediaGraphStore(args.graph_root)
    draft = resolve(store, **request["scope"])
    print(json.dumps(request, ensure_ascii=True, sort_keys=True, indent=2))
    if "target" in request["change"]:
        with transaction(store) as db:
            if not table(db, "editor_events"):
                parser.error("Unknown target")
            target = db.execute("SELECT payload FROM editor_events WHERE scope=? AND event_id=?",
                                (draft.key, request["change"]["target"])).fetchone()
            if not target:
                parser.error("Unknown target")
            print("Target:", target[0])
    if input("Apply to this local draft? Type APPLY: ") != "APPLY":
        return
    print(json.dumps(append(store, draft, request["change"], trusted=True)))


if __name__ == "__main__":
    main()
