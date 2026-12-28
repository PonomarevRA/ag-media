"""Source-clock editing evidence for external models. Never infer audience reactions."""
import json

from voice_studio.graph.agent_boundaries import inspect_cuts
from voice_studio.graph.agent_evidence import snapshot_info

TRACKS = ('utterance', 'text_observation', 'audio_music', 'audio_background', 'audio_intonation', 'pause')


def _tracks(db, start, end):
    """Bound the side tracks independently of the shots. Repeated text cannot crowd out voice."""
    result = {}
    for kind in TRACKS:
        rows = db.execute("""SELECT id,start_ms,end_ms FROM nodes WHERE kind=?
            AND start_ms<? AND (end_ms>? OR start_ms>=?)
            ORDER BY start_ms,seq LIMIT 25""", (kind, end, start, start)).fetchall()
        if rows:
            result[kind] = {"nodes": [list(r) for r in rows[:24]], "more": len(rows)>24}
    return result


def _shot(row, voice):
    """Preserve real boundaries across window edges. Speech overlap is temporal only."""
    begin, finish = row['start_ms'], row['end_ms']
    shot = dict(nodeId=row['id'], startMs=begin, endMs=finish, status='candidate',
                voice=[key for key, start, end in voice if start < finish and end > begin])
    mood = json.loads(row['data']).get('moodbook') or {}
    anchor = mood.get('representativeMs')
    if type(anchor) is int and begin <= anchor < finish:
        shot['representativeMs'] = anchor
    return shot


def edit_map(store, snapshot_id, start_ms, end_ms, verify=False):
    """Give the caller references and optional short-window checks, keeping disputed cuts visible."""
    result = snapshot_info(store, snapshot_id, start_ms, end_ms, 'edit')
    with store.database(snapshot_id) as db:
        records = db.execute("""SELECT id,start_ms,end_ms,data FROM nodes
            WHERE kind='shot' AND start_ms<? AND end_ms>?
            ORDER BY start_ms,seq LIMIT 121""", (end_ms,start_ms)).fetchall()
        tracks = _tracks(db, start_ms, end_ms)
    if len(records) > 120:
        raise ValueError("Shorten the request to at most 120 shots.")
    voice = tracks.get('utterance', {}).get('nodes', [])
    shots = [_shot(row, voice) for row in records]
    result.update(shots=shots, tracks=tracks, trackColumns=['nodeId', 'startMs', 'endMs'],
                  alignment='temporal-only', check='not-requested')
    if verify:
        result['check'] = inspect_cuts(store, snapshot_id, start_ms, end_ms, shots)
    return result
