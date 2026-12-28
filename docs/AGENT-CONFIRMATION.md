# Confirm a proposed edit in the agent conversation

1. Propose one field with `media_decision_propose`. A cut uses milliseconds on the output clock.
2. Call `media_decision_proposals` with the same scope. A new agent can recover the queue after a restart. Pick the exact event ID, object, field and value. Refresh stale or outdated items before accepting them.
3. Call `media_decision_confirm` to accept the proposal or `media_decision_reject` to dismiss it. Both operations show the action in a confirmation form. Supply the current revision and the exact event ID. Use an opaque turn reference, never a conversation excerpt. Keep the request ID for retries.

```json
{
  "scope": {
    "workspace": "room",
    "project": "route",
    "draft": "draft",
    "duration_ms": 15000,
    "snapshot_id": "0123456789abcdef0123456789abcdef"
  },
  "event_id": "abcdef0123456789abcdef0123456789",
  "expected_revision": 1,
  "request_id": "approval-001",
  "user_turn_ref": "turn-12",
  "agent_id": "editor"
}
```

Replace the sample IDs with the actual values. The connected MCP host must show the form to the user. It must send an accepted response containing the boolean `confirm=true` only after explicit agreement. The server trusts that host to relay the user's decision. A host that automatically answers forms cannot establish human consent. The optional agent label defaults to the client's name. Client metadata, agent labels and turn references are attribution only.

`confirmed=true` acknowledges the action shown on the form. A `rejected` response removes that one pending proposal and preserves the approved value. Read context again before validating the entire edit. The ledger stores the client name and version, agent, turn reference and elicitation method in the same row as the approval. An exact retry returns the existing receipt without a second form. A changed request, superseded decision or stale preview fails. Refresh context before trying a new decision.

On `declined`, `cancelled`, `elicitation_failed` or `elicitation_unavailable` the proposal stays pending. A client without form support can still propose and inspect changes. Continue from an interactive MCP client for confirmation. Caller-supplied role or trust flags cannot approve an edit.

## Two independent page streams

Follow `next` in `media_decision_context` until `remaining=0` for approved values. The first page also previews pending proposals. Continue that preview by passing `proposals_next` as `cursor` to `media_decision_proposals`, or start the queue separately without a cursor. Actionable items come first. `proposals_remaining` counts unread proposals. Refresh after a change to the draft, plan or history. Cursors work across a restart for the same version.

Both tools limit the entire compact UTF-8 JSON value to `budget` bytes (1024–65536, default 8192). The JSON-RPC transport wrapper is separate. Older context clients can still set 64–1023 bytes for the prompt `text`, with a 1024-byte JSON limit. If the first required row cannot fit, pass `retry` as the cursor and raise the budget to at least `minimum_bytes`. An incomplete page cannot validate an edit.

## Review earlier notes without approving edits

For new project notes, pass the same `project` to `media_history_record` and `media_history_recall`. Use that journal's own `revision` for writes. Each project has an independent sequence of revisions, request IDs and reply targets for the same workspace and original. Omitting `project` keeps the original shared workspace journal. Existing entries stay there with their original role, source, status and snapshot ID.

Shared notes are visible and advisory. Only unreviewed project notes block validation in that project. Each draft, snapshot and output duration needs its own acknowledgement. A review saved by an older version covers only the shared journal. No note supplies an approved editorial field.

1. Call `media_decision_history(scope)`. Follow `next` as `cursor` until `remaining=0`. Read all shared entries first and then the selected project's entries, 1–40 per call. The `journal` field identifies the stream. Recheck any evidence from other snapshots.
2. Pass the last page's `review_token`, `legacy_revision`, and `revision` as `expected_revision` to `media_decision_review_legacy`. Use the same `scope`, a new `request_id`, and an opaque `user_turn_ref`. The combined `legacy_revision` counts both streams. Use it only for the draft review and trace operations.
3. The interactive form shows both journal revisions. Only an explicit confirmation records a review. Closing it leaves the history pending. If another event arrived, restart the read and confirm the new version. Read `media_decision_context` again to check `history.reviewed` and any remaining problems.
