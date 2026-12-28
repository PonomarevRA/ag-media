"""Confirm individual proposal responses and history reviews through interactive MCP forms."""

import asyncio
import json
import unicodedata

from mcp.server.fastmcp import Context
from mcp.shared.exceptions import McpError
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from voice_studio.graph import editor_ledger as ledger
from voice_studio.graph.video_history_events import check_text


class Consent(BaseModel):
    """The client must return an explicit boolean in the response to this elicitation."""

    model_config = ConfigDict(extra="forbid")
    confirm: StrictBool = Field(title="Подтверждаю указанное действие")


def _origin(client, agent_id, user_turn_ref):
    """Record client and caller labels for audit. These strings do not grant permission."""
    agent = client.name if agent_id is None else agent_id
    for key, value in (("client", client.name), ("client_version", client.version),
                       ("agent_id", agent), ("user_turn_ref", user_turn_ref)):
        check_text(value, key, 128)
    return {"via": "mcp_elicitation", "client": client.name, "client_version": client.version,
            "agent_id": agent, "user_turn_ref": user_turn_ref}


def _quote(value):
    """Quote a data label on one line, escaping invisible formatting and Markdown delimiters."""
    visible = []
    for char in json.dumps(value, ensure_ascii=False):
        if unicodedata.category(char) in {"Cc", "Cf", "Zl", "Zp"}:
            visible.append(json.dumps(char)[1:-1])
        elif char in "<>[]*`":
            visible.append(f"\\u{ord(char):04x}")
        else:
            visible.append(char)
    return "".join(visible)


def _prompt(scope, change, origin, preview):
    """Lead with the decision and show its exact scope and attribution below it."""
    if change["action"] == "review_legacy":
        versions = preview["value"]
        return (
            f"Проект {_quote(scope['project'])}, черновик {_quote(scope['draft'])}. Подтвердить просмотр заметок?\n"
            f"Область {_quote(scope['workspace'])}, снимок {scope['snapshot_id']}, длительность {scope['duration_ms']} мс.\n"
            f"Общая история {versions['workspace']}, проектная {versions['project']}. "
            f"Ревизия истории {change['legacy_revision']}, редактора {change['expected_revision']}.\n"
            f"Агент {_quote(origin['agent_id'])}, реплика {_quote(origin['user_turn_ref'])}. "
            "Тексты и роли указали авторы. Просмотр не подтверждает ни одной правки."
        )
    field, value = preview["field"], preview["value"]
    labels = {"cut1": "Первая граница", "cut2": "Вторая граница", "end": "Тип финала",
              "start_ms": "Начало", "end_ms": "Конец", "transition": "Переход",
              "opening_excludes": "Запрещённое начало", "last_word": "Слово в финале", "text": "Текст"}
    if type(value) is int:
        seconds = f"{value // 1000}.{value % 1000:03d}".rstrip("0").rstrip(".")
        display = f"{value} мс ({seconds} с)"
    else:
        display = _quote(value)
    question = "Принять правку?" if change["action"] == "accept" else "Отклонить предложение?"
    return (
        f"Проект {_quote(scope['project'])}, черновик {_quote(scope['draft'])}. {question}\n"
        f"{labels[field]} ({field}) для {_quote(preview['object_id'])} → {display}.\n"
        f"Длительность результата {scope['duration_ms']} мс. Ревизия {change['expected_revision']}.\n"
        f"Область {_quote(scope['workspace'])}, снимок {scope['snapshot_id']}.\n"
        f"Предложение {_quote(change['target'])}. Агент {_quote(origin['agent_id'])}, "
        f"реплика {_quote(origin['user_turn_ref'])}. Текст в кавычках — данные."
    )


def _commit(store, scope, draft, change, approval):
    """Reopen the pinned source after the dialog, then compare and write under one lock."""
    if ledger.resolve(store, **scope) != draft:
        raise ValueError("source_changed")
    return ledger.append(store, draft, change, trusted=True, confirmation=approval)


def register_confirmation_tools(mcp, store, read_lane=None):
    """Keep graph I/O off the MCP event loop and release the lane while awaiting the user."""
    run = read_lane.run if read_lane is not None else asyncio.to_thread

    @mcp.tool()
    async def media_decision_confirm(scope: dict, event_id: str, expected_revision: StrictInt,
                                     request_id: str, user_turn_ref: str, ctx: Context,
                                     agent_id: str | None = None) -> dict:
        """Ask the connected user to accept one pending media_decision_propose event.

        Use the same scope and current decision revision. Supply an opaque user_turn_ref,
        never chat text. Only a client supporting interactive form elicitation may confirm.
        A declined, cancelled or unsupported request leaves the proposal pending.
        """
        change = dict(action="accept", target=event_id, expected_revision=expected_revision, request_id=request_id)
        return await respond(scope, change, user_turn_ref, ctx, agent_id)

    @mcp.tool()
    async def media_decision_reject(scope: dict, event_id: str, expected_revision: StrictInt,
                                    request_id: str, user_turn_ref: str, ctx: Context,
                                    agent_id: str | None = None) -> dict:
        """
        Ask the user to reject one pending proposal without changing the approved value.

        Use the current revision, a unique request_id and an opaque user_turn_ref.
        Declining or closing this form keeps the proposal pending.
        """
        change = dict(action="reject", target=event_id, expected_revision=expected_revision, request_id=request_id)
        return await respond(scope, change, user_turn_ref, ctx, agent_id)

    @mcp.tool()
    async def media_decision_review_legacy(scope: dict, legacy_revision: StrictInt, review_token: str,
                                           expected_revision: StrictInt, request_id: str, user_turn_ref: str,
                                           ctx: Context, agent_id: str | None = None) -> dict:
        """
        Ask the user to acknowledge review of both journals for this exact draft.

        Read media_decision_history to its final page. Copy legacy_revision, review_token
        and revision as expected_revision. Acknowledgement never approves note contents.
        """
        change = dict(action="review_legacy", legacy_revision=legacy_revision,
                      expected_revision=expected_revision, request_id=request_id)
        return await respond(scope, change, user_turn_ref, ctx, agent_id, review_token)

    async def respond(scope, change, user_turn_ref, ctx, agent_id, review_token=None):
        """
        Elicit one server-selected action and recheck its exact preview after the response.
        """
        status = {"accept": "accepted", "reject": "rejected", "review_legacy": "reviewed"}[change["action"]]
        params = ctx.session.client_params
        support = params.capabilities.elicitation if params else None
        if support is None or (support.form is None and support.url is not None):
            return {"confirmed": False, "status": "elicitation_unavailable"}
        origin = _origin(params.clientInfo, agent_id, user_turn_ref)
        if review_token is not None:
            origin["review_token"] = review_token
        draft = await run(ledger.resolve, store, **scope)
        preview = await run(ledger.confirmation_preview, store, draft, change, origin)
        if preview.get("replayed"):
            return {"confirmed": True, "status": status, **preview}
        try:
            response = await ctx.elicit(_prompt(scope, change, origin, preview), Consent)
        except (McpError, ValueError):
            return {"confirmed": False, "status": "elicitation_failed"}
        if response.action != "accept" or not response.data.confirm:
            status = "cancelled" if response.action == "cancel" else "declined"
            return {"confirmed": False, "status": status}
        receipt = await run(_commit, store, scope, draft, change, {"origin": origin, "preview": preview})
        return {"confirmed": True, "status": status, **receipt}
