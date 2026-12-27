"""Handle model and mod management after same-origin admission."""

import json

from voice_studio.mod_api import mod_operation
from voice_studio.mods import ModError


def read_models(handler, path, operation=mod_operation):
    """
    Return True after responding to a model or mod inventory path via handler.

    Only known read routes can invoke a mod operation.
    """
    if path == "/api/model-import-progress":
        handler.reply(200, handler.server.model_import.read())
    elif path == "/api/model-install":
        handler.reply(200, handler.server.model_installs.inventory())
    elif path == "/api/mods/pipeline":
        handler.reply(200, operation("pipeline"))
    elif path == "/api/mods/contracts":
        handler.reply(200, operation("contracts"))
    elif path == "/api/mods/models":
        handler.reply(200, operation("models"))
    elif path == "/api/mods":
        handler.reply(200, operation("list"))
    else:
        return False
    return True


def install_model(handler):
    """
    Start or cancel one model install and reply with the new inventory via handler.

    Reject ambiguous payloads with ValueError before changing job state.
    """
    payload = json.loads(handler.body(1024))
    if isinstance(payload, dict) and set(payload) == {"id", "cancel"} and payload["cancel"] is True:
        handler.server.model_installs.cancel(payload["id"])
    elif isinstance(payload, dict) and set(payload) == {"id"}:
        handler.server.model_installs.start(payload["id"])
    else:
        raise ValueError("Выберите набор моделей.")
    handler.reply(202, handler.server.model_installs.inventory())


def update_mod(handler, path, operation=mod_operation):
    """
    Apply one bounded modification selected by path with the provided mod operation.

    A failed operation returns a truncated validation error through handler.
    """
    try:
        data = json.loads(handler.body(256 * 1024))
        command = path.rsplit('/', 1)[1]
        if command == "install":
            handler.reply(200, handler.server.model_import.run(data))
        else:
            handler.reply(200, operation(command, data))
    except (ModError, ValueError, TypeError) as exc:
        handler.reply(400, {'error': str(exc)[:500]})
