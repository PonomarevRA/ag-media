"""Model variants use the provider's normal settings, snapshot and cache identity."""

from .schema import identifier


def model_choices(manifest, settings):
    """Project manifest labels and effective values without importing any provider."""
    result = {}
    for declaration in manifest["capabilities"]:
        key = declaration.get("modelSetting")
        if not key:
            continue
        schema = manifest["settingsSchema"]["properties"][key]
        labels = schema.get("enumLabels", schema["enum"])
        result[declaration["id"]] = {
            "modelId": settings[key],
            "choices": [{"id": value, "name": label} for value, label in zip(schema["enum"], labels)],
        }
    return result


def model_catalog(catalog, capability=None):
    """Return a compact provider index for agents, without exposing other settings or local paths."""
    if capability is not None:
        identifier(capability, "capability")
    selections = catalog["selections"]
    providers = []
    for row in catalog["mods"]:
        manifest = row.get("manifest", {})
        for declaration in manifest.get("capabilities", []):
            name = declaration["id"]
            if declaration["kind"] != "provider" or capability is not None and name != capability:
                continue
            provider = {"capability": name, "id": row["id"], "name": manifest["name"],
                        "origin": row["origin"], "enabled": row["enabled"], "status": row["status"],
                        "selected": selections.get(name) == row["id"]}
            if row["origin"] == "builtin":
                provider["artifactReady"] = manifest.get("availability", {}).get("ready")
            provider.update(row.get("modelChoices", {}).get(name, {}))
            providers.append(provider)
    return {"revision": catalog["revision"], "providers": providers, "truncated": catalog["truncated"],
            "selections": {k: v for k, v in selections.items() if capability is None or k == capability}}
