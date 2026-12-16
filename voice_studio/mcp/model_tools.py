"""Separate model imports and evaluations from settings and interactive MCP requests."""

from typing import Literal

from voice_studio.core.mcp_lanes import AsyncWorkLane
from voice_studio.mod_api import mod_operation


def register_model_tools(mcp, studio):
    """Return bounded lanes to the session owner for cleanup on disconnect."""
    installs = AsyncWorkLane("model-installs")
    evaluations = AsyncWorkLane("model-comparison")

    @mcp.tool()
    @installs.offload
    def media_models_packages(installGroup: str | None = None) -> dict:
        """Read Studio's bundled install groups and progress. Supply installGroup to start that download."""
        body = {"id": installGroup} if installGroup is not None else None
        return studio.request("model-install", "ru", body)

    @mcp.tool()
    @installs.offload
    def media_models_install(id: str, capability: str, path: str | None = None, repo: str | None = None,
                             revision: str | None = None, filename: str | None = None,
                             sha256: str | None = None) -> dict:
        """Import one local file or a public Hugging Face repo/filename with required SHA-256.

        Use a fresh id. Supports speech.asr (Whisper GGML) and compatible single-file ONNX
        resources for vision.objects, vision.faces, vision.face-embedding, vision.expressions,
        vision.depth and speech.embedding-resource. Review before enabling with media_mods_enable.
        """
        return mod_operation("install", {"id": id, "capability": capability, "path": path, "repo": repo,
                                         "revision": revision, "filename": filename, "sha256": sha256})

    @mcp.tool()
    @evaluations.offload
    def media_models_compare(capability: Literal["speech.asr", "vision.ocr", "synthesis.tts",
                                                 "audio.denoise", "vision.objects", "vision.depth"],
                             candidates: list[dict], source: str, reference: str, language: str = "en",
                             referenceText: str | None = None, repeats: int = 1) -> dict:
        """Compare 2–6 enabled {id, modelId?} on a local clip or image, preserving settings.

        Reference is expected text. TTS uses source voice, referenceText transcript of that voice
        and reference as script. A fixed ASR scores generated or cleaned speech. Reports WER
        and median time. TTS also reports speakerCosine and speakerEncoder when available.
        Higher cosine indicates closer embeddings. It does not affect the WER ranking.
        For objects use comma-separated expected labels for count-aware F1
        or [] for no objects. For depth, reference is a matching grayscale PNG (white is near).
        For Russian ASR a candidate may specify capability="speech.asr.ru". Repeats 1–3.
        """
        from voice_studio.mods.benchmark import compare_models
        from voice_studio.mod_runtime import registry
        return compare_models(registry(), capability, candidates, source, reference, language=language,
                              reference_text=referenceText, repeats=repeats)

    return installs, evaluations
