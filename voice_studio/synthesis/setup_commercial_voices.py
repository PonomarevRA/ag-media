"""Install exact checkpoint revisions after creating the MLX audio environment."""

from os.path import relpath
import sys

from huggingface_hub import snapshot_download

from voice_studio.synthesis.commercial_voice import MODELS, REVISIONS
from voice_paths import MODELS_DIR

MODEL_ROOT = MODELS_DIR / "commercial"


def install_omnivoice(repo, revision, folder):
    """Keep resumable downloads outside the live model until all hashes match."""
    from voice_studio.synthesis.omnivoice import ARTIFACTS, verify_weights

    staging = folder.with_name(f".omnivoice-{revision}")
    files = [*ARTIFACTS, "README.md", "audio_tokenizer/LICENSE", "audio_tokenizer/README.md",
             "chat_template.jinja"]
    snapshot_download(repo_id=repo, revision=revision, local_dir=staging, allow_patterns=files)
    verify_weights(staging)
    # Publish the entry point last so a new installation never advertises half a model.
    for name in sorted(files, key=lambda item: item == "config.json"):
        target = folder / name
        target.parent.mkdir(exist_ok=True, parents=True)
        (staging / name).replace(target)


def install(models=None):
    """Stage only inference assets and prepare the dependency's offline cache."""
    for name in REVISIONS if models is None else models:
        repo, revision = REVISIONS[name]
        folder = MODEL_ROOT / name
        if name == "omnivoice":
            install_omnivoice(repo, revision, folder)
            continue
        patterns = ["*.json", "*.safetensors", "*.txt", "README.md", "LICENSE*"]
        snapshot_download(repo_id=repo, revision=revision, local_dir=folder, allow_patterns=patterns)
        if name == "s3tokenizer":
            # MLX Audio 0.6.5 resolves this model by repository name without a revision argument.
            cache = MODEL_ROOT / "hub" / "models--mlx-community--S3TokenizerV2"
            snapshot = cache / "snapshots" / revision
            snapshot.mkdir(parents=True, exist_ok=True)
            for filename in ("config.json", "model.safetensors"):
                link = snapshot / filename
                if not link.exists():
                    if link.is_symlink():
                        link.unlink()
                    link.symlink_to(relpath(folder / filename, snapshot))
            refs = cache / "refs"
            refs.mkdir(exist_ok=True)
            (refs / "main").write_text(revision)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        name = sys.argv[1]
        if name not in MODELS or len(sys.argv) != 2:
            raise SystemExit("Choose one of " + ", ".join(MODELS))
        install(("chatterbox", "s3tokenizer") if name == "chatterbox" else (name,))
    else:
        install()
