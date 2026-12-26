"""Resumable, integrity-checked Studio installs for the pinned MLX voice packs."""

from hashlib import file_digest
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory

from voice_paths import MODELS_DIR
from voice_studio.mods.model_source import fetch_pinned
from voice_studio.synthesis.commercial_voice import REVISIONS
from .voice_pins import FILES


def tokenizer_cache(root, folder, revision):
    """MLX Audio resolves S3TokenizerV2 offline by repository name, without a revision."""
    cache = root / "hub" / "models--mlx-community--S3TokenizerV2"
    snapshot = cache / "snapshots" / revision
    snapshot.mkdir(parents=True, exist_ok=True)
    for filename in ("config.json", "model.safetensors"):
        link = snapshot / filename
        target = Path(relpath(folder / filename, snapshot))
        if link.is_symlink() and link.readlink() == target:
            continue
        # The offline loader reads this snapshot, not the verified pack directly.
        with TemporaryDirectory(dir=snapshot) as temp:
            replacement = Path(temp) / filename
            replacement.symlink_to(target)
            replacement.replace(link)
    refs = cache / "refs"
    refs.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=refs) as temp:
        ref = Path(temp) / "main"
        ref.write_text(revision)
        ref.replace(refs / "main")


def _verified(path, size, digest):
    """Count a previously installed or staged file only after rechecking its contents."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == digest


def _stage(root, name, filename, report):
    """Reuse old Studio files, including verified assets from an interrupted Hub snapshot."""
    repo, revision = REVISIONS[name]
    size, digest = FILES[name][filename]
    target = root / name / filename
    staged = root / f".{name}-{revision}" / filename
    for path in (target, staged):
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unexpected model path")
    if _verified(target, size, digest):
        return None
    staged.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not _verified(staged, size, digest):
        partial = staged.with_name(filename.split("/")[-1] + ".part")
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        fetch_pinned(url, partial, size, digest, report)
        partial.replace(staged)
    return staged, target


def install_voice(key, progress):
    """Measure aggregate bytes across files and expose entry points only after verification."""
    root = MODELS_DIR / "commercial"
    names = ("s3tokenizer", "chatterbox") if key == "chatterbox" else (key,)
    total = sum(size for name in names for size, _ in FILES[name].values())
    completed = 0
    changes = []
    for name in names:
        for filename, (size, _) in FILES[name].items():
            def report(count, declared):
                """The total stays fixed even when a CDN omits its response length."""
                progress("transfer", completed + count, total, f"{name}/{filename}")

            report(0, size)
            item = _stage(root, name, filename, report)
            if item:
                changes.append(item)
            report(size, size)
            completed += size

    progress("publishing", total, total)
    for staged, target in sorted(changes, key=lambda pair: pair[1].name == "config.json"):
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        staged.replace(target)
    if "s3tokenizer" in names:
        tokenizer_cache(root, root / "s3tokenizer", REVISIONS["s3tokenizer"][1])
