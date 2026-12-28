"""Build a disposable local Mac candidate beside the original, never in the installed tree."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from build_native import build_nano_metal, copy_sources, run
from check_studio import inspect_bundle


def stage(source, base, output, revision):
    """Refresh Studio sources and rebuild paired native assets while retaining a pinned local SDK."""
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(base.resolve()):
        raise ValueError("Choose a new candidate path outside the original app")
    resources = base / "Contents/Resources"
    build = json.loads((resources / "local-build.json").read_text())
    if not build.get("sdkRevision"):
        raise ValueError("Expected a versioned local SDK base")
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        work = Path(folder)
        candidate = work / base.name
        shutil.copytree(base, candidate, symlinks=True)
        target = candidate / "Contents/Resources"
        # Keep the SDK but exclude stale Python modules and assets from the previous version.
        (target / "studio").rename(work / "old")
        copy_sources(source, target / "studio", existing_sdk=work / "old/ag_container")
        build_nano_metal(source, target, work)
        build["studioRevision"] = revision
        (target / "local-build.json").write_text(json.dumps(build, indent=2) + "\n")
        run(["codesign", "--force", "--deep", "--sign", "-", candidate])
        run(["codesign", "--verify", "--strict", "--deep", candidate])
        report = inspect_bundle(source, candidate, revision=revision, sdk_revision=build["sdkRevision"],
                                require_metal=True)
        candidate.rename(output)
        return report


def main():
    """Read a committed checkout so the reported revision and staged files cannot drift."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("Local AppKit staging requires macOS")
    repo = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder)
        # Only copy tracked files from the requested commit, even during parallel pilot work.
        with tempfile.TemporaryFile() as archive:
            subprocess.run(["git", "archive", "--format=tar", revision], check=True, cwd=repo, stdout=archive)
            archive.seek(0)
            with tarfile.open(fileobj=archive) as tracked:
                tracked.extractall(source, filter="data")
        print(json.dumps(stage(source, options.base, options.output, revision), sort_keys=True))


if __name__ == "__main__":
    main()
