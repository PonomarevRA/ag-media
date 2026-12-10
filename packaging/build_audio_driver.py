#!/usr/bin/env python3
"""Build a local macOS HAL driver installer without changing the system."""

import argparse
import plistlib
import shutil
import subprocess
import tempfile
from pathlib import Path


REVISION = "633e0f70203edd87d320fc5a3cae901e1363aac5"
NAME = "AGMediaVirtualAudio"
IDENTIFIER = "ag.media.studio.virtual-audio"
FACTORY = "85F0D2D3-C5E8-4309-9150-A54D287ED11D"
PLUGIN_TYPE = "443ABAB8-E7B3-491A-B985-BEB9187030DB"


def run(*arguments: str | Path) -> None:
    """Run a macOS build tool and propagate a failing exit status."""
    subprocess.run(arguments, check=True)


def build(aspl: Path, work: Path, output: Path) -> None:
    """Compile the pinned sources, sign the bundle and produce an admin-installable pkg."""
    revision = subprocess.check_output(["git", "-C", aspl, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"libASPL checkout must be at {REVISION}, found {revision}")
    if output.exists():
        raise FileExistsError(output)
    version = "1.0"
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
    source = Path(__file__).resolve().parent / "audio-driver"
    run("cmake", "-S", source, "-B", work, f"-DASPL_SOURCE={aspl}", f"-DCMAKE_OSX_SYSROOT={sdk}",
        "-DCMAKE_OSX_DEPLOYMENT_TARGET=13.0", "-DCMAKE_BUILD_TYPE=Release")
    run("cmake", "--build", work, "--parallel", "4")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ag-media-hal-", dir=work) as temporary:
        root = Path(temporary)
        bundle = root / f"{NAME}.driver"
        contents = bundle / "Contents"
        (contents / "MacOS").mkdir(parents=True)
        (contents / "Resources").mkdir()
        shutil.copy2(work / NAME, contents / "MacOS" / NAME)
        info = {
            "CFBundleExecutable": NAME,
            "CFBundleIdentifier": IDENTIFIER,
            "CFBundleName": NAME,
            "CFBundlePackageType": "BNDL",
            "CFBundleShortVersionString": version,
            "CFBundleVersion": version,
            "CFPlugInFactories": {FACTORY: "AGMediaAudioDriverFactory"},
            "CFPlugInTypes": {PLUGIN_TYPE: [FACTORY]},
            "LSMinimumSystemVersion": "13.0",
            "sandboxSafe": True,
        }
        (contents / "Info.plist").write_bytes(plistlib.dumps(info))
        for license in ("LICENSE", "LICENSE.apple2012", "LICENSE.apple2020"):
            shutil.copy2(aspl / license, contents / "Resources" / f"libASPL-{license}.txt")
        run("/usr/bin/codesign", "--force", "--sign", "-", bundle)
        run("/usr/bin/codesign", "--verify", "--strict", bundle)
        run("/usr/bin/pkgbuild", "--root", root, "--ownership", "recommended",
            "--install-location", "/Library/Audio/Plug-Ins/HAL", "--identifier", IDENTIFIER,
            "--version", version, output)


def main() -> None:
    """Use explicit paths so build output remains separate from installed drivers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aspl", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    build(options.aspl.resolve(strict=True), options.work.resolve(), options.output.resolve())


if __name__ == "__main__":
    main()
