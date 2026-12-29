"""Build an independent macOS AppKit application with a real bundled Python interpreter."""

import argparse
from hashlib import file_digest, sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from zipfile import ZipFile


def run(arguments):
    """Run fixed local build tools with literal path boundaries and visible failures."""
    subprocess.run([str(value) for value in arguments], check=True)


def copy_agent_skills(source, destination):
    """Copy only allowlisted skill resources, excluding all local project memory."""
    profile = json.loads((source / "packaging/export-profiles.json").read_text())
    for name in profile["common"]["files"]:
        if not isinstance(name, str) or not name.startswith("skills/"):
            continue
        relative = Path(name)
        if relative.is_absolute() or any(part.startswith(".") for part in relative.parts):
            raise ValueError("Invalid bundled skill path")
        item = source / relative
        if any(entry.is_symlink() for entry in (item, *(source / parent for parent in relative.parents))):
            raise ValueError("Bundled skill path cannot contain a symlink")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)


# This local input is excluded from Git and both source exports.
SDK_WHEEL = "ag_container_sdk-0.2.0a8-py3-none-any.whl"
OBSERVED_WHEEL = "ag_container_sdk-0.2.0a7-py3-none-any.whl"
LEGACY_WHEEL = "ag_container_sdk-0.2.0a6-py3-none-any.whl"
LEGACY_SHA256 = "1c95a8af1ee30f0a18dce938adfa2db762f15cb3f9c8fc3102465032b2ea02ad"
OBSERVED_SHA256 = "68d70c6c3ef70b4f9806047010e0181126b7eb7a6c6644e5dd4760141ebb9102"
SDK_SHA256 = "3658d1afb6ed1bc69cfdcf2aa06ca5dc1bf89daf090a85ca7f67dc780b15f983"
LEGACY_MODULES = ("resident", "resident_batch", "adaptive", "adaptive_regions", "tensor_store")
OBSERVED_MODULES = (*LEGACY_MODULES, "observed")
SDK_MODULES = (*OBSERVED_MODULES, "launch")


def sdk_wheel(source):
    """Use the pinned local build input unless an explicit path or opt-out is supplied."""
    override = os.getenv("AG_MEDIA_BUNDLE_SDK_WHEEL")
    if override == "off":
        return None
    if override:
        return Path(override)
    directory = source.resolve() / "build" / "ag-container"
    for filename in (SDK_WHEEL, OBSERVED_WHEEL, LEGACY_WHEEL):
        path = directory / filename
        if not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("The local ag-container wheel must stay inside the build directory")
        return path
    return None


def bundle_container_sdk(destination, wheel):
    """Copy only the modules qualified for this private SDK revision."""
    if not wheel:
        return
    path = Path(wheel)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Expected an absolute AG Media SDK wheel path")
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
        releases = {
            SDK_SHA256: ("0.2.0a8", SDK_MODULES),
            OBSERVED_SHA256: ("0.2.0a7", OBSERVED_MODULES),
            LEGACY_SHA256: ("0.2.0a6", LEGACY_MODULES),
        }
        if digest not in releases:
            raise ValueError("Unexpected ag-container SDK wheel digest")
        version, modules = releases[digest]
        with ZipFile(source) as archive:
            target = destination / "ag_container"
            target.mkdir()
            # The full client also imports the Linux/Docker command launcher.
            (target / "__init__.py").write_text(f'"""AG Media private worker SDK {version}."""\n')
            for module in modules:
                filename = module + ".py"
                (target / filename).write_bytes(archive.read("ag_container/" + filename))


def bundle_workers(source, destination):
    """Include the reviewed Studio modules only. Never copy an entire SDK checkout."""
    manifest = json.loads((source / "packaging/container-runtime.json").read_text())
    package = destination / "ag_container"
    package.mkdir()
    for name, digest in manifest["sha256"].items():
        if not name.isidentifier():
            raise ValueError("Invalid AG Container module name")
        if os.name != "posix" and name in {"resident", "resident_batch", "observed"}:
            continue
        worker = source / "workers/ag_container" / (name + ".py")
        if worker.is_symlink() or not worker.is_file():
            raise ValueError(f"Missing AG Container module {name}")
        data = worker.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected AG Container module {name}")
        (package / worker.name).write_bytes(data)
    (package / "__init__.py").write_text('"""AG Container workers for Studio."""\n')
    (package / "VERSION").write_text(manifest["version"] + "\n")
    probe = source / "packaging/check_container_runtime.py"
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([sys.executable, "-I", "-B", "-S", probe.resolve(), destination.resolve()],
                       cwd=work, check=True, timeout=45)


def copy_sources(source, destination, *, existing_sdk=None):
    """Copy the finite application source/assets, excluding every data, engine and model directory."""
    destination.mkdir(parents=True)
    for name in ("ag_media_studio.py", "ag_media_studio_mcp.py", "server.py", "voice_mcp.py", "voice_paths.py",
                 "voice_studio/builtin_mods/catalog.yaml", "adapters/ag_media_trial.py",
                 "adapters/ag_media_video.py", "docs/MCP-TOOLS.md", "docs/MODEL-PROVIDERS.md",
                 "docs/VOICE-SYNTHESIS-JOURNEY.md"):
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, destination / name)
    for directory in ("voice_studio", "web", "docs/wiki"):
        root = source / directory
        for item in root.rglob("*"):
            if item.is_file() and not item.is_symlink() and "__pycache__" not in item.parts and item.suffix in {".py", ".json", ".js", ".css", ".html", ".svg", ".md", ".png", ".ico", ".swift"}:
                target = destination / item.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
    copy_agent_skills(source, destination)
    # Neither a developer wheel nor an existing installation can leak into a release.
    public = os.getenv("GITHUB_ACTIONS") == "true" or os.getenv("AG_MEDIA_PUBLIC_BUILD") == "1"
    if public and existing_sdk is not None:
        raise ValueError("Public packages cannot import a local SDK")
    if existing_sdk is not None:
        shutil.copytree(existing_sdk, destination / "ag_container", symlinks=True)
    elif not public and (wheel := sdk_wheel(source)):
        bundle_container_sdk(destination, wheel)
    else:
        bundle_workers(source, destination)
    # A local Studio refresh can preserve the provider library from its base.
    # Keep its shader even if the overlay copies only source assets.
    if sys.platform == "darwin" and (destination / "ag_container/resident.py").is_file():
        provider = Path("voice_studio/vision/metal_nano")
        (destination / provider).mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / provider / "prefix.metal", destination / provider / "prefix.metal")
    for name in ("project.json", "THIRD-PARTY.md", "THIRD_PARTY_NOTICES.md", "LICENSE"):
        if (source / name).is_file():
            shutil.copy2(source / name, destination / name)


def normalize_runtime(destination, version, installed_prefix):
    """Remove installation metadata using loader/configuration APIs, preserving relocatable behavior."""
    library = destination / "lib" / ("libpython" + version + ".dylib")
    run(["/usr/bin/install_name_tool", "-id", "@rpath/" + library.name, library])
    marker = "__AG_BUNDLED_PYTHON_PREFIX__"
    for config in (destination / "lib" / ("python" + version)).glob("_sysconfigdata_*.py"):
        text = config.read_text()
        if installed_prefix not in text:
            continue
        text = text.replace(installed_prefix, marker)
        # uv's generated installation configuration records its current prefix.
        # Restore those values from this interpreter at import, after relocation.
        text += "\n# ag-media-studio: resolve copied installation paths after bundle relocation.\nimport sys as _ag_sys\nfor _ag_key, _ag_value in tuple(build_time_vars.items()):\n    if isinstance(_ag_value, str):\n        build_time_vars[_ag_key] = _ag_value.replace('" + marker + "', _ag_sys.base_prefix)\ndel _ag_sys, _ag_key, _ag_value\n"
        config.write_text(text)


def copy_runtime(python, site_packages, destination):
    """Preserve the standalone interpreter's relative dylib paths and licensed package metadata."""
    description = subprocess.check_output([str(python), "-I", "-c", "import sys,json; print(json.dumps({'prefix':sys.base_prefix,'version':f'{sys.version_info.major}.{sys.version_info.minor}'}))"], text=True)
    runtime = json.loads(description)
    base = Path(runtime["prefix"]).resolve()
    if not (base / "lib" / ("libpython" + runtime["version"] + ".dylib")).is_file():
        raise ValueError("Use a relocatable standalone CPython distribution, not a framework or system installation")
    shutil.copytree(base, destination, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "include", "pkgconfig"))
    libraries = destination / "lib" / ("python" + runtime["version"]) / "site-packages"
    libraries.mkdir(parents=True, exist_ok=True)
    for item in site_packages.iterdir():
        if item.name == "__pycache__" or item.name.startswith("_virtualenv") or item.suffix == ".pth":
            continue
        target = libraries / item.name
        if item.is_dir():
            shutil.copytree(item, target, symlinks=False, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif item.is_file():
            shutil.copy2(item, target)
    if (libraries / "ag_container").exists():
        raise ValueError("Use clean site-packages and the explicit AG Media SDK wheel option")
    normalize_runtime(destination, runtime["version"], str(base))
    packages = []
    for distribution in importlib.metadata.distributions(path=[str(site_packages)]):
        packages.append({"name": distribution.metadata["Name"], "version": distribution.version})
    return {"python": runtime["version"], "packages": sorted(packages, key=lambda value: value["name"].lower())}


def audit_macos_minimum(bundle, declared="13.0"):
    """Check every bundled Mach-O slice against the declared OS floor and retain exact evidence."""
    declared_parts = (tuple(map(int, declared.split("."))) + (0, 0, 0))[:3]
    records = []
    for path in bundle.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        with path.open("rb") as handle:
            magic = handle.read(4)
        if magic not in {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"}:
            continue
        commands = subprocess.check_output(["/usr/bin/otool", "-l", str(path)], text=True)
        versions = re.findall(r"\bminos\s+(\d+(?:\.\d+)+)", commands)
        versions += re.findall(r"cmd LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version (\d+(?:\.\d+)+)", commands)
        if not versions:
            raise ValueError("Mach-O minimum OS could not be read: " + str(path.relative_to(bundle)))
        for version in versions:
            parts = (tuple(map(int, version.split("."))) + (0, 0, 0))[:3]
            if parts > declared_parts:
                raise ValueError("Bundled binary exceeds declared minimum macOS: " + str(path.relative_to(bundle)) + " " + version)
        records.append({"path": str(path.relative_to(bundle)), "minimumVersions": versions})
    return {"declaredMinimumMacOS": declared, "allBundledMachOWithinFloor": True, "records": records,
            "limit": "Load-command audit; execution on earlier OS releases is not verified"}


def build_scene_ocr(resources, work):
    """Compile the same Vision source the public runtime uses for one-shot OCR."""
    source = resources / "studio/voice_studio/vision/native/scene_ocr.swift"
    run(["xcrun", "swiftc", "-O", "-target", platform.machine() + "-apple-macosx13.0",
         "-module-cache-path", work / "swift-cache", source, "-o", resources / "bin/scene-ocr"])


def record_scene_ocr(resources):
    """Bind the stream protocol to the packaged source, signed helper and build host."""
    source = resources / "studio/voice_studio/vision/native/scene_ocr.swift"
    binary = resources / "bin/scene-ocr"
    metadata = {"machine": platform.machine(), "release": platform.release()}
    for key, path in (("source", source), ("executable", binary)):
        with path.open("rb") as stream:
            metadata[key] = file_digest(stream, "sha256").hexdigest()
    binary.with_suffix(".json").write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")


def sign_bundle(bundle):
    """Use the configured signing identity consistently across builds, including nested code."""
    identity = os.environ.get("AG_MEDIA_CODESIGN_IDENTITY") or "-"
    for path in bundle.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        with path.open("rb") as handle:
            magic = handle.read(4)
        if magic in {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"}:
            run(["/usr/bin/codesign", "--force", "--sign", identity, path])
    # Signing changes the nested executable. Seal its final hash in the outer bundle.
    record_scene_ocr(bundle / "Contents/Resources")
    run(["/usr/bin/codesign", "--force", "--sign", identity, bundle])
    run(["/usr/bin/codesign", "--verify", "--deep", "--strict", bundle])


def build_nano_metal(source, resources, work):
    """Build the optional NanoDet provider beside its shader for macOS packages."""
    relative = Path("voice_studio/vision/metal_nano")
    provider = source / relative
    target = resources / "studio" / relative
    library = target / "build/libnano.dylib"
    library.parent.mkdir(parents=True, exist_ok=True)
    run(["xcrun", "--sdk", "macosx", "clang", "-arch", platform.machine(),
         "-mmacosx-version-min=13.0", "-fmodules-cache-path=" + str(work / "clang-cache"),
         "-O3", "-Wall", "-fobjc-arc", "-dynamiclib", "-framework", "Foundation",
         "-framework", "Metal", provider / "engine.m", "-o", library])
    shutil.copy2(provider / "prefix.metal", target / "prefix.metal")


def build_accelerators(source, resources, work):
    """Build the public Vision and Metal helpers alongside optional local providers."""
    if (resources / "studio/ag_container/resident.py").is_file():
        build_nano_metal(source, resources, work)
    helpers = resources / "bin"
    helpers.mkdir(exist_ok=True)
    build_scene_ocr(resources, work)
    kernel = source / "voice_studio/vision/native/flow_gpu.swift"
    run(["xcrun", "swiftc", "-O", "-emit-library", "-target", platform.machine() + "-apple-macosx13.0",
         "-module-cache-path", work / "swift-cache", kernel, "-o", helpers / "flow.dylib"])
    whisper_source = os.getenv("AG_MEDIA_WHISPER_SOURCE")
    if whisper_source:
        upstream = Path(whisper_source).resolve(strict=True)
        command = [sys.executable, "-B", source / "scripts/build_whisper_reuse.py", upstream, "--output", helpers]
        run(command)
        run([*command, "--known"])
        static = os.getenv("AG_MEDIA_WHISPER_STATIC")
        if static and (resources / "studio/ag_container/observed.py").is_file():
            run([sys.executable, "-B", source / "scripts/build_whisper_batch.py", upstream,
                 Path(static).resolve(strict=True), "--output", helpers])
        shutil.copy2(upstream / "LICENSE", helpers / "whisper-license.txt")


def build_apple_translation(source, resources, work):
    """Ship the helper with the app so macOS users need no compiler."""
    target = resources / "translation" / "apple-translation"
    target.parent.mkdir(parents=True, exist_ok=True)
    swift_source = source / "voice_studio/synthesis/native/apple_translation.swift"
    run(["xcrun", "--sdk", "macosx", "swiftc", "-O", "-parse-as-library",
         "-target", platform.machine() + "-apple-macosx13.0", "-module-cache-path", work / "swift-cache",
         swift_source, "-o", target])



def build_desktop_binary(source, work, executable):
    """Link the native window with its allocation-free Core Audio callbacks."""
    native = source / "packaging/native"
    target = platform.machine() + "-apple-macosx13.0"
    objects = []
    for name in ("MixerBridge", "MixerDSP"):
        obj = work / (name + ".o")
        run(["xcrun", "--sdk", "macosx", "clang", "-target", target, "-std=c11", "-O2",
             "-c", native / (name + ".c"), "-o", obj])
        objects.append(obj)
    run(["xcrun", "swiftc", "-O", "-parse-as-library", "-target", target,
         "-module-cache-path", work / "swift-cache", "-import-objc-header", native / "MixerBridge.h",
         *sorted(native.glob("*.swift")), *objects, "-framework", "AudioUnit", "-o", executable])


def build(options):
    """Create a tested native app plus DMG and checksum metadata without installing it."""
    if sys.platform != "darwin":
        raise RuntimeError("The AppKit build must run on macOS")
    source = options.source.resolve(strict=True)
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / "packaging/desktop-product.json").read_text())
    bundle = output / (manifest["name"] + ".app")
    if bundle.exists():
        raise FileExistsError("Choose an empty output directory; existing applications are never replaced")
    contents = bundle / "Contents"
    resources = contents / "Resources"
    executable = contents / "MacOS/AgMediaStudio"
    executable.parent.mkdir(parents=True)
    resources.mkdir(parents=True)
    shutil.copy2(source / "packaging/icons/AgMediaStudio.icns", resources / "AgMediaStudio.icns")
    copy_sources(source, resources / "studio")
    runtime = copy_runtime(options.python.resolve(), options.site_packages.resolve(), resources / "runtime")
    info = {"CFBundleExecutable": "AgMediaStudio", "CFBundleIdentifier": manifest["bundleId"], "CFBundleName": manifest["name"],
            "CFBundleDisplayName": manifest["name"], "CFBundlePackageType": "APPL", "CFBundleShortVersionString": manifest["version"],
            "CFBundleVersion": manifest["version"], "CFBundleIconFile": "AgMediaStudio.icns", "LSMinimumSystemVersion": "13.0", "NSHighResolutionCapable": True,
            "NSMicrophoneUsageDescription": "Use the microphone when you start a recording or the virtual audio mixer.",
            "NSScreenCaptureUsageDescription": "Capture a screen or window after you select it or explicitly start a recording.",
            "NSAudioCaptureUsageDescription": "Capture system audio only during an explicitly started screen recording.",
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True}}
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    (resources / "desktop-product.json").write_text(json.dumps({**manifest, "runtime": runtime, "modelsBundled": False,
        "externalEngines": ["ffmpeg", "ffprobe", "Whisper CLI and weights", "MLX/TTS runtimes"], "automaticDownloads": False}, indent=2) + "\n")
    build_desktop_binary(source, options.work, executable)
    if options.audio_driver:
        shutil.copy2(options.audio_driver.resolve(strict=True), resources / "AGMediaVirtualAudio.pkg")
    build_apple_translation(source, resources, options.work)
    build_accelerators(source, resources, options.work)
    minimum_audit = audit_macos_minimum(bundle)
    (output / "macos-minimum-os-audit.json").write_text(json.dumps(minimum_audit, indent=2) + "\n")
    # Import through a real standalone interpreter: its prefix and worker executable
    # must resolve inside the app even with isolated Python and an unrelated cwd.
    bootstrap = "import sys,sysconfig,pathlib;sys.path.insert(0,sys.argv[1]);import voice_studio.app.desktop_runtime;assert pathlib.Path(sysconfig.get_config_var('BINDIR')).parent.resolve()==pathlib.Path(sys.base_prefix).resolve();print(sys.executable)"
    run([resources / "runtime/bin/python3", "-I", "-B", "-c", bootstrap, resources / "studio"])
    sign_bundle(bundle)
    audit = [sys.executable, "-B", source / "packaging/check_studio.py", bundle, "--source", source]
    if (resources / "studio/ag_container/resident.py").is_file():
        audit.append("--require-metal")
    run(audit)
    stem = f"ag-media-studio-{manifest['version']}-macos-{platform.machine()}"
    with tempfile.TemporaryDirectory(prefix="media-dmg-", dir=options.work) as folder:
        image = Path(folder) / "image"
        image.mkdir()
        run(["/usr/bin/ditto", bundle, image / bundle.name])
        (image / "Applications").symlink_to("/Applications")
        (image / "READ ME.txt").write_text("Drag ag-media-studio.app to Applications or another folder.\nAd-hoc signed; not notarized.\nCore Python is bundled. FFmpeg and model/engine installations are optional external dependencies; no models are downloaded automatically.\nData stays outside this application in Application Support/Voice Studio.\n")
        asset = output / (stem + ".dmg")
        run(["/usr/bin/hdiutil", "create", "-quiet", "-volname", "ag-media-studio", "-srcfolder", image, "-format", "UDZO", asset])
    with asset.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    (output / (asset.name + ".sha256")).write_text(f"{digest}  {asset.name}\n")
    result = {"appId": manifest["appId"], "version": manifest["version"], "platform": "macos", "architecture": platform.machine(),
              "asset": asset.name, "sha256": digest, "signing": "identity" if os.environ.get("AG_MEDIA_CODESIGN_IDENTITY") not in (None, "", "-") else "ad-hoc", "notarized": False, "modelsBundled": False, "externalEngines": True, "minimumMacOS": "13.0", "earlierOSRuntimeVerified": False}
    (output / "release.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def main():
    """Read explicit build inputs; never discover user data, signing keys or model directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--site-packages", type=Path, default=Path(sysconfig.get_paths()["purelib"]))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--audio-driver", type=Path, help="Optional AGMediaVirtualAudio.pkg built by build_audio_driver.py")
    options = parser.parse_args()
    options.work.mkdir(parents=True, exist_ok=True)
    build(options)


if __name__ == "__main__":
    main()
