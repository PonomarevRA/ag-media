"""Audit a built Studio tree. The optional probe runs the candidate's own NanoDet code."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import plistlib
import re
import sys
import tomllib

PROVIDER = Path("voice_studio/vision/metal_nano")


def digest(path):
    """Reject incomplete or redirected resources before loading native code."""
    if not path.is_file() or path.is_symlink() or not path.stat().st_size:
        raise ValueError(f"Missing regular resource: {path.name}")
    return sha256(path.read_bytes()).hexdigest()


def sdk_version(studio, local):
    """Check the packaged SDK marker and local module list against build metadata."""
    package = studio / "ag_container"
    if not package.exists() and not local.get("sdk"):
        return None
    if (package / "VERSION").is_file() and not local.get("sdk"):
        manifest = json.loads(Path(__file__).with_name("container-runtime.json").read_text())
        if (package / "VERSION").read_text().strip() != manifest["version"]:
            raise ValueError("Studio worker version mismatch")
        if not (package / "__init__.py").is_file():
            raise ValueError("Missing Studio worker package")
        for name, expected in manifest["sha256"].items():
            if not name.isidentifier() or digest(package / (name + ".py")) != expected:
                raise ValueError(f"Invalid Studio worker {name}")
        return manifest["version"]
    marker = (package / "__init__.py").read_text()
    match = re.search(r"AG Media private worker SDK ([\w.]+)\.", marker)
    if not match or not (package / "resident.py").is_file():
        raise ValueError("Incomplete ag-container SDK")
    version = match.group(1)
    if local.get("sdk") and local["sdk"] != f"ag_container_sdk-{version}-py3-none-any.whl":
        raise ValueError("SDK release mismatch")
    for name in local.get("localSdkModules", []):
        if not name.isidentifier() or not (package / (name + ".py")).is_file():
            raise ValueError("Missing local SDK module")
    return version


def inspect_bundle(source, bundle, *, revision=None, sdk_revision=None, require_metal=False):
    """Verify source and host versions separately. A local overlay can use a newer host."""
    resources = bundle / "Contents/Resources"
    studio = resources / "studio"
    base = json.loads((resources / "desktop-product.json").read_text())
    info = plistlib.loads((bundle / "Contents/Info.plist").read_bytes())
    product = json.loads((source / "packaging/desktop-product.json").read_text())
    version = tomllib.loads((source / "pyproject.toml").read_text())["project"]["version"]
    if product["version"] != version or product["bundleId"] != base["bundleId"]:
        raise ValueError("Studio source identity mismatch")
    if (info["CFBundleShortVersionString"] != base["version"]
            or info["CFBundleIdentifier"] != base["bundleId"]):
        raise ValueError("Studio host identity mismatch")
    build = resources / "local-build.json"
    local = json.loads(build.read_text()) if build.is_file() else {}
    if local.get("baseRelease", version) != base["version"]:
        raise ValueError("Studio base release mismatch")
    for key, expected in (("studioRevision", revision), ("sdkRevision", sdk_revision)):
        actual = local.get(key)
        if actual is not None and not re.fullmatch("[a-f0-9]{40}", actual):
            raise ValueError(f"Invalid {key}")
        if expected is not None and actual != expected:
            raise ValueError(f"Unexpected {key}")
    sdk = sdk_version(studio, local)
    if local.get("sdkRevision") and not sdk:
        raise ValueError("SDK revision without SDK")
    result = {"sourceVersion": version, "baseRelease": base["version"], "sdkVersion": sdk,
              "studioRevision": local.get("studioRevision"), "sdkRevision": local.get("sdkRevision"),
              "probe": "not-run", "fallback": "portable", "metal": False}
    native = studio / PROVIDER
    library = native / "build/libnano.dylib"
    shader = native / "prefix.metal"
    if require_metal or library.exists() or shader.exists():
        result["librarySha256"] = digest(library)
        result["shaderSha256"] = digest(shader)
        if result["shaderSha256"] != digest(source / PROVIDER / "prefix.metal"):
            raise ValueError("NanoDet shader differs from source")
        result["metal"] = True
    return result


def compare_prefix(bundle, weights):
    """Compare a dispatch from the mounted candidate with its qualified ONNX CPU prefix."""
    import numpy as np

    studio = (bundle / "Contents/Resources/studio").resolve()
    sys.path.insert(0, str(studio))
    from voice_studio.vision import nano_metal as nano

    if nano.NATIVE.resolve() != studio / PROVIDER:
        raise ValueError("Probe imported a different Studio")
    reference, _ = nano._stages(weights, 1)
    data = np.random.default_rng(9).standard_normal(nano.INPUT, dtype=np.float32)
    expected, = reference.run([nano.FRONTIER], {"input.1": data})
    actual = nano.MetalStream(weights).run(data)
    if not np.allclose(expected, actual, atol=5e-5, rtol=2e-5):
        raise ValueError("NanoDet Metal differs from CPU")
    return {"probe": "metal-vs-onnx-cpu", "maxAbsError": float(np.max(np.abs(expected - actual))),
            "weightsSha256": digest(weights), "elements": int(actual.size)}


def main():
    """Emit only verified capabilities. A missing probe is never a timed GPU result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--revision")
    parser.add_argument("--sdk-revision")
    parser.add_argument("--require-metal", action="store_true")
    parser.add_argument("--probe", type=Path, help="Path to the qualified local NanoDet ONNX weights")
    options = parser.parse_args()
    report = inspect_bundle(options.source, options.bundle, revision=options.revision,
                            sdk_revision=options.sdk_revision, require_metal=options.require_metal)
    if options.probe:
        if not report["metal"]:
            parser.error("Metal unavailable, portable route only")
        report.update(compare_prefix(options.bundle, options.probe))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
