"""Candidate qualification does not require a real installation or any user models."""

import json
from pathlib import Path
import plistlib
from runpy import run_path

import pytest

check = run_path(str(Path(__file__).resolve().parents[1] / "packaging/check_studio.py"))
inspect_bundle = check["inspect_bundle"]
PROVIDER = check["PROVIDER"]


@pytest.fixture
def candidate(tmp_path):
    """Keep the original application and its data separate from staged resources."""
    source = tmp_path / "source"
    bundle = tmp_path / "Candidate.app"
    resources = bundle / "Contents/Resources"
    (resources / "studio").mkdir(parents=True)
    (source / "packaging").mkdir(parents=True)
    product = {"version": "1.2", "bundleId": "studio"}
    (source / "pyproject.toml").write_text('[project]\nversion="1.2"')
    (source / "packaging/desktop-product.json").write_text(json.dumps(product))
    (resources / "desktop-product.json").write_text(json.dumps(product))
    info = {"CFBundleShortVersionString": "1.2", "CFBundleIdentifier": "studio"}
    (bundle / "Contents/Info.plist").write_bytes(plistlib.dumps(info))
    return source, bundle, resources


def test_portable_then_partial_pair_and_rollback(candidate):
    """A portable install is valid. One native asset alone cannot certify an update."""
    source, bundle, resources = candidate
    portable = inspect_bundle(source, bundle)
    assert not portable["metal"] and portable["fallback"] == "portable"
    assert portable["probe"] == "not-run"
    native = resources / "studio" / PROVIDER
    (native / "build").mkdir(parents=True)
    (source / PROVIDER).mkdir(parents=True)
    (source / PROVIDER / "prefix.metal").write_bytes(b"qualified")
    library = native / "build/libnano.dylib"
    library.write_bytes(b"library")
    with pytest.raises(ValueError, match="prefix.metal"):
        inspect_bundle(source, bundle)
    shader = native / "prefix.metal"
    shader.write_bytes(b"outdated")
    with pytest.raises(ValueError, match="shader differs"):
        inspect_bundle(source, bundle)
    shader.write_bytes(b"qualified")
    assert inspect_bundle(source, bundle, require_metal=True)["metal"]
    library.unlink()
    with pytest.raises(ValueError, match="libnano"):
        inspect_bundle(source, bundle)
    shader.unlink()
    assert inspect_bundle(source, bundle) == portable


def test_validate_overlay_and_sdk_separately(candidate):
    """Distinguish source version, signed base, SDK wheel and their expected revisions."""
    source, bundle, resources = candidate
    sdk = resources / "studio/ag_container"
    sdk.mkdir()
    (sdk / "__init__.py").write_text('"""AG Media private worker SDK 0.2.0a8."""')
    (sdk / "resident.py").touch()
    local = {"studioRevision": "a" * 40, "baseRelease": "1.2", "sdkRevision": "b" * 40,
             "sdk": "ag_container_sdk-0.2.0a8-py3-none-any.whl"}
    build = resources / "local-build.json"
    build.write_text(json.dumps(local))
    assert inspect_bundle(source, bundle, revision="a" * 40, sdk_revision="b" * 40)["sdkVersion"] == "0.2.0a8"
    with pytest.raises(ValueError, match="studioRevision"):
        inspect_bundle(source, bundle, revision="c" * 40)
    with pytest.raises(ValueError, match="sdkRevision"):
        inspect_bundle(source, bundle, sdk_revision="c" * 40)
    for key in ("baseRelease", "sdk"):
        build.write_text(json.dumps({**local, key: "different"}))
        with pytest.raises(ValueError, match="release mismatch"):
            inspect_bundle(source, bundle)
