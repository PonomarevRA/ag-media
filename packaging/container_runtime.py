"""Install only the signed-off binary worker set during a native Studio build."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

MODULES = {"adaptive", "adaptive_regions", "buffer_pool", "critical_path",
           "launch", "memory_budget", "observed", "tensor_store"}
TARGETS = {
    ("darwin", "arm64", (3, 12)): "macos-arm64",
    ("linux", "x86_64", (3, 13)): "linux-amd64",
    ("win32", "amd64", (3, 13)): "windows-x86_64",
}


def archive(manifest, target, setting):
    """An explicit local directory enables reproducible builds without network access."""
    version = manifest["version"]
    name = f"ag-media-runtime-{version}-{target}.zip"
    if setting == "release":
        url = f"https://github.com/PonomarevRA/ag-media/releases/download/runtime-{version}/{name}"
        with urlopen(url, timeout=90) as source:
            payload = source.read(4 * 1024 * 1024)
    else:
        path = Path(setting) / name
        if not path.is_absolute() or path.is_symlink():
            raise ValueError("Expected an absolute runtime directory")
        payload = path.read_bytes()
    if sha256(payload).hexdigest() != manifest["sha256"][target]:
        raise ValueError("AG Container archive failed verification")
    return payload


def install(destination, setting):
    """Require the exact architecture, ABI and filenames before exercising the staged worker."""
    target = TARGETS.get((sys.platform, platform.machine().lower(), sys.version_info[:2]))
    if not target:
        raise ValueError("No qualified AG Container runtime for this build host")
    manifest = json.loads(Path(__file__).with_name("container-runtime.json").read_text())
    modules = set(MODULES)
    if os.name == "posix":
        modules.update(("resident", "resident_batch"))
    expected = {name + sysconfig.get_config_var("EXT_SUFFIX") for name in modules}
    with ZipFile(BytesIO(archive(manifest, target, setting))) as bundle:
        if sorted(bundle.namelist()) != sorted(expected):
            raise ValueError("Unexpected AG Container module set")
        package = destination / "ag_container"
        package.mkdir()
        for name in sorted(expected):
            (package / name).write_bytes(bundle.read(name))
        (package / "__init__.py").write_text('"""AG Container workers for Studio."""\n')
        (package / "VERSION").write_text(manifest["version"] + "\n")
    test = Path(__file__).with_name("check_container_runtime.py")
    with TemporaryDirectory() as work:
        subprocess.run([sys.executable, "-I", "-B", "-S", test, destination.resolve()],
                       cwd=work, check=True, timeout=45)
