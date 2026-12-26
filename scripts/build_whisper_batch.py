"""Build a private resident Whisper 1.8.3 adapter from pinned sources and static GGML."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

from build_whisper_reuse import ROOT, SOURCE_SHA

CLI_SHA = "307b5b77fcc265ffed5e02ff0853afb95786001fd81fbc605672e604f0bb4904"


def build(repo, cmake, output=None):
    """Use the CLI JSON writer in memory, keeping the original source tree intact."""
    code = (repo / "src/whisper.cpp").read_bytes()
    cli = (repo / "examples/cli/cli.cpp").read_bytes()
    if sha256(code).hexdigest() != SOURCE_SHA or sha256(cli).hexdigest() != CLI_SHA:
        raise ValueError("Expected whisper.cpp and CLI v1.8.3")
    start = cli.index(b"static void output_json(")
    writer = cli.index(b"std::ofstream & fout", start)
    cli = cli[:writer] + cli[writer:].replace(b"std::ofstream & fout", b"std::ostream & fout", 1)
    out = output or ROOT.parent / "build" / "accelerators"
    out.mkdir(parents=True, exist_ok=True)
    ggml = cmake / "ggml/src"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        lib = Path(tmp) / "whisper-batch.dylib"
        (Path(tmp) / "writer.cpp").write_bytes(cli)
        subprocess.run(["clang++", "-O3", "-std=c++17", "-dynamiclib", "-DNDEBUG",
                        '-DWHISPER_VERSION="1.8.3"', "-DGGML_USE_METAL", "-DGGML_USE_BLAS",
                        "-DGGML_USE_CPU", "-I", tmp, "-I", repo / "src", "-I", repo / "include",
                        "-I", repo / "ggml/include", "-I", repo / "examples", ROOT / "whisper_batch.cpp",
                        cmake / "examples/libcommon.a", ggml / "libggml.a", ggml / "libggml-cpu.a",
                        ggml / "ggml-blas/libggml-blas.a", ggml / "ggml-metal/libggml-metal.a",
                        ggml / "libggml-base.a", "-framework", "Accelerate", "-framework", "Metal",
                        "-framework", "Foundation", "-framework", "MetalKit", "-o", lib], check=True)
        lib.replace(out / lib.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("cmake", type=Path, help="Static Metal-enabled build of the same checkout")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(args.source.resolve(), args.cmake.resolve(), args.output)
