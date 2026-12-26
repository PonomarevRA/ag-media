"""Build the Studio CPU helper for automatic or explicitly supplied languages."""
import argparse
import hashlib
import os
import platform
from pathlib import Path
import shutil
import subprocess
import tempfile

# Only patch the reviewed whisper.cpp implementation, even in a local source tree.
SOURCE_SHA = "d1e041704c12e20b8eb9596632db3b3b31046348dbb0e493f8a5ab8edd5f4376"

ROOT = Path(__file__).resolve().parent


def replace_once(source, before, after):
    """Reject ambiguous upstream edits rather than guessing a replacement site."""
    if source.count(before) != 1:
        raise ValueError(f"Expected a single source anchor: {before}")
    return source.replace(before, after, 1)


def instrument(data):
    """Reuse cross-attention K/V once, only for the exact window just encoded."""
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError("Expected the pinned whisper.cpp v1.8.3 implementation")
    code = "#include <cstdlib>\n" + data.decode()
    anchor = "    // auto-detect language if not specified"
    code = replace_once(code, anchor, "    bool can_reuse_first = false;\n" + anchor)
    anchor = "        params.language = whisper_lang_str(lang_id);"
    code = replace_once(code, anchor, anchor + """
        // Language detection already filled kv_cross with the unshifted,
        // full-size window. The language probe reads it but only writes kv_self.
        // This local flag cannot survive a new file or another transcription.
        const char * reuse = std::getenv("AG_WHISPER_REUSE");
        can_reuse_first = (!reuse || std::strcmp(reuse, "0") != 0) &&
                params.offset_ms == 0 && params.audio_ctx == 0 &&
                state->exp_n_audio_ctx == 0 && !params.detect_language;""")
    anchor = ("        if (!whisper_encode_internal(*ctx, *state, seek, params.n_threads, "
              "params.abort_callback, params.abort_callback_user_data)) {")
    return replace_once(code, anchor, """        const bool reuse_window = can_reuse_first && seek == 0;
        can_reuse_first = false;
        if (reuse_window) {
            // Preserve the original encoder's final cancellation checkpoint.
            if (params.abort_callback && params.abort_callback(params.abort_callback_user_data)) {
                return -6;
            }
        } else if (!whisper_encode_internal(*ctx, *state, seek, params.n_threads,
                                            params.abort_callback, params.abort_callback_user_data)) {""")


def strip_unused_sort(data):
    """Retain beam ranking, probabilities, RNG order and timestamp code on the pinned tree."""
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError("Expected the pinned whisper.cpp 1.8.3 source")
    text = data.decode()
    begin = text.index("static std::vector<whisper_token_data> whisper_sample_token_topk(")
    end = text.index("    return result;", begin)
    sampler = text[begin:end]
    # In this exact upstream version the distribution consumes probs, not the
    # sorted logits_id scratch. The actual beam sort follows in the caller.
    start = sampler.index("    auto & logits_id = decoder.logits_id;")
    stop = sampler.index("    std::vector<whisper_token_data> result;", start)
    if "std::partial_sort(" not in sampler[start:stop] or "logits_id" in sampler[stop:]:
        raise ValueError("Unexpected sampler layout")
    sampler = sampler[:start] + sampler[stop:]
    sampler = sampler.replace("    const auto & logits   = decoder.logits;\n", "")
    return text[:begin] + sampler + text[end:]


def build(repo, jobs, output, *, known=False):
    """Compile a private static CPU build from a clean local upstream source tree."""
    original = (repo / "src/whisper.cpp").read_bytes()
    patched = strip_unused_sort(original) if known else instrument(original)
    prefix = "known-" if known else "reuse-"
    build_cpu(repo, jobs, output, prefix, patched)


def build_cpu(repo, jobs, output, prefix, patched):
    """Compile a reviewed replacement for whisper.cpp in an isolated CPU-only tree."""
    output.mkdir(parents=True, exist_ok=True)
    executable = "whisper-cli.exe" if os.name == "nt" else "whisper-cli"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        src, build_dir = work / "source", work / "cmake"
        shutil.copytree(repo, src, ignore=shutil.ignore_patterns(".git", "build", "*.bin", "*.gguf"))
        (src / "src/whisper.cpp").write_text(patched, encoding="utf-8")
        # An Intel CMake under Rosetta otherwise adds x86 flags to native ARM Clang.
        arch = ["-DCMAKE_OSX_ARCHITECTURES=" + platform.machine(), "-DCMAKE_OSX_DEPLOYMENT_TARGET=13.0"] if platform.system() == "Darwin" else []
        subprocess.run(["cmake", "-S", src, "-B", build_dir, *arch, "-DCMAKE_BUILD_TYPE=Release",
                        "-DBUILD_SHARED_LIBS=OFF", "-DWHISPER_BUILD_TESTS=OFF",
                        "-DWHISPER_BUILD_SERVER=OFF", "-DWHISPER_CURL=OFF",
                        "-DGGML_NATIVE=OFF", "-DGGML_METAL=OFF"], check=True)
        subprocess.run(["cmake", "--build", build_dir, "--config", "Release",
                        "--parallel", str(jobs), "--target", "whisper-cli"], check=True)
        binary = build_dir / "bin" / executable
        if not binary.is_file():
            binary = build_dir / "bin" / "Release" / executable
        binary.replace(output / (prefix + executable))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local upstream whisper.cpp v1.8.3 tree")
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 17))
    parser.add_argument("--output", type=Path, default=ROOT.parent / "build/accelerators")
    parser.add_argument("--known", action="store_true", help="Build the explicit-language sampler instead")
    args = parser.parse_args()
    build(args.source.resolve(), args.jobs, args.output.resolve(), known=args.known)
