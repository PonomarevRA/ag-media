"""Build a CPU-only Whisper CLI with mutually exclusive encoder and decoder weights."""
import argparse
from hashlib import sha256
from pathlib import Path

from build_whisper_batch import CLI_SHA
from build_whisper_reuse import ROOT, SOURCE_SHA, build_cpu, replace_once


def instrument(data):
    """Replace the eager loader only in the reviewed whisper.cpp 1.8.3 translation unit."""
    if sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError("Expected the pinned whisper.cpp 1.8.3 source")
    code = data.decode()
    header = (ROOT / "whisper_staged.hpp").read_text()
    code = replace_once(code, "struct whisper_model {", header + "\nstruct whisper_model {\n    ag_staged_weights staged;")
    start = code.index("    loader.read = []", code.index("struct whisper_context * whisper_init_from_file_with_params_no_state("))
    end = code.index("    loader.eof =", start)
    code = code[:start] + "    loader.read = ag_staged_weights::read;\n\n" + code[end:]
    anchor = "    // verify magic"
    start = code.index(anchor, code.index("static bool whisper_model_load("))
    code = code[:start] + """    if (wctx.params.use_gpu || !model.staged.open(loader)) {
        return false;
    }

""" + code[start:]
    start = code.index("    // allocate tensors in the backend buffers", start)
    end = code.index("    for (auto & buf : model.buffers)", start)
    code = code[:start] + """    if (ctx_map.size() != 1 || ctx_map.begin()->first != ggml_backend_cpu_buffer_type() ||
            !model.staged.prepare(loader, model.tensors, model.buffers)) {
        return false;
    }
    model.n_loaded = (int)model.tensors.size();

""" + code[end:]
    code = replace_once(code, "    // conv\n", """    auto & staged = wctx.model.staged;
    if (!staged.load(staged.encoder)) {
        return false;
    }

    // conv
""")
    code = replace_once(code, "    // cross\n", """    if (!staged.load(staged.decoder)) {
        return false;
    }

    // cross
""")
    # The CLI supports multiple independent decoders. Sharing this buffer across
    # them would allow one encoder to overwrite another processor's decoder.
    start = code.index("    if (n_processors == 1) {")
    end = code.index("\n}", start)
    return code[:start] + """    if (n_processors != 1) {
        return -1;
    }
    return whisper_full(ctx, params, samples, n_samples);""" + code[end:]


def build(repo, jobs, output, *, control=False):
    """Compile a separate helper, leaving the installed CLI and upstream sources untouched."""
    if sha256((repo / "examples/cli/cli.cpp").read_bytes()).hexdigest() != CLI_SHA:
        raise ValueError("Expected the pinned whisper.cpp 1.8.3 CLI")
    data = (repo / "src/whisper.cpp").read_bytes()
    patched = instrument(data)
    if control:
        build_cpu(repo, jobs, output, "control-", data.decode())
    build_cpu(repo, jobs, output, "staged-", patched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 17))
    parser.add_argument("--output", type=Path, default=ROOT.parent / "build/accelerators")
    parser.add_argument("--control", action="store_true", help="Also build a matched unmodified CLI")
    args = parser.parse_args()
    build(args.source.resolve(), args.jobs, args.output.resolve(), control=args.control)
