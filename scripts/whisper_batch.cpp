// A single-threaded native decoder hosted by the ag-container service.
#include <sstream>
#include <unistd.h>
#define to_timestamp internal_whisper_timestamp
#include "whisper.cpp"
#undef to_timestamp
#define main unused_whisper_cli
#include "writer.cpp"
#undef main

// Keep only immutable model data between calls. Sampling RNG, KV and prompts
// belong to the request even when two clients submitted the same waveform.
static whisper_context *owner = nullptr;
static std::string result;

// Load a pinned model through the standard CLI context options.
extern "C" int ag_open(const char *model, bool metal) {
    if (owner) return -1;
    auto params = whisper_context_default_params();
    params.use_gpu = metal;
    params.flash_attn = true;
    owner = whisper_init_from_file_with_params_no_state(model, params);
    return owner ? 0 : -1;
}

// The client owns a lease file under its private service directory.
static bool cancelled(void *lease) {
    return access(static_cast<const char *>(lease), F_OK) != 0;
}

// Restore a model-only owner on all exits, including cancellation.
struct Session {
    ~Session() {
        if (owner->state) whisper_free_state(owner->state);
        owner->state = nullptr;
    }
};

// Use only the pinned mono PCM, known-language, timestamped Base contract.
extern "C" const char * ag_decode(const int16_t *pcm, int count, const char *lang,
                                  int threads, bool words, char *lease) {
    if (!owner || !pcm || count < 1 || cancelled(lease) || whisper_lang_id(lang) < 0) return nullptr;
    Session session;
    owner->state = whisper_init_state(owner);
    if (!owner->state) return nullptr;
    if (owner->params.use_gpu) {
        bool found = false;
        for (auto backend : owner->state->backends) {
            if (std::string(ggml_backend_name(backend)).find("Metal") != std::string::npos) found = true;
        }
        if (!found) return nullptr;
    }
    std::vector<float> samples(count);
    for (int i = 0; i < count; ++i) samples[i] = pcm[i] / 32768.0f;
    whisper_params cli;
    cli.language = lang;
    cli.model = owner->path_model;
    cli.output_jsn = true;
    auto options = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    options.strategy = cli.beam_size > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY;
    options.print_realtime = options.print_progress = false;
    options.language = lang;
    options.n_threads = threads;
    options.greedy.best_of = cli.best_of;
    options.beam_search.beam_size = cli.beam_size;
    options.token_timestamps = options.split_on_word = words;
    options.max_len = words ? 1 : 0;
    options.thold_pt = cli.word_thold;
    options.abort_callback = cancelled;
    options.abort_callback_user_data = lease;
    if (whisper_full(owner, options, samples.data(), count) != 0 || cancelled(lease)) return nullptr;
    std::ostringstream json;
    output_json(owner, json, cli, {});
    result = json.str();
    return result.c_str();
}

// ctypes has already copied the JSON. Do not retain the last clip while idle.
extern "C" void ag_release() {
    std::string().swap(result);
}

// Release the weights at the end of the service's idle interval.
extern "C" void ag_close() {
    if (owner) whisper_free(owner);
    owner = nullptr;
}
