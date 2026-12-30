#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <fcntl.h>
#include <io.h>
#include <windows.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "bench.h"
#include "cpu_info.h"
#include "decoder.h"
#include "generate.h"
#include "mmap_file.h"
#include "model.h"
#include "perplexity.h"
#include "sampler.h"
#include "threadpool.h"
#include "tokenizer.h"

namespace {

constexpr const char* kUsage =
    "usage: tinyllm                                   show CPU features\n"
    "       tinyllm -m model.bin                      show the model's settings\n"
    "       tinyllm -m model.bin -p \"text\" [options]  continue the text\n"
    "       tinyllm -m model.bin --perplexity file    measure perplexity on a text file\n"
    "       tinyllm -m model.bin --bench              measure speed and memory use\n"
    "\n"
    "options:\n"
    "  -t file      tokenizer (default: the model itself if it is a .gguf file,\n"
    "               otherwise tokenizer.bin in the model's folder)\n"
    "  -n count     most tokens to generate (default 256)\n"
    "  --temp x     randomness; 0 always picks the likeliest token (default 0.8)\n"
    "  --top-p x    sample from the likeliest tokens adding up to x (default 0.9)\n"
    "  --seed n     repeat the same random choices (default: different each time)\n"
    "  --ctx n      most tokens to keep in memory, prompt included (default: the\n"
    "               model's maximum, up to 2048)\n"
    "  --threads n  threads to use (default: three quarters of the cores)\n";

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Speed peaks a little below the core count. With every core in use, any other
// program's work holds up all the threads (see bench/RESULTS.md).
int default_threads() {
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency() * 3 / 4));
}

// Memory for the context is set aside at the start. SmolLM2's full 8192 tokens would
// take 377 MB, several times the size of the 4-bit model.
constexpr int kDefaultMaxContext = 2048;

struct Options {
    std::filesystem::path model, tokenizer, perplexity_file;
    std::optional<std::string> prompt;
    bool bench = false;
    int max_new_tokens = 256;
    std::optional<int> context;
    int threads = default_threads();
    std::optional<std::uint64_t> seed;
    SamplerOptions sampler;
};

std::string to_utf8(const std::wstring& s) {
    if (s.empty()) return "";
    const int length = static_cast<int>(s.size());
    std::string out(WideCharToMultiByte(CP_UTF8, 0, s.data(), length, nullptr, 0, nullptr, nullptr),
                    '\0');
    WideCharToMultiByte(CP_UTF8, 0, s.data(), length, out.data(), static_cast<int>(out.size()),
                        nullptr, nullptr);
    return out;
}

template <typename T>
T parse_number(const std::string& option, const std::string& text) {
    T value{};
    const char* end = text.data() + text.size();
    const auto [stop, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || stop != end) {
        throw UsageError("invalid number for " + option + ": '" + text + "'");
    }
    return value;
}

Options parse_options(int argc, wchar_t** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string name = to_utf8(argv[i]);
        const auto value = [&] {
            if (i + 1 >= argc) throw UsageError(name + " needs a value");
            return std::wstring(argv[++i]);
        };
        if (name == "-m") {
            o.model = value();
        } else if (name == "-t") {
            o.tokenizer = value();
        } else if (name == "-p") {
            o.prompt = to_utf8(value());
        } else if (name == "--perplexity") {
            o.perplexity_file = value();
        } else if (name == "--bench") {
            o.bench = true;
        } else if (name == "-n") {
            o.max_new_tokens = parse_number<int>(name, to_utf8(value()));
        } else if (name == "--ctx") {
            o.context = parse_number<int>(name, to_utf8(value()));
        } else if (name == "--threads") {
            o.threads = parse_number<int>(name, to_utf8(value()));
        } else if (name == "--temp") {
            o.sampler.temperature = parse_number<float>(name, to_utf8(value()));
        } else if (name == "--top-p") {
            o.sampler.top_p = parse_number<float>(name, to_utf8(value()));
        } else if (name == "--seed") {
            o.seed = parse_number<std::uint64_t>(name, to_utf8(value()));
        } else {
            throw UsageError("unknown option '" + name + "'");
        }
    }
    if (o.threads < 1 || o.threads > 256) throw UsageError("--threads must be 1 to 256");
    if (o.context && *o.context < 1) throw UsageError("--ctx must be 1 or more");
    if (o.max_new_tokens < 0) throw UsageError("-n must be 0 or more");
    const int modes = o.prompt.has_value() + !o.perplexity_file.empty() + o.bench;
    if (modes > 1) throw UsageError("use only one of -p, --perplexity, and --bench");
    if (o.model.empty() && modes > 0) {
        throw UsageError("-m is required");
    }
    return o;
}

void print_model(const Model& model) {
    const ModelConfig& c = model.config();
    std::printf("Model\n");
    std::printf("  dim:         %d\n", c.dim);
    std::printf("  hidden_dim:  %d\n", c.hidden_dim);
    std::printf("  layers:      %d\n", c.n_layers);
    std::printf("  heads:       %d\n", c.n_heads);
    std::printf("  KV heads:    %d\n", c.n_kv_heads);
    std::printf("  vocab_size:  %d\n", c.vocab_size);
    std::printf("  max_seq_len: %d\n", c.max_seq_len);
    std::printf("  RoPE base:   %g\n", c.rope_theta);
    std::printf("  output:      %s\n", c.shared_output ? "shared with embeddings" : "separate");
    std::printf("  weights:     %s\n", type_name(model.weights().layers[0].wq.type));
    std::printf("  embeddings:  %s\n", type_name(model.weights().token_embedding.type));
    std::printf("  file size:   %llu bytes\n",
                static_cast<unsigned long long>(model.file_size()));
}

void run_prompt(const Model& model, ThreadPool& pool, const Tokenizer& tokenizer, Options o) {
    o.sampler.seed = o.seed ? *o.seed : std::random_device{}();
    Sampler sampler(o.sampler);
    const std::vector<int> tokens = tokenizer.encode_prompt(*o.prompt);
    const int stop[] = {tokenizer.bos(), tokenizer.eos()};

    // Written straight away, so the text appears as it is generated.
    const auto write = [](const std::string& text) {
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fflush(stdout);
    };
    write(tokenizer.decode(tokens));
    int previous = tokens.back();
    Decoder decoder(model, pool, *o.context);
    generate(decoder, tokens, o.max_new_tokens, sampler, stop, [&](int token) {
        write(tokenizer.decode(previous, token));
        previous = token;
    });
    write("\n");
    if (!o.seed && o.sampler.temperature > 0) {
        std::fprintf(stderr, "seed: %llu\n", static_cast<unsigned long long>(o.sampler.seed));
    }
}

void run_perplexity(const Model& model, ThreadPool& pool, const Tokenizer& tokenizer, const Options& o) {
    const MmapFile file(o.perplexity_file);
    const std::vector<int> tokens =
        tokenizer.encode({reinterpret_cast<const char*>(file.data()), file.size()});
    const double result =
        perplexity(model, pool, tokens, tokenizer.bos(),
                   [](std::size_t done, std::size_t total, double so_far) {
                       std::fprintf(stderr, "chunk %zu of %zu: %.4f\n", done, total, so_far);
                   });
    std::printf("perplexity: %.4f (%zu tokens)\n", result, tokens.size());
}

void run(Options o) {
    const CpuFeatures cpu = detect_cpu_features();
    if (!cpu.avx2 || !cpu.fma || !cpu.f16c) {
        throw std::runtime_error("tinyLLM needs AVX2, FMA, and F16C");
    }
    if (o.model.empty()) {
        std::fputs(format_cpu_report(cpu).c_str(), stdout);
        return;
    }
    const Model model = Model::load(o.model);
    const int max_context = model.config().max_seq_len;
    if (!o.context) o.context = std::min(max_context, kDefaultMaxContext);
    if (*o.context > max_context) {
        throw std::runtime_error("--ctx is " + std::to_string(*o.context) +
                                 ", but the model supports at most " + std::to_string(max_context));
    }
    if (o.tokenizer.empty()) {
        o.tokenizer = model.is_gguf() ? o.model : o.model.parent_path() / "tokenizer.bin";
    }
    ThreadPool pool(o.threads);
    if (o.bench) {
        run_bench(model, pool, *o.context);
        return;
    }
    if (!o.prompt && o.perplexity_file.empty()) {
        print_model(model);
        return;
    }
    const std::unique_ptr<Tokenizer> tokenizer = load_tokenizer(o.tokenizer, model.config().vocab_size);
    if (o.prompt) {
        run_prompt(model, pool, *tokenizer, o);
    } else {
        run_perplexity(model, pool, *tokenizer, o);
    }
}

}  // namespace

// Wide arguments, so that prompts and paths can hold any character.
int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    _setmode(_fileno(stdout), _O_BINARY);  // write the model's bytes unchanged
    try {
        run(parse_options(argc, argv));
    } catch (const UsageError& e) {
        std::fprintf(stderr, "error: %s\n\n%s", e.what(), kUsage);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
