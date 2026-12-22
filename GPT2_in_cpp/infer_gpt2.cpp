// Standalone GPT-2 124M FP32 inference baseline (no KV cache, no autograd).
//
// Build:
//   g++ -O3 -march=native -fopenmp -std=c++20 infer_gpt2.cpp -o infer_gpt2
//
// Prompts are token IDs because llmc/tokenizer.h only decodes tokens to bytes.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "llmc/tokenizer.h"

namespace {

struct GPT2Config {
    int max_context_length = 0;
    int vocab_size = 0;
    int padding_vocab_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int hidden_size = 0;
};

struct LayerWeights {
    float *ln_1_weight = nullptr;
    float *ln_1_bias = nullptr;
    float *attn_qkv_weight = nullptr;
    float *attn_qkv_bias = nullptr;
    float *attn_out_weight = nullptr;
    float *attn_out_bias = nullptr;
    float *ln_2_weight = nullptr;
    float *ln_2_bias = nullptr;
    float *ffn_weight = nullptr;
    float *ffn_bias = nullptr;
    float *ffn_out_weight = nullptr;
    float *ffn_out_bias = nullptr;
};

struct GPT2Weights {
    GPT2Config config;
    std::vector<float> storage;

    // tied lm_head: logits = ln_f(x) @ word_embedding^T
    float *word_embedding = nullptr;
    float *position_embedding = nullptr;
    std::vector<LayerWeights> layers;
    float *ln_f_weight = nullptr;
    float *ln_f_bias = nullptr;
};

struct Workspace {
    int capacity_t = 0;
    std::vector<float> x;
    std::vector<float> xnorm;
    std::vector<float> qkv;
    std::vector<float> attn;
    std::vector<float> ffn;
    std::vector<float> ln_f;

    void ensure(int T, int C) {
        if (T <= capacity_t) return;
        capacity_t = T;
        x.resize(static_cast<size_t>(T) * C);
        xnorm.resize(static_cast<size_t>(T) * C);
        qkv.resize(static_cast<size_t>(T) * 3 * C);
        attn.resize(static_cast<size_t>(T) * C);
        ffn.resize(static_cast<size_t>(T) * 4 * C);
        ln_f.resize(C);
    }
};

size_t parameter_count(const GPT2Config &c) {
    const size_t C = c.hidden_size;
    const size_t per_layer = 12 * C * C + 13 * C;
    return static_cast<size_t>(c.padding_vocab_size) * C +
           static_cast<size_t>(c.max_context_length) * C +
           static_cast<size_t>(c.num_layers) * per_layer + 2 * C;
}

GPT2Weights load_checkpoint(const std::string &path) {
    FILE *file = fopenCheck(path.c_str(), "rb");
    int header[256] = {};
    freadCheck(header, sizeof(int), 256, file);

    if (header[0] != 20240326) {
        fcloseCheck(file);
        throw std::runtime_error("Bad magic number in checkpoint: " + path);
    }
    if (header[1] != 3) {
        fcloseCheck(file);
        throw std::runtime_error("Unsupported checkpoint version: " + path);
    }

    GPT2Config cfg;
    cfg.max_context_length = header[2];
    cfg.vocab_size = header[3];
    cfg.num_layers = header[4];
    cfg.num_heads = header[5];
    cfg.hidden_size = header[6];
    cfg.padding_vocab_size = header[7];

    GPT2Weights model;
    model.config = cfg;
    model.storage.resize(parameter_count(cfg));

    size_t offset = 0;
    auto take = [&](size_t n) -> float * {
        float *ptr = model.storage.data() + offset;
        offset += n;
        return ptr;
    };

    const int C = cfg.hidden_size;
    const int L = cfg.num_layers;
    const int Vp = cfg.padding_vocab_size;
    const int maxT = cfg.max_context_length;

    model.word_embedding = take(static_cast<size_t>(Vp) * C);
    model.position_embedding = take(static_cast<size_t>(maxT) * C);

    model.layers.resize(L);
    // Checkpoint order is all layers' parameter 0, then all layers' parameter 1, etc.
    for (int l = 0; l < L; l++) model.layers[l].ln_1_weight = take(C);
    for (int l = 0; l < L; l++) model.layers[l].ln_1_bias = take(C);
    for (int l = 0; l < L; l++) model.layers[l].attn_qkv_weight = take(static_cast<size_t>(3) * C * C);
    for (int l = 0; l < L; l++) model.layers[l].attn_qkv_bias = take(static_cast<size_t>(3) * C);
    for (int l = 0; l < L; l++) model.layers[l].attn_out_weight = take(static_cast<size_t>(C) * C);
    for (int l = 0; l < L; l++) model.layers[l].attn_out_bias = take(C);
    for (int l = 0; l < L; l++) model.layers[l].ln_2_weight = take(C);
    for (int l = 0; l < L; l++) model.layers[l].ln_2_bias = take(C);
    for (int l = 0; l < L; l++) model.layers[l].ffn_weight = take(static_cast<size_t>(4) * C * C);
    for (int l = 0; l < L; l++) model.layers[l].ffn_bias = take(static_cast<size_t>(4) * C);
    for (int l = 0; l < L; l++) model.layers[l].ffn_out_weight = take(static_cast<size_t>(C) * 4 * C);
    for (int l = 0; l < L; l++) model.layers[l].ffn_out_bias = take(C);

    model.ln_f_weight = take(C);
    model.ln_f_bias = take(C);

    freadCheck(model.storage.data(), sizeof(float), model.storage.size(), file);
    fcloseCheck(file);
    return model;
}

inline double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

long peak_rss_kib() {
    struct rusage ru {};
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss;
}

// LayerNorm over rows of x: (T, C) -> (T, C).
// Matches tinytorch.hpp: eps=1e-5, biased variance.
void layernorm(const float *x, int T, int C, const float *weight,
               const float *bias, float *out) {
    const float eps = 1e-5f;
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float *in = x + static_cast<size_t>(t) * C;
        float *o = out + static_cast<size_t>(t) * C;

        float sum = 0.0f;
        for (int i = 0; i < C; i++) sum += in[i];
        const float mean = sum / static_cast<float>(C);

        float var_sum = 0.0f;
        for (int i = 0; i < C; i++) {
            const float diff = in[i] - mean;
            var_sum += diff * diff;
        }
        const float rstd = 1.0f / sqrtf(var_sum / static_cast<float>(C) + eps);

        for (int i = 0; i < C; i++) {
            o[i] = (in[i] - mean) * rstd * weight[i] + bias[i];
        }
    }
}

// y = x @ W^T + b
// x: (T, in_dim), W: (out_dim, in_dim), b: (out_dim), y: (T, out_dim)
void linear(const float *x, int T, const float *W, const float *b,
            int out_dim, int in_dim, float *y) {
    const int total = T * out_dim;
#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total; idx++) {
        const int t = idx / out_dim;
        const int o = idx - t * out_dim;
        const float *xr = x + static_cast<size_t>(t) * in_dim;
        const float *wr = W + static_cast<size_t>(o) * in_dim;
        float sum = 0.0f;
        for (int i = 0; i < in_dim; i++) {
            sum += xr[i] * wr[i];
        }
        if (b != nullptr) sum += b[o];
        y[idx] = sum;
    }
}

// Multi-head causal self-attention.
// qkv: (T, 3C) with q, k, v concatenated per token.
// attn_out: (T, C), already concatenated across heads.
void causal_attention(const GPT2Weights &model, const float *qkv, int T,
                      float *attn_out) {
    const int C = model.config.hidden_size;
    const int NH = model.config.num_heads;
    const int HS = C / NH;
    const int stride = 3 * C;
    const float scale = 1.0f / sqrtf(static_cast<float>(HS));

#pragma omp parallel
    {
        std::vector<float> probs(static_cast<size_t>(T));
#pragma omp for collapse(2) schedule(static)
        for (int h = 0; h < NH; h++) {
            for (int i = 0; i < T; i++) {
                const float *q = qkv + static_cast<size_t>(i) * stride + h * HS;

                float maxv = -std::numeric_limits<float>::max();
                for (int j = 0; j <= i; j++) {
                    const float *k = qkv + static_cast<size_t>(j) * stride + C + h * HS;
                    float dot = 0.0f;
                    for (int d = 0; d < HS; d++) dot += q[d] * k[d];
                    const float s = dot * scale;
                    probs[j] = s;
                    if (s > maxv) maxv = s;
                }

                float sum = 0.0f;
                for (int j = 0; j <= i; j++) {
                    const float e = expf(probs[j] - maxv);
                    probs[j] = e;
                    sum += e;
                }
                const float inv_sum = 1.0f / sum;
                for (int j = 0; j <= i; j++) probs[j] *= inv_sum;

                float *out = attn_out + static_cast<size_t>(i) * C + h * HS;
                for (int d = 0; d < HS; d++) {
                    float acc = 0.0f;
                    for (int j = 0; j <= i; j++) {
                        const float *v =
                            qkv + static_cast<size_t>(j) * stride + 2 * C + h * HS;
                        acc += probs[j] * v[d];
                    }
                    out[d] = acc;
                }
            }
        }
    }
}

// Run the transformer for tokens[0..T-1] and write the final-position
// logits (padded vocab size) to logits_out.
void forward_last_logits(const GPT2Weights &model, const int *tokens, int T,
                         Workspace &ws, float *logits_out) {
    const GPT2Config &cfg = model.config;
    const int C = cfg.hidden_size;
    const int Vp = cfg.padding_vocab_size;

    ws.ensure(T, C);
    float *x = ws.x.data();
    float *xnorm = ws.xnorm.data();
    float *qkv = ws.qkv.data();
    float *attn = ws.attn.data();
    float *ffn = ws.ffn.data();

    // Token + position embeddings.
    for (int t = 0; t < T; t++) {
        const float *tok_emb =
            model.word_embedding + static_cast<size_t>(tokens[t]) * C;
        const float *pos_emb =
            model.position_embedding + static_cast<size_t>(t) * C;
        float *xr = x + static_cast<size_t>(t) * C;
        for (int i = 0; i < C; i++) xr[i] = tok_emb[i] + pos_emb[i];
    }

    const float gelu_s = sqrtf(2.0f / 3.14159265358979323846f);
    for (int l = 0; l < cfg.num_layers; l++) {
        const LayerWeights &lw = model.layers[l];

        // Attention block.
        layernorm(x, T, C, lw.ln_1_weight, lw.ln_1_bias, xnorm);
        linear(xnorm, T, lw.attn_qkv_weight, lw.attn_qkv_bias, 3 * C, C, qkv);
        causal_attention(model, qkv, T, attn);
        linear(attn, T, lw.attn_out_weight, lw.attn_out_bias, C, C, xnorm);
        for (int t = 0; t < T; t++) {
            float *xr = x + static_cast<size_t>(t) * C;
            const float *ar = xnorm + static_cast<size_t>(t) * C;
            for (int i = 0; i < C; i++) xr[i] += ar[i];
        }

        // MLP block.
        layernorm(x, T, C, lw.ln_2_weight, lw.ln_2_bias, xnorm);
        linear(xnorm, T, lw.ffn_weight, lw.ffn_bias, 4 * C, C, ffn);
        const size_t ffn_total = static_cast<size_t>(T) * 4 * C;
        for (size_t i = 0; i < ffn_total; i++) {
            const float v = ffn[i];
            const float cube = 0.044715f * v * v * v;
            ffn[i] = 0.5f * v * (1.0f + tanhf(gelu_s * (v + cube)));
        }
        linear(ffn, T, lw.ffn_out_weight, lw.ffn_out_bias, C, 4 * C, xnorm);
        for (int t = 0; t < T; t++) {
            float *xr = x + static_cast<size_t>(t) * C;
            const float *fr = xnorm + static_cast<size_t>(t) * C;
            for (int i = 0; i < C; i++) xr[i] += fr[i];
        }
    }

    // Final LayerNorm + tied lm_head, only for the last token.
    const float *last_x = x + static_cast<size_t>(T - 1) * C;
    layernorm(last_x, 1, C, model.ln_f_weight, model.ln_f_bias, ws.ln_f.data());
    linear(ws.ln_f.data(), 1, model.word_embedding, nullptr, Vp, C, logits_out);
}

std::vector<int> parse_tokens(const std::string &text) {
    std::string normalized = text;
    for (char &c : normalized) {
        if (c == ',') c = ' ';
    }
    std::istringstream iss(normalized);
    std::vector<int> tokens;
    int token = 0;
    while (iss >> token) {
        tokens.push_back(token);
    }
    if (!iss.eof()) {
        throw std::runtime_error("Failed to parse token IDs (use comma/whitespace-separated integers)");
    }
    return tokens;
}

std::vector<int> read_tokens_file(const std::string &path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Could not open tokens file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return parse_tokens(ss.str());
}

float random_f32(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return static_cast<float>((x * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

int sample_token(const float *logits, int V, float temperature, int top_k,
                 uint64_t *rng_state) {
    const int k = (top_k > 0 && top_k < V) ? top_k : V;
    if (temperature <= 0.0f || k == 1) {
        int best = 0;
        float best_val = logits[0];
        for (int i = 1; i < V; i++) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best = i;
            }
        }
        return best;
    }

    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    if (k < V) {
        std::nth_element(
            idx.begin(), idx.begin() + k, idx.end(),
            [&](int a, int b) {
                if (logits[a] != logits[b]) return logits[a] > logits[b];
                return a < b;
            });
        idx.resize(k);
    }

    float maxv = -std::numeric_limits<float>::infinity();
    for (int id : idx) {
        const float v = logits[id] / temperature;
        if (v > maxv) maxv = v;
    }

    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        const float e = expf(logits[idx[i]] / temperature - maxv);
        probs[i] = e;
        sum += e;
    }

    const float coin = random_f32(rng_state);
    float cdf = 0.0f;
    for (int i = 0; i < k; i++) {
        cdf += probs[i] / sum;
        if (coin < cdf) return idx[i];
    }
    return idx.back();
}

void dump_logits_file(const std::string &path, const float *logits, size_t n) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Could not open logits output file: " + path);
    out.write(reinterpret_cast<const char *>(logits),
              static_cast<std::streamsize>(n * sizeof(float)));
    if (!out) throw std::runtime_error("Failed to write logits file: " + path);
}

void print_usage(const char *argv0) {
    std::cout
        << "Usage: " << argv0 << " [options]\n"
        << "  --ckpt PATH             checkpoint (default data/gpt2_124M.bin)\n"
        << "  --tokenizer PATH        tokenizer binary (default data/gpt2_tokenizer.bin)\n"
        << "  --tokens LIST           comma/whitespace-separated prompt token IDs\n"
        << "  --tokens-file PATH      file containing prompt token IDs\n"
        << "  --max-new-tokens N      tokens to generate (default 32; 0 = prefill only)\n"
        << "  --temperature T         sampling temperature; <=0 = greedy (default 0.8)\n"
        << "  --top-k K               top-k sampling; 0 disables (default 50)\n"
        << "  --seed S                RNG seed (default 1337)\n"
        << "  --bench                 print prefill/decode timing + peak RSS\n"
        << "  --dump-logits PATH      write last-position FP32 logits (padded vocab)\n"
        << "  -h, --help              show this help\n";
}

}  // namespace

int main(int argc, char **argv) {
    try {
        std::string ckpt_path = "data/gpt2_124M.bin";
        std::string tokenizer_path = "data/gpt2_tokenizer.bin";
        std::string tokens_arg;
        std::string tokens_file;
        bool have_tokens_arg = false;
        bool have_tokens_file = false;
        int max_new_tokens = 32;
        float temperature = 0.8f;
        int top_k = 50;
        uint64_t seed = 1337;
        bool bench = false;
        std::string dump_logits_path;

        for (int i = 1; i < argc; i++) {
            const std::string arg = argv[i];
            auto need_value = [&](const char *name) -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error(std::string("Missing value for ") + name);
                }
                return argv[++i];
            };
            if (arg == "--ckpt") {
                ckpt_path = need_value("--ckpt");
            } else if (arg == "--tokenizer") {
                tokenizer_path = need_value("--tokenizer");
            } else if (arg == "--tokens") {
                tokens_arg = need_value("--tokens");
                have_tokens_arg = true;
            } else if (arg == "--tokens-file") {
                tokens_file = need_value("--tokens-file");
                have_tokens_file = true;
            } else if (arg == "--max-new-tokens") {
                max_new_tokens = std::stoi(need_value("--max-new-tokens"));
            } else if (arg == "--temperature") {
                temperature = std::stof(need_value("--temperature"));
            } else if (arg == "--top-k") {
                top_k = std::stoi(need_value("--top-k"));
            } else if (arg == "--seed") {
                seed = std::stoull(need_value("--seed"));
            } else if (arg == "--bench") {
                bench = true;
            } else if (arg == "--dump-logits") {
                dump_logits_path = need_value("--dump-logits");
            } else if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else {
                throw std::runtime_error("Unknown argument: " + arg);
            }
        }

        if (max_new_tokens < 0) throw std::runtime_error("--max-new-tokens must be >= 0");
        if (have_tokens_arg && have_tokens_file) {
            throw std::runtime_error("Use only one of --tokens or --tokens-file");
        }

        GPT2Weights model = load_checkpoint(ckpt_path);
        const GPT2Config &cfg = model.config;
        const int V = cfg.vocab_size;
        const int Vp = cfg.padding_vocab_size;

        Tokenizer tokenizer{};
        tokenizer_init(&tokenizer, tokenizer_path.c_str());

        std::vector<int> prompt;
        if (have_tokens_file) {
            prompt = read_tokens_file(tokens_file);
        } else if (have_tokens_arg) {
            prompt = parse_tokens(tokens_arg);
        } else {
            const int eot = tokenizer.init_ok ? tokenizer.eot_token : 50256;
            prompt.push_back(eot);
        }
        if (prompt.empty()) throw std::runtime_error("Prompt is empty");
        for (int tok : prompt) {
            if (tok < 0 || tok >= V) {
                throw std::runtime_error("Prompt token ID out of vocabulary range");
            }
        }
        if (static_cast<int>(prompt.size()) + max_new_tokens > cfg.max_context_length) {
            throw std::runtime_error("Prompt + --max-new-tokens exceeds model context length");
        }
        uint64_t rng_state = seed ? seed : 0x9E3779B97F4A7C15ULL;

        Workspace ws;
        std::vector<float> logits(Vp);
        std::vector<int> tokens = prompt;
        std::vector<int> generated;

        double prefill_start = now_seconds();
        forward_last_logits(model, tokens.data(), static_cast<int>(tokens.size()), ws,
                            logits.data());
        double prefill_s = now_seconds() - prefill_start;

        if (!dump_logits_path.empty()) {
            dump_logits_file(dump_logits_path, logits.data(), logits.size());
        }

        double ttft_s = prefill_s;
        if (max_new_tokens > 0) {
            int next_token = sample_token(logits.data(), V, temperature, top_k, &rng_state);
            ttft_s = now_seconds() - prefill_start;
            generated.push_back(next_token);
            tokens.push_back(next_token);
        }

        const int decode_tokens = max_new_tokens > 1 ? max_new_tokens - 1 : 0;
        double decode_s = 0.0;
        if (max_new_tokens > 1) {
            double decode_start = now_seconds();
            for (int g = 1; g < max_new_tokens; g++) {
                forward_last_logits(model, tokens.data(), static_cast<int>(tokens.size()),
                                    ws, logits.data());
                int next_token = sample_token(logits.data(), V, temperature, top_k, &rng_state);
                generated.push_back(next_token);
                tokens.push_back(next_token);
            }
            decode_s = now_seconds() - decode_start;
        }

        if (bench) {
            std::cout << std::fixed << std::setprecision(3);
            std::cout << "prompt_tokens: " << prompt.size() << "\n";
            std::cout << "new_tokens: " << max_new_tokens << "\n";
            std::cout << "prefill_ms: " << prefill_s * 1000.0 << "\n";
            std::cout << "ttft_ms: " << ttft_s * 1000.0 << "\n";
            std::cout << "decode_tokens: " << decode_tokens << "\n";
            std::cout << "decode_ms: " << decode_s * 1000.0 << "\n";
            if (decode_tokens > 0) {
                std::cout << "decode_tok_s: "
                          << static_cast<double>(decode_tokens) / decode_s << "\n";
            }
            if (max_new_tokens > 0) {
                std::cout << "total_tok_s: "
                          << static_cast<double>(max_new_tokens) / (ttft_s + decode_s) << "\n";
            }
            std::cout << "peak_rss_mib: "
                      << static_cast<double>(peak_rss_kib()) / 1024.0 << "\n";
        }

        if (!dump_logits_path.empty() && max_new_tokens == 0 && !bench) {
            std::cout << "dumped_logits: " << dump_logits_path << " (" << logits.size()
                      << " floats)\n";
        }

        if (max_new_tokens > 0) {
            std::cout << "generated: ";
            for (int tok : generated) {
                const char *piece = tokenizer_decode(&tokenizer, static_cast<uint32_t>(tok));
                if (piece != nullptr) {
                    safe_printf(piece);
                } else {
                    std::cout << tok << " ";
                }
            }
            std::cout << "\n";
        }

        tokenizer_free(&tokenizer);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
