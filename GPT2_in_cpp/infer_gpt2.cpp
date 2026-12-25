// Standalone GPT-2 124M CPU inference: KV cache, AVX2/FMA kernels, INT8/Q4 PTQ.
//
// Build:
//   g++ -O3 -march=native -fopenmp -std=c++20 infer_gpt2.cpp -o infer_gpt2
//
// Prompts are token IDs because llmc/tokenizer.h only decodes tokens to bytes.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <immintrin.h>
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

enum class Quant { None, Int8, Q4 };
constexpr int Q4_GROUP = 32;

const char *quant_name(Quant q) {
    if (q == Quant::Int8) return "int8";
    if (q == Quant::Q4) return "q4";
    return "none";
}

struct Matrix {
    int rows = 0;
    int cols = 0;
    Quant quant = Quant::None;
    std::vector<float> f32;
    std::vector<int8_t> q8;
    std::vector<uint8_t> q4;
    std::vector<float> scales;

    size_t bytes() const {
        return f32.size() * sizeof(float) + q8.size() + q4.size() *
               sizeof(uint8_t) + scales.size() * sizeof(float);
    }
};

struct LayerWeights {
    std::vector<float> ln_1_weight;
    std::vector<float> ln_1_bias;
    Matrix attn_qkv_weight;
    std::vector<float> attn_qkv_bias;
    Matrix attn_out_weight;
    std::vector<float> attn_out_bias;
    std::vector<float> ln_2_weight;
    std::vector<float> ln_2_bias;
    Matrix ffn_weight;
    std::vector<float> ffn_bias;
    Matrix ffn_out_weight;
    std::vector<float> ffn_out_bias;
};

struct GPT2Weights {
    GPT2Config config;
    Matrix word_embedding;  // also tied lm_head
    std::vector<float> position_embedding;
    std::vector<LayerWeights> layers;
    std::vector<float> ln_f_weight;
    std::vector<float> ln_f_bias;
};

struct KVCache {
    int layers = 0;
    int maxT = 0;
    int C = 0;
    std::vector<float> k;
    std::vector<float> v;

    void init(int L, int maxT_, int C_) {
        layers = L;
        maxT = maxT_;
        C = C_;
        k.assign(static_cast<size_t>(L) * maxT * C, 0.0f);
        v.assign(static_cast<size_t>(L) * maxT * C, 0.0f);
    }
    float *k_layer(int l) {
        return k.data() + static_cast<size_t>(l) * maxT * C;
    }
    float *v_layer(int l) {
        return v.data() + static_cast<size_t>(l) * maxT * C;
    }
    size_t bytes() const { return (k.size() + v.size()) * sizeof(float); }
};

struct Workspace {
    int capacity_t = 0;
    std::vector<float> x;
    std::vector<float> xnorm;
    std::vector<float> qkv;
    std::vector<float> attn;
    std::vector<float> ffn;
    std::vector<float> ln_f;
    std::vector<float> scores;

    void ensure(int T, int C) {
        if (T > capacity_t) {
            capacity_t = T;
            x.resize(static_cast<size_t>(T) * C);
            xnorm.resize(static_cast<size_t>(T) * C);
            qkv.resize(static_cast<size_t>(T) * 3 * C);
            attn.resize(static_cast<size_t>(T) * C);
            ffn.resize(static_cast<size_t>(T) * 4 * C);
            ln_f.resize(C);
        }
    }
    void ensure_scores(int n) {
        if (static_cast<int>(scores.size()) < n) scores.resize(n);
    }
};

size_t vector_bytes(const std::vector<float> &v) {
    return v.size() * sizeof(float);
}

size_t model_memory_bytes(const GPT2Weights &model) {
    size_t total = model.word_embedding.bytes() +
                   vector_bytes(model.position_embedding) +
                   vector_bytes(model.ln_f_weight) +
                   vector_bytes(model.ln_f_bias);
    for (const auto &lw : model.layers) {
        total += lw.attn_qkv_weight.bytes() +
                 lw.attn_out_weight.bytes() +
                 lw.ffn_weight.bytes() +
                 lw.ffn_out_weight.bytes();
        total += vector_bytes(lw.ln_1_weight) + vector_bytes(lw.ln_1_bias) +
                 vector_bytes(lw.attn_qkv_bias) +
                 vector_bytes(lw.attn_out_bias) +
                 vector_bytes(lw.ln_2_weight) + vector_bytes(lw.ln_2_bias) +
                 vector_bytes(lw.ffn_bias) +
                 vector_bytes(lw.ffn_out_bias);
    }
    return total;
}

std::vector<float> read_vector(FILE *file, size_t n) {
    std::vector<float> v(n);
    if (n > 0) freadCheck(v.data(), sizeof(float), n, file);
    return v;
}

Matrix read_matrix(FILE *file, int rows, int cols, Quant quant) {
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.quant = quant;
    const size_t count = static_cast<size_t>(rows) * cols;

    if (quant == Quant::None) {
        m.f32.resize(count);
        if (count > 0) freadCheck(m.f32.data(), sizeof(float), count, file);
        return m;
    }

    std::vector<float> row(cols);
    if (quant == Quant::Int8) {
        m.q8.resize(count);
        m.scales.resize(rows);
        for (int r = 0; r < rows; r++) {
            freadCheck(row.data(), sizeof(float), cols, file);
            float max_abs = 0.0f;
            for (int c = 0; c < cols; c++) {
                max_abs = std::max(max_abs, std::fabs(row[c]));
            }
            const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
            m.scales[r] = scale;
            int8_t *dst = m.q8.data() + static_cast<size_t>(r) * cols;
            for (int c = 0; c < cols; c++) {
                long q = std::lround(static_cast<double>(row[c]) / scale);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                dst[c] = static_cast<int8_t>(q);
            }
        }
        return m;
    }

    if (cols % Q4_GROUP != 0) {
        throw std::runtime_error("Q4 PTQ requires input dims divisible by 32");
    }
    const int ngroups = cols / Q4_GROUP;
    m.q4.resize(static_cast<size_t>(rows) * (cols / 2));
    m.scales.resize(static_cast<size_t>(rows) * ngroups);
    for (int r = 0; r < rows; r++) {
        freadCheck(row.data(), sizeof(float), cols, file);
        for (int g = 0; g < ngroups; g++) {
            float max_abs = 0.0f;
            for (int j = 0; j < Q4_GROUP; j++) {
                max_abs = std::max(max_abs, std::fabs(row[g * Q4_GROUP + j]));
            }
            const float scale = max_abs > 0.0f ? max_abs / 7.0f : 1.0f;
            m.scales[static_cast<size_t>(r) * ngroups + g] = scale;
            uint8_t nib[Q4_GROUP];
            for (int j = 0; j < Q4_GROUP; j++) {
                long q = std::lround(
                    static_cast<double>(row[g * Q4_GROUP + j]) / scale);
                if (q > 7) q = 7;
                if (q < -7) q = -7;
                // Two's-complement 4-bit stored as unsigned 0..15.
                nib[j] = static_cast<uint8_t>(q < 0 ? q + 16 : q);
            }
            uint8_t *dst = m.q4.data() +
                           static_cast<size_t>(r) * (cols / 2) + g * 16;
            for (int j = 0; j < 16; j++) {
                dst[j] = static_cast<uint8_t>(nib[j] | (nib[j + 16] << 4));
            }
        }
    }
    return m;
}

GPT2Weights load_checkpoint(const std::string &path, Quant quant) {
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

    GPT2Weights model;
    model.config.max_context_length = header[2];
    model.config.vocab_size = header[3];
    model.config.num_layers = header[4];
    model.config.num_heads = header[5];
    model.config.hidden_size = header[6];
    model.config.padding_vocab_size = header[7];

    const GPT2Config &cfg = model.config;
    const int C = cfg.hidden_size;
    const int L = cfg.num_layers;
    const int Vp = cfg.padding_vocab_size;

    // Q4 mode uses group-wise Q4 for transformer linear weights; the tied
    // embedding/lm_head table stays INT8 because naive Q4 on that table
    // collapses GPT-2 PPL.
    const Quant embed_quant = quant == Quant::Q4 ? Quant::Int8 : quant;
    model.word_embedding = read_matrix(file, Vp, C, embed_quant);
    model.position_embedding = read_vector(file, static_cast<size_t>(cfg.max_context_length) * C);
    model.layers.resize(L);

    // Checkpoint order is all layers' parameter 0, then all layers' parameter 1, etc.
    for (int l = 0; l < L; l++) model.layers[l].ln_1_weight = read_vector(file, C);
    for (int l = 0; l < L; l++) model.layers[l].ln_1_bias = read_vector(file, C);
    for (int l = 0; l < L; l++) model.layers[l].attn_qkv_weight = read_matrix(file, 3 * C, C, quant);
    for (int l = 0; l < L; l++) model.layers[l].attn_qkv_bias = read_vector(file, 3 * C);
    for (int l = 0; l < L; l++) model.layers[l].attn_out_weight = read_matrix(file, C, C, quant);
    for (int l = 0; l < L; l++) model.layers[l].attn_out_bias = read_vector(file, C);
    for (int l = 0; l < L; l++) model.layers[l].ln_2_weight = read_vector(file, C);
    for (int l = 0; l < L; l++) model.layers[l].ln_2_bias = read_vector(file, C);
    for (int l = 0; l < L; l++) model.layers[l].ffn_weight = read_matrix(file, 4 * C, C, quant);
    for (int l = 0; l < L; l++) model.layers[l].ffn_bias = read_vector(file, 4 * C);
    for (int l = 0; l < L; l++) model.layers[l].ffn_out_weight = read_matrix(file, C, 4 * C, quant);
    for (int l = 0; l < L; l++) model.layers[l].ffn_out_bias = read_vector(file, C);

    model.ln_f_weight = read_vector(file, C);
    model.ln_f_bias = read_vector(file, C);
    fcloseCheck(file);
    return model;
}

void embedding_row(const Matrix &m, int row, float *out) {
    const int cols = m.cols;
    if (m.quant == Quant::None) {
        std::memcpy(out, m.f32.data() + static_cast<size_t>(row) * cols,
                    static_cast<size_t>(cols) * sizeof(float));
    } else if (m.quant == Quant::Int8) {
        const float scale = m.scales[row];
        const int8_t *src = m.q8.data() + static_cast<size_t>(row) * cols;
        for (int c = 0; c < cols; c++) out[c] = static_cast<float>(src[c]) * scale;
    } else {
        const int ng = cols / Q4_GROUP;
        const uint8_t *packed = m.q4.data() + static_cast<size_t>(row) * (cols / 2);
        const float *scales = m.scales.data() + static_cast<size_t>(row) * ng;
        for (int g = 0; g < ng; g++) {
            const float scale = scales[g];
            const uint8_t *p = packed + g * 16;
            for (int j = 0; j < 16; j++) {
                const int lo = p[j] & 0x0F;
                const int hi = (p[j] >> 4) & 0x0F;
                out[g * Q4_GROUP + j] = static_cast<float>(((lo ^ 8) - 8)) * scale;
                out[g * Q4_GROUP + 16 + j] =
                    static_cast<float>(((hi ^ 8) - 8)) * scale;
            }
        }
    }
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

inline float hsum256_ps(__m256 v) {
    __m128 vlow = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehl_ps(vlow, vlow);
    vlow = _mm_add_ps(vlow, shuf);
    shuf = _mm_shuffle_ps(vlow, vlow, 1);
    vlow = _mm_add_ss(vlow, shuf);
    return _mm_cvtss_f32(vlow);
}

inline float dot_f32_avx(const float *x, const float *w, int n) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(w + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(w + i + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(w + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(w + i + 24), a3);
    }
    for (; i + 8 <= n; i += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(w + i), a0);
    }
    float sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; i < n; i++) sum += x[i] * w[i];
    return sum;
}

// y = x @ W^T + b, scalar FP32.
void linear_scalar_f32(const float *x, int T, const float *W, const float *b,
                       int out_dim, int in_dim, float *y) {
    const int total = T * out_dim;
#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total; idx++) {
        const int t = idx / out_dim;
        const int o = idx - t * out_dim;
        const float *xr = x + static_cast<size_t>(t) * in_dim;
        const float *wr = W + static_cast<size_t>(o) * in_dim;
        float sum = 0.0f;
        for (int i = 0; i < in_dim; i++) sum += xr[i] * wr[i];
        if (b != nullptr) sum += b[o];
        y[idx] = sum;
    }
}

// y = x @ W^T + b, AVX2/FMA FP32. Output-row outer loop reuses each weight
// row across all T tokens (important for prefill).
void linear_fast_f32(const float *x, int T, const float *W, const float *b,
                     int out_dim, int in_dim, float *y) {
#pragma omp parallel for schedule(static)
    for (int o = 0; o < out_dim; o++) {
        const float *wr = W + static_cast<size_t>(o) * in_dim;
        const float bo = b != nullptr ? b[o] : 0.0f;
        for (int t = 0; t < T; t++) {
            const float *xr = x + static_cast<size_t>(t) * in_dim;
            y[static_cast<size_t>(t) * out_dim + o] =
                dot_f32_avx(xr, wr, in_dim) + bo;
        }
    }
}

float dot_int8_scalar(const int8_t *q, const float *x, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += static_cast<float>(q[i]) * x[i];
    return sum;
}

float dot_q4_scalar(const uint8_t *packed, const float *scales,
                    const float *x, int cols) {
    const int ng = cols / Q4_GROUP;
    float sum = 0.0f;
    for (int g = 0; g < ng; g++) {
        float group_sum = 0.0f;
        const uint8_t *p = packed + g * 16;
        for (int j = 0; j < 16; j++) {
            const int lo = p[j] & 0x0F;
            const int hi = (p[j] >> 4) & 0x0F;
            group_sum += static_cast<float>((lo ^ 8) - 8) * x[g * Q4_GROUP + j];
            group_sum += static_cast<float>((hi ^ 8) - 8) *
                         x[g * Q4_GROUP + 16 + j];
        }
        sum += group_sum * scales[g];
    }
    return sum;
}

void linear_quant_scalar(const float *x, int T, const Matrix &W, const float *b,
                         int out_dim, int in_dim, float *y) {
    const int ng = in_dim / Q4_GROUP;
    const int total = T * out_dim;
#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total; idx++) {
        const int t = idx / out_dim;
        const int o = idx - t * out_dim;
        const float *xr = x + static_cast<size_t>(t) * in_dim;
        float sum = 0.0f;
        if (W.quant == Quant::Int8) {
            const int8_t *q = W.q8.data() + static_cast<size_t>(o) * in_dim;
            sum = dot_int8_scalar(q, xr, in_dim) * W.scales[o];
        } else {
            const uint8_t *packed =
                W.q4.data() + static_cast<size_t>(o) * (in_dim / 2);
            const float *scales = W.scales.data() + static_cast<size_t>(o) * ng;
            sum = dot_q4_scalar(packed, scales, xr, in_dim);
        }
        if (b != nullptr) sum += b[o];
        y[idx] = sum;
    }
}

void linear_quant_fast(const float *x, int T, const Matrix &W, const float *b,
                       int out_dim, int in_dim, float *y) {
    if (W.quant == Quant::Int8) {
#pragma omp parallel for schedule(static)
        for (int o = 0; o < out_dim; o++) {
            const int8_t *qr = W.q8.data() + static_cast<size_t>(o) * in_dim;
            const float scale = W.scales[o];
            const float bo = b != nullptr ? b[o] : 0.0f;
            for (int t = 0; t < T; t++) {
                const float *xr = x + static_cast<size_t>(t) * in_dim;
                __m256 acc = _mm256_setzero_ps();
                int i = 0;
                for (; i + 8 <= in_dim; i += 8) {
                    __m128i qbytes =
                        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qr + i));
                    __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qbytes));
                    acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(xr + i), acc);
                }
                float sum = hsum256_ps(acc);
                for (; i < in_dim; i++) sum += static_cast<float>(qr[i]) * xr[i];
                y[static_cast<size_t>(t) * out_dim + o] = sum * scale + bo;
            }
        }
        return;
    }

    const int ng = in_dim / Q4_GROUP;
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
#pragma omp parallel for schedule(static)
    for (int o = 0; o < out_dim; o++) {
        const uint8_t *packed_row =
            W.q4.data() + static_cast<size_t>(o) * (in_dim / 2);
        const float *row_scales = W.scales.data() + static_cast<size_t>(o) * ng;
        const float bo = b != nullptr ? b[o] : 0.0f;
        for (int t = 0; t < T; t++) {
            const float *xr = x + static_cast<size_t>(t) * in_dim;
            __m256 acc = _mm256_setzero_ps();
            for (int g = 0; g < ng; g++) {
                const float scale = row_scales[g];
                const __m256 scv = _mm256_set1_ps(scale);
                const __m128i bytes =
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(
                        packed_row + static_cast<size_t>(g) * 16));
                const __m128i lo = _mm_and_si128(bytes, low_mask);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), low_mask);
                const __m128i lo_signed = _mm_sub_epi8(_mm_xor_si128(lo, eight), eight);
                const __m128i hi_signed = _mm_sub_epi8(_mm_xor_si128(hi, eight), eight);
                const float *xg = xr + g * Q4_GROUP;

                auto consume8 = [&](__m128i qbytes, const float *xp) {
                    __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qbytes));
                    f = _mm256_mul_ps(f, scv);
                    acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(xp), acc);
                };
                consume8(lo_signed, xg);
                consume8(_mm_srli_si128(lo_signed, 8), xg + 8);
                consume8(hi_signed, xg + 16);
                consume8(_mm_srli_si128(hi_signed, 8), xg + 24);
            }
            y[static_cast<size_t>(t) * out_dim + o] = hsum256_ps(acc) + bo;
        }
    }
}

void linear_matrix(const float *x, int T, const Matrix &W, const float *b,
                   float *y, bool fast) {
    if (W.quant == Quant::None) {
        if (fast) {
            linear_fast_f32(x, T, W.f32.data(), b, W.rows, W.cols, y);
        } else {
            linear_scalar_f32(x, T, W.f32.data(), b, W.rows, W.cols, y);
        }
    } else {
        if (fast) {
            linear_quant_fast(x, T, W, b, W.rows, W.cols, y);
        } else {
            linear_quant_scalar(x, T, W, b, W.rows, W.cols, y);
        }
    }
}

void gelu_inplace(float *ffn, size_t n) {
    const float gelu_s = sqrtf(2.0f / 3.14159265358979323846f);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        const float v = ffn[i];
        const float cube = 0.044715f * v * v * v;
        ffn[i] = 0.5f * v * (1.0f + tanhf(gelu_s * (v + cube)));
    }
}

// Multi-head causal self-attention for a prefill chunk.
// qkv: (T, 3C) with q, k, v concatenated per token.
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
                    const float *k =
                        qkv + static_cast<size_t>(j) * stride + C + h * HS;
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

// Single-token attention over cached K/V for positions 0..pos.
void attention_decode_one(const GPT2Weights &model, const float *qkv,
                          const float *kc, const float *vc, int pos,
                          float *attn_out, float *scores) {
    const int C = model.config.hidden_size;
    const int NH = model.config.num_heads;
    const int HS = C / NH;
    const float scale = 1.0f / sqrtf(static_cast<float>(HS));
    for (int h = 0; h < NH; h++) {
        const float *q = qkv + h * HS;
        float maxv = -std::numeric_limits<float>::max();
        for (int j = 0; j <= pos; j++) {
            const float *k = kc + static_cast<size_t>(j) * C + h * HS;
            float dot = 0.0f;
            for (int d = 0; d < HS; d++) dot += q[d] * k[d];
            const float s = dot * scale;
            scores[j] = s;
            if (s > maxv) maxv = s;
        }
        float sum = 0.0f;
        for (int j = 0; j <= pos; j++) {
            const float e = expf(scores[j] - maxv);
            scores[j] = e;
            sum += e;
        }
        const float inv_sum = 1.0f / sum;
        for (int j = 0; j <= pos; j++) scores[j] *= inv_sum;
        float *out = attn_out + h * HS;
        for (int d = 0; d < HS; d++) {
            float acc = 0.0f;
            for (int j = 0; j <= pos; j++) {
                const float *v = vc + static_cast<size_t>(j) * C + h * HS;
                acc += scores[j] * v[d];
            }
            out[d] = acc;
        }
    }
}

void fill_embeddings(const GPT2Weights &model, const int *tokens, int start_pos,
                     int T, float *x) {
    const int C = model.config.hidden_size;
    for (int t = 0; t < T; t++) {
        float *xr = x + static_cast<size_t>(t) * C;
        embedding_row(model.word_embedding, tokens[t], xr);
        const float *pos =
            model.position_embedding.data() +
            static_cast<size_t>(start_pos + t) * C;
        for (int i = 0; i < C; i++) xr[i] += pos[i];
    }
}

// Runs transformer layers for tokens[0..T-1] and leaves final residual stream
// in ws.x. If cache is non-null, writes K/V for positions 0..T-1.
void forward_prefill(const GPT2Weights &model, const int *tokens, int T,
                     Workspace &ws, KVCache *cache, bool fast) {
    const GPT2Config &cfg = model.config;
    const int C = cfg.hidden_size;
    ws.ensure(T, C);
    float *x = ws.x.data();
    float *xnorm = ws.xnorm.data();
    float *qkv = ws.qkv.data();
    float *attn = ws.attn.data();
    float *ffn = ws.ffn.data();

    fill_embeddings(model, tokens, 0, T, x);

    for (int l = 0; l < cfg.num_layers; l++) {
        const LayerWeights &lw = model.layers[l];
        layernorm(x, T, C, lw.ln_1_weight.data(), lw.ln_1_bias.data(), xnorm);
        linear_matrix(xnorm, T, lw.attn_qkv_weight, lw.attn_qkv_bias.data(), qkv, fast);
        if (cache != nullptr) {
            float *kc = cache->k_layer(l);
            float *vc = cache->v_layer(l);
            for (int t = 0; t < T; t++) {
                const float *row = qkv + static_cast<size_t>(t) * 3 * C;
                std::memcpy(kc + static_cast<size_t>(t) * C, row + C,
                            static_cast<size_t>(C) * sizeof(float));
                std::memcpy(vc + static_cast<size_t>(t) * C, row + 2 * C,
                            static_cast<size_t>(C) * sizeof(float));
            }
        }
        causal_attention(model, qkv, T, attn);
        linear_matrix(attn, T, lw.attn_out_weight, lw.attn_out_bias.data(), xnorm, fast);
        for (int t = 0; t < T; t++) {
            float *xr = x + static_cast<size_t>(t) * C;
            const float *ar = xnorm + static_cast<size_t>(t) * C;
            for (int i = 0; i < C; i++) xr[i] += ar[i];
        }

        layernorm(x, T, C, lw.ln_2_weight.data(), lw.ln_2_bias.data(), xnorm);
        linear_matrix(xnorm, T, lw.ffn_weight, lw.ffn_bias.data(), ffn, fast);
        gelu_inplace(ffn, static_cast<size_t>(T) * 4 * C);
        linear_matrix(ffn, T, lw.ffn_out_weight, lw.ffn_out_bias.data(), xnorm, fast);
        for (int t = 0; t < T; t++) {
            float *xr = x + static_cast<size_t>(t) * C;
            const float *fr = xnorm + static_cast<size_t>(t) * C;
            for (int i = 0; i < C; i++) xr[i] += fr[i];
        }
    }
}

void logits_from_last_hidden(const GPT2Weights &model, Workspace &ws, int T,
                             float *logits_out, bool fast) {
    const int C = model.config.hidden_size;
    const float *last_x = ws.x.data() + static_cast<size_t>(T - 1) * C;
    layernorm(last_x, 1, C, model.ln_f_weight.data(), model.ln_f_bias.data(),
              ws.ln_f.data());
    linear_matrix(ws.ln_f.data(), 1, model.word_embedding, nullptr, logits_out, fast);
}

void forward_decode_kv(const GPT2Weights &model, int token, int pos,
                       Workspace &ws, KVCache &cache, bool fast,
                       float *logits_out) {
    const GPT2Config &cfg = model.config;
    const int C = cfg.hidden_size;
    ws.ensure(1, C);
    ws.ensure_scores(static_cast<int>(cache.maxT));
    float *x = ws.x.data();
    float *xnorm = ws.xnorm.data();
    float *qkv = ws.qkv.data();
    float *attn = ws.attn.data();
    float *ffn = ws.ffn.data();

    embedding_row(model.word_embedding, token, x);
    const float *pos_emb =
        model.position_embedding.data() + static_cast<size_t>(pos) * C;
    for (int i = 0; i < C; i++) x[i] += pos_emb[i];

    for (int l = 0; l < cfg.num_layers; l++) {
        const LayerWeights &lw = model.layers[l];
        layernorm(x, 1, C, lw.ln_1_weight.data(), lw.ln_1_bias.data(), xnorm);
        linear_matrix(xnorm, 1, lw.attn_qkv_weight, lw.attn_qkv_bias.data(), qkv, fast);
        float *kc = cache.k_layer(l);
        float *vc = cache.v_layer(l);
        std::memcpy(kc + static_cast<size_t>(pos) * C, qkv + C,
                    static_cast<size_t>(C) * sizeof(float));
        std::memcpy(vc + static_cast<size_t>(pos) * C, qkv + 2 * C,
                    static_cast<size_t>(C) * sizeof(float));
        attention_decode_one(model, qkv, kc, vc, pos, attn, ws.scores.data());
        linear_matrix(attn, 1, lw.attn_out_weight, lw.attn_out_bias.data(), xnorm, fast);
        for (int i = 0; i < C; i++) x[i] += xnorm[i];

        layernorm(x, 1, C, lw.ln_2_weight.data(), lw.ln_2_bias.data(), xnorm);
        linear_matrix(xnorm, 1, lw.ffn_weight, lw.ffn_bias.data(), ffn, fast);
        gelu_inplace(ffn, static_cast<size_t>(4) * C);
        linear_matrix(ffn, 1, lw.ffn_out_weight, lw.ffn_out_bias.data(), xnorm, fast);
        for (int i = 0; i < C; i++) x[i] += xnorm[i];
    }

    layernorm(x, 1, C, model.ln_f_weight.data(), model.ln_f_bias.data(),
              ws.ln_f.data());
    linear_matrix(ws.ln_f.data(), 1, model.word_embedding, nullptr, logits_out, fast);
}

std::vector<int> parse_tokens(const std::string &text) {
    std::string normalized = text;
    for (char &c : normalized) {
        if (c == ',') c = ' ';
    }
    std::istringstream iss(normalized);
    std::vector<int> tokens;
    int token = 0;
    while (iss >> token) tokens.push_back(token);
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

struct PPLResult {
    double ppl = 0.0;
    double mean_nll = 0.0;
    long long tokens = 0;
};

PPLResult evaluate_ppl(const GPT2Weights &model, const std::vector<int> &all,
                       int context, int windows, bool fast) {
    const int V = model.config.vocab_size;
    const int Vp = model.config.padding_vocab_size;
    const int C = model.config.hidden_size;
    if (context <= 0 || windows <= 0) {
        throw std::runtime_error("--ppl-context and --ppl-windows must be > 0");
    }
    if (all.size() < static_cast<size_t>(windows) * context + 1) {
        throw std::runtime_error("PPL token file too short for requested windows/context");
    }
    Workspace ws;
    ws.ensure(context, C);
    std::vector<float> logits_buf(static_cast<size_t>(16) * Vp);
    double total_nll = 0.0;
    long long total_tokens = 0;

    for (int w = 0; w < windows; w++) {
        const int start = w * context;
        for (int i = 0; i < context + 1; i++) {
            const int tok = all[start + i];
            if (tok < 0 || tok >= V) {
                throw std::runtime_error("PPL token ID out of vocabulary range");
            }
        }
        forward_prefill(model, all.data() + start, context, ws, nullptr, fast);
        layernorm(ws.x.data(), context, C, model.ln_f_weight.data(),
                  model.ln_f_bias.data(), ws.xnorm.data());

        for (int p0 = 0; p0 < context; p0 += 16) {
            const int n = std::min(16, context - p0);
            linear_matrix(ws.xnorm.data() + static_cast<size_t>(p0) * C, n,
                          model.word_embedding, nullptr, logits_buf.data(), fast);
            for (int j = 0; j < n; j++) {
                const float *lg = logits_buf.data() + static_cast<size_t>(j) * Vp;
                const int target = all[start + p0 + j + 1];
                float maxv = -std::numeric_limits<float>::max();
                for (int i = 0; i < V; i++) maxv = std::max(maxv, lg[i]);
                double sum = 0.0;
                for (int i = 0; i < V; i++) {
                    sum += std::exp(static_cast<double>(lg[i]) - maxv);
                }
                total_nll += static_cast<double>(maxv) + std::log(sum) -
                             static_cast<double>(lg[target]);
                total_tokens++;
            }
        }
    }
    PPLResult res;
    res.tokens = total_tokens;
    res.mean_nll = total_nll / static_cast<double>(total_tokens);
    res.ppl = std::exp(res.mean_nll);
    return res;
}

void print_usage(const char *argv0) {
    std::cout
        << "Usage: " << argv0 << " [options]\n"
        << "  --ckpt PATH             checkpoint (default data/gpt2_124M_finetuned.bin)\n"
        << "  --tokenizer PATH        tokenizer binary (default data/gpt2_tokenizer.bin)\n"
        << "  --tokens LIST           comma/whitespace-separated prompt token IDs\n"
        << "  --tokens-file PATH      file containing prompt token IDs\n"
        << "  --max-new-tokens N      tokens to generate (default 32; 0 = prefill only)\n"
        << "  --temperature T         sampling temperature; <=0 = greedy (default 0.8)\n"
        << "  --top-k K               top-k sampling; 0 disables (default 50)\n"
        << "  --seed S                RNG seed (default 1337)\n"
        << "  --bench                 print prefill/decode timing + peak RSS\n"
        << "  --dump-logits PATH      write last-position FP32 logits (padded vocab)\n"
        << "  --no-cache              disable KV cache (recompute full prefix)\n"
        << "  --kernel fast|scalar    matmul kernel (default fast: AVX2/FMA + OpenMP)\n"
        << "  --quant none|int8|q4    weight quantization (default none; q4 = Q4 linear + INT8 embedding)\n"
        << "  --ppl-file PATH         token IDs for perplexity evaluation\n"
        << "  --ppl-context N         PPL context length (default 512)\n"
        << "  --ppl-windows N         PPL non-overlapping windows (default 32)\n"
        << "  -h, --help              show this help\n";
}

}  // namespace

int main(int argc, char **argv) {
    try {
        std::string ckpt_path = "data/gpt2_124M_finetuned.bin";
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
        bool use_cache = true;
        bool fast = true;
        Quant quant = Quant::None;
        std::string dump_logits_path;
        std::string ppl_file;
        int ppl_context = 512;
        int ppl_windows = 32;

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
            } else if (arg == "--no-cache") {
                use_cache = false;
            } else if (arg == "--kernel") {
                const std::string v = need_value("--kernel");
                if (v == "fast") fast = true;
                else if (v == "scalar") fast = false;
                else throw std::runtime_error("--kernel must be fast or scalar");
            } else if (arg == "--quant") {
                const std::string v = need_value("--quant");
                if (v == "none") quant = Quant::None;
                else if (v == "int8") quant = Quant::Int8;
                else if (v == "q4") quant = Quant::Q4;
                else throw std::runtime_error("--quant must be none, int8, or q4");
            } else if (arg == "--dump-logits") {
                dump_logits_path = need_value("--dump-logits");
            } else if (arg == "--ppl-file") {
                ppl_file = need_value("--ppl-file");
            } else if (arg == "--ppl-context") {
                ppl_context = std::stoi(need_value("--ppl-context"));
            } else if (arg == "--ppl-windows") {
                ppl_windows = std::stoi(need_value("--ppl-windows"));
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

        GPT2Weights model = load_checkpoint(ckpt_path, quant);
        const GPT2Config &cfg = model.config;
        const int V = cfg.vocab_size;
        const int Vp = cfg.padding_vocab_size;
        const size_t weight_bytes = model_memory_bytes(model);

        if (!ppl_file.empty()) {
            std::vector<int> all = read_tokens_file(ppl_file);
            const double t0 = now_seconds();
            PPLResult r = evaluate_ppl(model, all, ppl_context, ppl_windows, fast);
            const double elapsed = now_seconds() - t0;
            std::cout << std::fixed << std::setprecision(6)
                      << "ppl: " << r.ppl << "\n"
                      << "mean_nll: " << r.mean_nll << "\n"
                      << "tokens: " << r.tokens << "\n"
                      << "windows: " << ppl_windows << "\n"
                      << "context: " << ppl_context << "\n"
                      << "quant: " << quant_name(quant) << "\n"
                      << "kernel: " << (fast ? "fast" : "scalar") << "\n"
                      << "model_bytes: " << weight_bytes << "\n"
                      << "peak_rss_mib: "
                      << static_cast<double>(peak_rss_kib()) / 1024.0 << "\n"
                      << "elapsed_s: " << elapsed << "\n";
            return 0;
        }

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
        KVCache cache;
        if (use_cache) cache.init(cfg.num_layers, cfg.max_context_length, cfg.hidden_size);
        std::vector<float> logits(Vp);
        std::vector<int> tokens = prompt;
        std::vector<int> generated;

        const int prompt_len = static_cast<int>(tokens.size());
        double prefill_start = now_seconds();
        forward_prefill(model, tokens.data(), prompt_len, ws,
                        use_cache ? &cache : nullptr, fast);
        logits_from_last_hidden(model, ws, prompt_len, logits.data(), fast);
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
                int next_token;
                if (use_cache) {
                    const int pos = static_cast<int>(prompt.size()) + g - 1;
                    const int input_tok = tokens.back();
                    forward_decode_kv(model, input_tok, pos, ws, cache, fast,
                                      logits.data());
                } else {
                    const int cur_len = static_cast<int>(tokens.size());
                    forward_prefill(model, tokens.data(), cur_len, ws, nullptr,
                                    fast);
                    logits_from_last_hidden(model, ws, cur_len, logits.data(), fast);
                }
                next_token = sample_token(logits.data(), V, temperature, top_k,
                                          &rng_state);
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
            std::cout << "kernel: " << (fast ? "fast" : "scalar") << "\n";
            std::cout << "quant: " << quant_name(quant) << "\n";
            std::cout << "cache: " << (use_cache ? "kv" : "none") << "\n";
            std::cout << "model_bytes: " << weight_bytes << "\n";
            std::cout << "kv_cache_bytes: " << (use_cache ? cache.bytes() : 0) << "\n";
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
