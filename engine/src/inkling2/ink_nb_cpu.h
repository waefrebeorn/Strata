/* ink_nb_cpu.h — CPU f32 oracle for the Nanbeige strata-vk runner.
 * Same NbModel (Q8ROW weights from slice 2) and same graph semantics as
 * ink_nb_runner.h, written independently in plain f32. Purpose: correctness
 * gate for the VK decode path (identical weights, independent implementation
 * of rope/attn/FFN/loop-norm). No tokenizer: synthetic ids like the bench. */
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "ink_nb_loader.h"

namespace ink2 {
namespace nb_detail {

struct NbCpuCache {
    std::vector<float> k, v; // [nvirt][maxctx][kvdim] / [kvdim_v]
    int nvirt = 0, maxctx = 0, kvdim = 0, kvdim_v = 0;
};

inline void nb_mv(const NbQ8& m, const float* x, float* y)
{
    for (int r = 0; r < m.rows; ++r) {
        const int8_t* row = m.w.data() + (size_t) r * (size_t) m.cols;
        const float s = m.sc[(size_t) r];
        float acc = 0.f;
        for (int c = 0; c < m.cols; ++c) acc += (float) row[c] * x[c];
        y[r] = acc * s;
    }
}

inline void nb_rms(const float* x, const float* w, float* y, int d)
{
    float ss = 0.f;
    for (int i = 0; i < d; ++i) ss += x[i] * x[i];
    const float inv = 1.f / std::sqrt(ss / (float) d + 1e-6f);
    for (int i = 0; i < d; ++i) y[i] = x[i] * inv * w[i];
}

inline void nb_rope(float* x, int head_off, int pos, int rope_dim, float base)
{
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = std::pow(base, -2.f * (float) i / (float) rope_dim);
        const float ang = (float) pos * freq;
        const float c = std::cos(ang), s = std::sin(ang);
        const float x0 = x[head_off + 2 * i], x1 = x[head_off + 2 * i + 1];
        x[head_off + 2 * i] = x0 * c - x1 * s;
        x[head_off + 2 * i + 1] = x0 * s + x1 * c;
    }
}

/* One decode step. Returns argmax token id. */
inline int nb_cpu_step(const NbModel& m, int token, int pos, NbCpuCache& cache, const NbGeom* gp = nullptr)
{
    const NbGeom& g = gp ? *gp : m.g;
    const int D = g.d_model, FF = g.d_ff, NH = g.n_head, NKV = g.n_kv_head, HD = g.head_dim, HDV = g.head_dim_v;
    const int qdim = NH * HD, kvdim = NKV * HD, kvdim_v = NKV * HDV, group = NH / NKV;
    std::vector<float> x(D), xn(D), q(qdim), k(kvdim), v(kvdim_v), att(NH * HDV), tmp(D);
    std::vector<float> gate(FF), up(FF), act(FF), logits((size_t) g.vocab);
    {
        const float s = m.embd.sc[(size_t) token];
        const int8_t* row = m.embd.w.data() + (size_t) token * (size_t) D;
        for (int c = 0; c < D; ++c) x[(size_t) c] = (float) row[c] * s;
    }
    for (int lp = 0; lp < g.n_loops; ++lp) {
        for (int il = 0; il < g.n_layer_phys; ++il) {
            const int vl = lp * g.n_layer_phys + il;
            const NbLayer& L = m.layers[(size_t) il];
            nb_rms(x.data(), L.attn_norm.data(), xn.data(), D);
            nb_mv(L.q, xn.data(), q.data());
            nb_mv(L.k, xn.data(), k.data());
            nb_mv(L.v, xn.data(), v.data());
            for (int h = 0; h < NH; ++h) nb_rope(q.data(), h * HD, pos, g.rope_dim, g.rope_base);
            for (int h = 0; h < NKV; ++h) nb_rope(k.data(), h * HD, pos, g.rope_dim, g.rope_base);
            float* kc = cache.k.data() + ((size_t) vl * cache.maxctx + pos) * kvdim;
            // V cache shares the same layout array in nb_cpu_run (kvdim_v == kvdim when HDV==HD);
            // when HDV != HD the V stride is kvdim_v — handled by cache.kvdim_v below.
            float* vc = cache.v.data() + ((size_t) vl * cache.maxctx + pos) * cache.kvdim_v;
            std::memcpy(kc, k.data(), (size_t) kvdim * 4);
            std::memcpy(vc, v.data(), (size_t) kvdim_v * 4);
            const float scale = 1.f / std::sqrt((float) HD);
            for (int h = 0; h < NH; ++h) {
                const int kvh = h / group;
                std::vector<float> sc((size_t) pos + 1);
                float mx = -1e30f;
                for (int t = 0; t <= pos; ++t) {
                    const float* kr = cache.k.data() + ((size_t) vl * cache.maxctx + t) * kvdim + kvh * HD;
                    float dot = 0.f;
                    for (int j = 0; j < HD; ++j) dot += q[(size_t) h * HD + j] * kr[j];
                    sc[(size_t) t] = dot * scale;
                    mx = std::max(mx, sc[(size_t) t]);
                }
                float sum = 0.f;
                for (int t = 0; t <= pos; ++t) { sc[(size_t) t] = std::exp(sc[(size_t) t] - mx); sum += sc[(size_t) t]; }
                for (int j = 0; j < HDV; ++j) {
                    float acc = 0.f;
                    for (int t = 0; t <= pos; ++t) {
                        const float* vr = cache.v.data() + ((size_t) vl * cache.maxctx + t) * cache.kvdim_v + kvh * HDV;
                        acc += sc[(size_t) t] * vr[j];
                    }
                    att[(size_t) h * HDV + j] = acc / sum;
                }
            }
            nb_mv(L.o, att.data(), tmp.data());
            for (int i = 0; i < D; ++i) x[(size_t) i] += tmp[(size_t) i];
            nb_rms(x.data(), L.ffn_norm.data(), xn.data(), D);
            nb_mv(L.gate, xn.data(), gate.data());
            nb_mv(L.up, xn.data(), up.data());
            for (int i = 0; i < FF; ++i) {
                const float gx = gate[(size_t) i];
                act[(size_t) i] = (gx / (1.f + std::exp(-gx))) * up[(size_t) i];
            }
            nb_mv(L.down, act.data(), tmp.data());
            for (int i = 0; i < D; ++i) x[(size_t) i] += tmp[(size_t) i];
        }
        if (lp + 1 < g.n_loops && !g.skip_loop_final_norm) nb_rms(x.data(), m.out_norm.data(), xn.data(), D), x = xn;
    }
    nb_rms(x.data(), m.out_norm.data(), xn.data(), D);
    nb_mv(m.out, xn.data(), logits.data());
    int best = 0;
    for (int64_t i = 1; i < g.vocab; ++i)
        if (logits[(size_t) i] > logits[(size_t) best]) best = (int) i;
    return best;
}

inline bool nb_cpu_run(const std::string& path, int prompt_len, int gen_len, std::vector<int>& ids, std::string& err)
{
    NbModel m;
    if (!load_nanbeige(path, m, err)) return false;
    NbCpuCache cache;
    cache.nvirt = m.g.n_layer_phys * m.g.n_loops;
    cache.maxctx = prompt_len + gen_len;
    cache.kvdim = m.g.n_kv_head * m.g.head_dim;
    cache.kvdim_v = m.g.n_kv_head * m.g.head_dim_v;
    cache.k.resize((size_t) cache.nvirt * cache.maxctx * cache.kvdim);
    cache.v.resize((size_t) cache.nvirt * cache.maxctx * cache.kvdim_v);
    ids.clear();
    int cur = 0;
    const int total = prompt_len + gen_len - 1;
    for (int pos = 0; pos < total; ++pos) {
        cur = pos < prompt_len ? (int) ((1000 + pos * 37) % m.g.vocab) : ids.back();
        const int nxt = nb_cpu_step(m, cur, pos, cache);
        if (pos >= prompt_len - 1) ids.push_back(nxt);
    }
    return (int) ids.size() == gen_len;
}

} // namespace nb_detail
} // namespace ink2
