/* ink_nb_loader.h — Nanbeige (dense looped transformer) GGUF probe for strata-vk.
 * Slice 1 of the nanbeige runner: architecture recognition + geometry + tensor
 * census against strata::GgufModel. The runner itself (vk_rt composition +
 * K-quant -> SK_W8 transcode) builds on this probe; until it lands, open_into
 * fails with an explicit message instead of a misleading inkling arch error.
 * Geometry probed firsthand from Nanbeige/Nanbeige4.3-3B-GGUF Q4_K_M. */
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <memory>
#include <thread>
#include <vector>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/dequant.hpp"

namespace ink2 {
namespace nb_detail {

struct NbGeom {
    int n_layer_phys = 0, n_loops = 1, d_model = 0, d_ff = 0;
    int n_head = 0, n_kv_head = 0, head_dim = 0, head_dim_v = 0, rope_dim = 0;
    float rope_base = 0.f, eps = 1e-6f;
    int64_t ctx_len = 0, vocab = 0;
    bool skip_loop_final_norm = false;
};

/* Fill g from metadata; validate every expected tensor exists (22 phys layers
 * x {attn_norm, attn_q, attn_k, attn_v, attn_output, ffn_norm, ffn_gate,
 * ffn_up, ffn_down} + token_embd/output/output_norm). Returns false with err
 * on the first problem. Census (name -> type/shape of layer 0 + globals) is
 * appended to *census when non-null. */
inline bool probe_nanbeige(const strata::GgufModel& model, NbGeom& g, std::string& err, std::string* census = nullptr)
{
    const auto& meta = model.meta();
    auto num = [&](const char* k, double dflt) -> double {
        const auto* v = meta.get(k);
        return v ? v->num() : dflt;
    };
    g.n_layer_phys = (int) num("nanbeige.block_count", 0);
    g.n_loops = (int) num("nanbeige.num_loops", 1);
    g.d_model = (int) num("nanbeige.embedding_length", 0);
    g.d_ff = (int) num("nanbeige.feed_forward_length", 0);
    g.n_head = (int) num("nanbeige.attention.head_count", 0);
    g.n_kv_head = (int) num("nanbeige.attention.head_count_kv", 0);
    g.rope_dim = (int) num("nanbeige.rope.dimension_count", 0);
    g.rope_base = (float) num("nanbeige.rope.freq_base", 10000.0);
    g.eps = (float) num("nanbeige.attention.layer_norm_rms_epsilon", 1e-6);
    g.ctx_len = (int64_t) num("nanbeige.context_length", 0);
    if (const auto* v = meta.get("nanbeige.skip_loop_final_norm")) g.skip_loop_final_norm = v->u != 0;
    if (g.n_layer_phys <= 0 || g.n_loops < 1 || g.d_model <= 0 || g.d_ff <= 0 || g.n_head <= 0 || g.n_kv_head <= 0) {
        err = "nanbeige: missing/invalid geometry keys";
        return false;
    }
    g.head_dim = (int) num("nanbeige.attention.key_length", g.d_model / g.n_head);
    g.head_dim_v = (int) num("nanbeige.attention.value_length", g.head_dim);
    const strata::TensorInfo* emb = model.find("token_embd.weight");
    if (!emb || emb->shape.size() < 2) { err = "nanbeige: missing token_embd.weight"; return false; }
    g.vocab = (int64_t) emb->shape[1];
    static const char* kLayerTensors[] = { "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                           "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight",
                                           "ffn_up.weight", "ffn_down.weight" };
    for (int il = 0; il < g.n_layer_phys; ++il) {
        for (const char* tn : kLayerTensors) {
            const std::string name = "blk." + std::to_string(il) + "." + tn;
            if (!model.find(name)) { err = "nanbeige: missing tensor " + name; return false; }
        }
    }
    for (const char* tn : { "output.weight", "output_norm.weight" })
        if (!model.find(tn)) { err = std::string("nanbeige: missing tensor ") + tn; return false; }
    if (census) {
        char buf[512];
        auto sh = [&](const char* tn) {
            const auto* t = model.find(tn);
            std::string s = t ? t->type_name() : "?";
            if (t) for (auto d : t->shape) { s += "x"; s += std::to_string(d); }
            return s;
        };
        snprintf(buf, sizeof buf,
                 "[nanbeige] geom phys=%d loops=%d virtual=%d d=%d ff=%d heads=%d kv=%d hd=%d rope_dim=%d rope_base=%.3g ctx=%lld vocab=%lld skip_final_norm=%d\n",
                 g.n_layer_phys, g.n_loops, g.n_layer_phys * g.n_loops, g.d_model, g.d_ff, g.n_head,
                 g.n_kv_head, g.head_dim, g.rope_dim, (double) g.rope_base, (long long) g.ctx_len,
                 (long long) g.vocab, (int) g.skip_loop_final_norm);
        *census += buf;
        for (const char* tn : { "token_embd.weight", "output.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                                "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate.weight",
                                "blk.0.ffn_up.weight", "blk.0.ffn_down.weight" }) {
            *census += "  " + std::string(tn) + " " + sh(tn) + "\n";
        }
    }
    return true;
}

inline const uint8_t* nb_tensor_data(const strata::GgufModel& model, const strata::TensorInfo* ti)
{
    size_t sh = 0;
    const auto* t = model.find(ti->name, &sh);
    return t ? model.shard(sh).tensor_data(*t) : nullptr;
}

/* Q8ROW matrix: int8 [rows][cols] + per-row f32 scale. Layout consumed by
 * ink_linear_q8row_mv (binding0 int8 + scale view, binding2 out). */
struct NbQ8 {
    std::vector<int8_t> w;
    std::vector<float> sc;
    int rows = 0, cols = 0;
};
struct NbLayer {
    NbQ8 q, k, v, o, gate, up, down;
    std::vector<float> attn_norm, ffn_norm;
};
struct NbModel {
    NbGeom g;
    NbQ8 embd, out;
    std::vector<float> out_norm;
    std::vector<NbLayer> layers;
};

/* Transcode one GGUF matrix -> Q8ROW (dequant f32 via strata quant, per-row
 * symmetric int8). Rows are parallelized over hardware threads. */
inline bool transcode_q8row(const strata::GgufModel& model, const char* name, NbQ8& m, std::string& err)
{
    const auto* ti = model.find(name);
    if (!ti || ti->shape.size() != 2) { err = std::string("nanbeige transcode: bad tensor ") + name; return false; }
    const int64_t cols = (int64_t) ti->shape[0], rows = (int64_t) ti->shape[1];
    int be = 0, bb = 0;
    if (!strata::block_geometry(ti->type, be, bb) || cols % be != 0) {
        err = std::string("nanbeige transcode: unsupported type for ") + name;
        return false;
    }
    const size_t rb = (size_t) (cols / be) * (size_t) bb;
    const uint8_t* src = nb_tensor_data(model, ti);
    if (!src) { err = std::string("nanbeige transcode: no data for ") + name; return false; }
    m.rows = (int) rows; m.cols = (int) cols;
    m.w.resize((size_t) rows * (size_t) cols);
    m.sc.resize((size_t) rows);
    const auto qtype = static_cast<strata::quant::Type>(ti->type);
    const int nthr = std::max(1, (int) std::thread::hardware_concurrency());
    std::vector<char> ok(nthr, 1);
    auto work = [&](int t) {
        std::vector<float> row((size_t) cols);
        for (int64_t r = t; r < rows; r += nthr) {
            if (!strata::quant::dequant_row(qtype, src + (size_t) r * rb, row.data(), cols)) { ok[t] = 0; return; }
            float mx = 0.f;
            for (int64_t c = 0; c < cols; ++c) mx = std::max(mx, std::fabs(row[(size_t) c]));
            const float s = mx > 0.f ? mx / 127.f : 1.f;
            m.sc[(size_t) r] = s;
            int8_t* dst = m.w.data() + (size_t) r * (size_t) cols;
            const float inv = 1.f / s;
            for (int64_t c = 0; c < cols; ++c) {
                int q = (int) lrintf(row[(size_t) c] * inv);
                dst[c] = (int8_t) std::max(-127, std::min(127, q));
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < nthr; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();
    for (int t = 0; t < nthr; ++t) if (!ok[t]) { err = std::string("nanbeige transcode: dequant failed for ") + name; return false; }
    return true;
}

inline bool read_f32_vec(const strata::GgufModel& model, const char* name, std::vector<float>& out, std::string& err)
{
    const auto* ti = model.find(name);
    if (!ti || ti->shape.size() != 1) { err = std::string("nanbeige: bad norm tensor ") + name; return false; }
    const int64_t n = (int64_t) ti->shape[0];
    int be = 0, bb = 0;
    if (!strata::block_geometry(ti->type, be, bb) || n % be != 0) { err = std::string("nanbeige: unsupported norm type ") + name; return false; }
    const size_t rb = (size_t) (n / be) * (size_t) bb;
    out.resize((size_t) n);
    const uint8_t* src = nb_tensor_data(model, ti);
    if (!src) { err = std::string("nanbeige: no data for ") + name; return false; }
    (void) rb;
    if (ti->type == 0) { std::memcpy(out.data(), src, (size_t) n * 4); return true; } /* F32 */
    if (ti->type == 1) { /* F16 */
        const uint16_t* q = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t h = q[i];
            const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 31u, frac = h & 1023u;
            float v = 0.f;
            if (exp == 31) v = frac ? NAN : (sign ? -INFINITY : INFINITY);
            else if (exp) v = std::ldexp(1.f + frac / 1024.f, (int) exp - 15);
            else v = std::ldexp(frac / 1024.f, -14);
            out[(size_t) i] = sign ? -v : v;
        }
        return true;
    }
    if (ti->type == 30) { /* BF16 */
        const uint16_t* q = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < n; ++i) { const uint32_t u = (uint32_t) q[i] << 16; float v; std::memcpy(&v, &u, 4); out[(size_t) i] = v; }
        return true;
    }
    return strata::quant::dequant_row(static_cast<strata::quant::Type>(ti->type), src, out.data(), n)
               ? true
               : (err = std::string("nanbeige: norm dequant failed ") + name, false);
}

/* Full dense load: probe + Q8ROW transcode of every matrix + f32 norms.
 * Weights are shared across loops in the runner (virtual layer = phys layer
 * weights + per-loop KV), so only physical tensors are materialized here. */
inline bool load_nanbeige(const std::string& path, NbModel& m, std::string& err)
{
    std::unique_ptr<strata::GgufModel> modelp;
    try {
        modelp = std::make_unique<strata::GgufModel>(strata::GgufModel::open(path));
    } catch (const std::exception& e) {
        err = std::string("nanbeige open: ") + e.what();
        return false;
    }
    const strata::GgufModel& model = *modelp;
    if (!probe_nanbeige(model, m.g, err)) return false;
    if (!transcode_q8row(model, "token_embd.weight", m.embd, err)) return false;
    if (!transcode_q8row(model, "output.weight", m.out, err)) return false;
    if (!read_f32_vec(model, "output_norm.weight", m.out_norm, err)) return false;
    m.layers.resize((size_t) m.g.n_layer_phys);
    for (int il = 0; il < m.g.n_layer_phys; ++il) {
        NbLayer& L = m.layers[(size_t) il];
        const std::string p = "blk." + std::to_string(il) + ".";
        if (!transcode_q8row(model, (p + "attn_q.weight").c_str(), L.q, err)) return false;
        if (!transcode_q8row(model, (p + "attn_k.weight").c_str(), L.k, err)) return false;
        if (!transcode_q8row(model, (p + "attn_v.weight").c_str(), L.v, err)) return false;
        if (!transcode_q8row(model, (p + "attn_output.weight").c_str(), L.o, err)) return false;
        if (!transcode_q8row(model, (p + "ffn_gate.weight").c_str(), L.gate, err)) return false;
        if (!transcode_q8row(model, (p + "ffn_up.weight").c_str(), L.up, err)) return false;
        if (!transcode_q8row(model, (p + "ffn_down.weight").c_str(), L.down, err)) return false;
        if (!read_f32_vec(model, (p + "attn_norm.weight").c_str(), L.attn_norm, err)) return false;
        if (!read_f32_vec(model, (p + "ffn_norm.weight").c_str(), L.ffn_norm, err)) return false;
    }
    return true;
}

inline size_t nb_q8_bytes(const NbModel& m)
{
    size_t n = m.embd.w.size() + m.out.w.size();
    for (const auto& L : m.layers)
        n += L.q.w.size() + L.k.w.size() + L.v.w.size() + L.o.w.size() + L.gate.w.size() + L.up.w.size() + L.down.w.size();
    return n;
}

} // namespace nb_detail
} // namespace ink2
