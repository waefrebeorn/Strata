/* ink_nb_runner.h — Nanbeige4.3-3B decode runner on strata-vk (vk_rt).
 * Slice 3: M=1 decode, one run_graph submit per token, composed from existing
 * strata-vk kernels (rms_norm, q8row GEMV, add, argmax_rows) + nb_rope_kv /
 * nb_attn1 / nb_silu_mul. Loop semantics per llama.cpp nanbeige graph (spec
 * reference): 22 physical layers x num_loops virtual layers, shared weights,
 * per-virtual-layer KV, output_norm applied between loops when
 * !skip_loop_final_norm, NORM rope, SILU+PAR FFN, residual adds.
 * Weights: Q8ROW packed [scales][int8] device buffers (slice 2 transcode). */
#pragma once
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "../ink_nb_loader.h"
#include "vk_rt.h"

namespace ink2 {
namespace nb_detail {

struct NbDevQ8 {
    vk::Buffer buf;
};
struct NbDevLayer {
    NbDevQ8 q, k, v, o, gate, up, down;
    vk::Buffer attn_norm, ffn_norm;
};

inline bool nb_read_file(const std::string& path, std::string& out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    out.resize((size_t) f.tellg());
    f.seekg(0);
    return (bool) f.read(out.data(), (std::streamsize) out.size());
}

inline vk::Buffer nb_upload_q8(vk::Context& cx, const NbQ8& m)
{
    // Pack [rows f32 scales][rows*cols int8] — ink_linear_q8row_mv layout.
    std::vector<uint8_t> packed(m.sc.size() * 4 + m.w.size());
    std::memcpy(packed.data(), m.sc.data(), m.sc.size() * 4);
    std::memcpy(packed.data() + m.sc.size() * 4, m.w.data(), m.w.size());
    vk::Buffer b = cx.alloc_device(packed.size());
    cx.transfer({ vk::Context::write(b, 0, packed.data(), packed.size()) });
    return b;
}

inline vk::Buffer nb_upload_f32(vk::Context& cx, const std::vector<float>& v)
{
    vk::Buffer b = cx.alloc(v.size() * 4);
    std::memcpy(b.ptr, v.data(), v.size() * 4);
    return b;
}

inline vk::Arg nb_b(const vk::Buffer& b) { return vk::Arg::B(b, 0); }

/* Decode bench: prompt_len synthetic tokens (ink_main pattern: (1000+i*37) %
 * vocab), then gen_len argmax-fed tokens. ids receives the gen_len tokens.
 * Returns false with err on any failure (GPU-or-die: no CPU fallback path). */
inline bool nb_run_decode(const std::string& path, int prompt_len, int gen_len, const std::string& shader_dir,
                          std::vector<int>& ids, std::string& err, double* out_token_s = nullptr)
{
    NbModel m;
    if (!load_nanbeige(path, m, err)) return false;
    const NbGeom& g = m.g;
    const int D = g.d_model, FF = g.d_ff, NH = g.n_head, NKV = g.n_kv_head, HD = g.head_dim;
    if (g.head_dim_v != HD) { err = "nanbeige: slice-3 runner requires head_dim_v == head_dim"; return false; }
    const int qdim = NH * HD, kvdim = NKV * HD;
    const int nvirt = g.n_layer_phys * g.n_loops;
    const int maxctx = prompt_len + gen_len;
    if (maxctx > 8192) { err = "nanbeige: bench context > 8192 (slice 3 cap)"; return false; }

    vk::Context cx;
    std::string common;
    if (!nb_read_file(shader_dir + "/ink_common.glsl", common)) { err = "nanbeige: missing ink_common.glsl"; return false; }
    auto build = [&](const std::vector<std::string>& names) -> int {
        std::vector<std::string> files;
        for (auto& n : names) files.push_back(shader_dir + "/" + n + ".comp");
        std::string why;
        int lib = cx.compile_try(files, common, false, &why);
        if (lib < 0) err = "nanbeige shader: " + why;
        return lib;
    };
    const int lib_ops = build({ "ink_rms_norm", "ink_add", "ink_argmax_rows" });
    const int lib_codec = build({ "ink_linear_q8row_mv" });
    const int lib_nb = build({ "nb_rope_kv", "nb_rope_kv_b", "nb_attn1", "nb_silu_mul" });
    if (lib_ops < 0 || lib_codec < 0 || lib_nb < 0) return false;

    vk::Pipeline p_rms = cx.pipeline(lib_ops, "ink_rms_norm");
    vk::Pipeline p_add = cx.pipeline(lib_ops, "ink_add");
    vk::Pipeline p_argmax = cx.pipeline(lib_ops, "ink_argmax_rows");
    vk::Pipeline p_q8mv = cx.pipeline(lib_codec, "ink_linear_q8row_mv");
    vk::Pipeline p_rope = cx.pipeline(lib_nb, "nb_rope_kv");
    vk::Pipeline p_rope_b = cx.pipeline(lib_nb, "nb_rope_kv_b");
    vk::Pipeline p_attn = cx.pipeline(lib_nb, "nb_attn1");
    vk::Pipeline p_silu = cx.pipeline(lib_nb, "nb_silu_mul");

    // Upload weights.
    NbDevQ8 dev_embd{ nb_upload_q8(cx, m.embd) };
    NbDevQ8 dev_out{ nb_upload_q8(cx, m.out) };
    vk::Buffer dev_out_norm = nb_upload_f32(cx, m.out_norm);
    std::vector<NbDevLayer> dev((size_t) g.n_layer_phys);
    for (int il = 0; il < g.n_layer_phys; ++il) {
        NbDevLayer& L = dev[(size_t) il];
        const NbLayer& S = m.layers[(size_t) il];
        L.q = { nb_upload_q8(cx, S.q) };
        L.k = { nb_upload_q8(cx, S.k) };
        L.v = { nb_upload_q8(cx, S.v) };
        L.o = { nb_upload_q8(cx, S.o) };
        L.gate = { nb_upload_q8(cx, S.gate) };
        L.up = { nb_upload_q8(cx, S.up) };
        L.down = { nb_upload_q8(cx, S.down) };
        L.attn_norm = nb_upload_f32(cx, S.attn_norm);
        L.ffn_norm = nb_upload_f32(cx, S.ffn_norm);
    }
    // Activations (host-visible) + KV (device).
    auto act = [&](size_t nfloats) { return cx.alloc(nfloats * 4); };
    const int P = prompt_len > 0 ? prompt_len : 1; // prefill width (token-major rows)
    vk::Buffer bx = act((size_t) P * D), bxn = act((size_t) P * D), bq = act((size_t) P * qdim), bk = act((size_t) P * kvdim), bv = act((size_t) P * kvdim);
    vk::Buffer battn = act((size_t) P * qdim), btmp = act((size_t) P * D);
    vk::Buffer bgate = act((size_t) P * FF), bup = act((size_t) P * FF), bact = act((size_t) P * FF);
    vk::Buffer blogits = act((size_t) P * (size_t) g.vocab);
    vk::Buffer bid = act((size_t) P);
    vk::Buffer bzero = act((size_t) P * D); // zeroed by alloc (flat copy source)
    const size_t kv_bytes = (size_t) nvirt * (size_t) maxctx * (size_t) kvdim * 4;
    vk::Buffer bkcache = cx.alloc_device(kv_bytes);
    vk::Buffer bvcache = cx.alloc_device(kv_bytes);
    const size_t kv_layer_off = (size_t) maxctx * (size_t) kvdim * 4;

    auto lin = [&](std::vector<vk::Dispatch>& ds, const vk::Buffer& w, const vk::Buffer& x, const vk::Buffer& y, int N, int K, int M) {
        vk::Dispatch d;
        d.p = &p_q8mv;
        d.args = { nb_b(w), nb_b(x), nb_b(y), vk::Arg::V(N), vk::Arg::V(K), vk::Arg::V(M) };
        d.grid[0] = (uint32_t) ((N + 15) / 16);
        d.tg[0] = 256;
        ds.push_back(std::move(d));
    };
    auto embed_row = [&](int tok, int row) {
        float* xp = (float*) bx.ptr + (size_t) row * (size_t) D;
        const float s = m.embd.sc[(size_t) tok];
        const int8_t* r = m.embd.w.data() + (size_t) tok * (size_t) D;
        for (int c = 0; c < D; ++c) xp[c] = (float) r[c] * s;
    };
    // Emit all virtual layers for M tokens at absolute positions [pos0, pos0+M).
    // batched=0: decode kernels (M must be 1). batched=1: prefill kernels.
    auto emit_layers = [&](std::vector<vk::Dispatch>& ds, int M, int pos0, int batched) {
        for (int lp = 0; lp < g.n_loops; ++lp) {
            for (int il = 0; il < g.n_layer_phys; ++il) {
                const int vl = lp * g.n_layer_phys + il;
                const NbDevLayer& L = dev[(size_t) il];
                const size_t koff = (size_t) vl * kv_layer_off;
                { vk::Dispatch d; d.p = &p_rms; d.args = { nb_b(bx), nb_b(L.attn_norm), nb_b(bxn), vk::Arg::V(D) }; d.grid[0] = (uint32_t) M; d.tg[0] = 256; ds.push_back(std::move(d)); }
                lin(ds, L.q.buf, bxn, bq, qdim, D, M);
                lin(ds, L.k.buf, bxn, bk, kvdim, D, M);
                lin(ds, L.v.buf, bxn, bv, kvdim, D, M);
                if (batched) {
                    vk::Dispatch d; d.p = &p_rope_b;
                    d.args = { nb_b(bq), nb_b(bk), nb_b(bv), vk::Arg::B(bkcache, koff), vk::Arg::B(bvcache, koff),
                               vk::Arg::V(pos0), vk::Arg::V(NH), vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(g.rope_dim), vk::Arg::V(g.rope_base), vk::Arg::V(0), vk::Arg::V(0) };
                    d.grid[0] = (uint32_t) NH; d.grid[1] = (uint32_t) M; d.tg[0] = 64; ds.push_back(std::move(d));
                } else {
                    vk::Dispatch d; d.p = &p_rope;
                    d.args = { nb_b(bq), nb_b(bk), nb_b(bv), vk::Arg::B(bkcache, koff), vk::Arg::B(bvcache, koff),
                               vk::Arg::V(pos0), vk::Arg::V(NH), vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(g.rope_dim), vk::Arg::V(g.rope_base), vk::Arg::V(0), vk::Arg::V(0) };
                    d.grid[0] = (uint32_t) NH; d.tg[0] = 64; ds.push_back(std::move(d));
                }
                { vk::Dispatch d; d.p = &p_attn;
                  d.args = { nb_b(bq), vk::Arg::B(bkcache, koff), vk::Arg::B(bvcache, koff), nb_b(battn),
                             vk::Arg::V(pos0 + M), vk::Arg::V(NH), vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(1.0f / std::sqrt((float) HD)),
                             vk::Arg::V(batched ? qdim : 0), vk::Arg::V(batched ? pos0 : 0), vk::Arg::V(batched) };
                  d.grid[0] = (uint32_t) NH; if (batched) d.grid[1] = (uint32_t) M; d.tg[0] = 128; ds.push_back(std::move(d)); }
                lin(ds, L.o.buf, battn, btmp, D, qdim, M);
                { vk::Dispatch d; d.p = &p_add; d.args = { nb_b(bx), nb_b(btmp), nb_b(bx), vk::Arg::V(M * D) }; d.grid[0] = (uint32_t) ((M * D + 255) / 256); d.tg[0] = 256; ds.push_back(std::move(d)); }
                { vk::Dispatch d; d.p = &p_rms; d.args = { nb_b(bx), nb_b(L.ffn_norm), nb_b(bxn), vk::Arg::V(D) }; d.grid[0] = (uint32_t) M; d.tg[0] = 256; ds.push_back(std::move(d)); }
                lin(ds, L.gate.buf, bxn, bgate, FF, D, M);
                lin(ds, L.up.buf, bxn, bup, FF, D, M);
                { vk::Dispatch d; d.p = &p_silu; d.args = { nb_b(bgate), nb_b(bup), nb_b(bact), vk::Arg::V(M * FF) }; d.grid[0] = (uint32_t) ((M * FF + 255) / 256); d.tg[0] = 256; ds.push_back(std::move(d)); }
                lin(ds, L.down.buf, bact, btmp, D, FF, M);
                { vk::Dispatch d; d.p = &p_add; d.args = { nb_b(bx), nb_b(btmp), nb_b(bx), vk::Arg::V(M * D) }; d.grid[0] = (uint32_t) ((M * D + 255) / 256); d.tg[0] = 256; ds.push_back(std::move(d)); }
            }
            if (lp + 1 < g.n_loops && !g.skip_loop_final_norm) {
                { vk::Dispatch d; d.p = &p_rms; d.args = { nb_b(bx), nb_b(dev_out_norm), nb_b(bxn), vk::Arg::V(D) }; d.grid[0] = (uint32_t) M; d.tg[0] = 256; ds.push_back(std::move(d)); }
                { vk::Dispatch d; d.p = &p_add; d.args = { nb_b(bxn), nb_b(bzero), nb_b(bx), vk::Arg::V(M * D) }; d.grid[0] = (uint32_t) ((M * D + 255) / 256); d.tg[0] = 256; ds.push_back(std::move(d)); }
            }
        }
    };
    auto emit_head = [&](std::vector<vk::Dispatch>& ds, int M) {
        { vk::Dispatch d; d.p = &p_rms; d.args = { nb_b(bx), nb_b(dev_out_norm), nb_b(bxn), vk::Arg::V(D) }; d.grid[0] = (uint32_t) M; d.tg[0] = 256; ds.push_back(std::move(d)); }
        lin(ds, dev_out.buf, bxn, blogits, (int) g.vocab, D, M);
        vk::Dispatch d; d.p = &p_argmax; d.args = { nb_b(blogits), nb_b(bid), vk::Arg::V((int) g.vocab) };
        d.grid[0] = (uint32_t) M; d.tg[0] = 256; ds.push_back(std::move(d));
    };

    ids.clear();
    double gen_s = 0.0;
    int n_decode_steps = 0;
    // Prefill (one graph): batched over the prompt; argmax row prompt_len-1 seeds decode.
    if (prompt_len > 0) {
        for (int i = 0; i < prompt_len; ++i) embed_row((int) ((1000 + i * 37) % g.vocab), i);
        std::vector<vk::Dispatch> ds;
        ds.reserve(800);
        emit_layers(ds, prompt_len, 0, 1);
        emit_head(ds, prompt_len);
        cx.run_graph(ds);
        if (gen_len > 0) ids.push_back(((int*) bid.ptr)[prompt_len - 1]);
    }
    if (gen_len > 1 && ids.empty()) { err = "nanbeige: empty prompt cannot seed decode"; return false; }
    for (int step = 1; step < gen_len; ++step) {
        const int pos = prompt_len + step - 1;
        embed_row(ids.back(), 0);
        std::vector<vk::Dispatch> ds;
        ds.reserve(700);
        emit_layers(ds, 1, pos, 0);
        emit_head(ds, 1);
        const auto ts0 = std::chrono::steady_clock::now();
        cx.run_graph(ds);
        const auto ts1 = std::chrono::steady_clock::now();
        gen_s += std::chrono::duration<double>(ts1 - ts0).count();
        ++n_decode_steps;
        ids.push_back(((int*) bid.ptr)[0]);
    }
    if ((int) ids.size() != gen_len) { err = "nanbeige: internal token count mismatch"; return false; }
    if (out_token_s) *out_token_s = n_decode_steps > 0 ? gen_s / n_decode_steps : 0.0;
    return true;
}

} // namespace nb_detail
} // namespace ink2
