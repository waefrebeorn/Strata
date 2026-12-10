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
    const int lib_nb = build({ "nb_rope_kv", "nb_attn1", "nb_silu_mul" });
    if (lib_ops < 0 || lib_codec < 0 || lib_nb < 0) return false;

    vk::Pipeline p_rms = cx.pipeline(lib_ops, "ink_rms_norm");
    vk::Pipeline p_add = cx.pipeline(lib_ops, "ink_add");
    vk::Pipeline p_argmax = cx.pipeline(lib_ops, "ink_argmax_rows");
    vk::Pipeline p_q8mv = cx.pipeline(lib_codec, "ink_linear_q8row_mv");
    vk::Pipeline p_rope = cx.pipeline(lib_nb, "nb_rope_kv");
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
    vk::Buffer bx = act(D), bxn = act(D), bq = act(qdim), bk = act(kvdim), bv = act(kvdim);
    vk::Buffer battn = act(qdim), btmp = act(D);
    vk::Buffer bgate = act(FF), bup = act(FF), bact = act(FF);
    vk::Buffer blogits = act((size_t) g.vocab);
    vk::Buffer bid = act(1);
    vk::Buffer bzero = act(D); // zeroed by alloc
    const size_t kv_bytes = (size_t) nvirt * (size_t) maxctx * (size_t) kvdim * 4;
    vk::Buffer bkcache = cx.alloc_device(kv_bytes);
    vk::Buffer bvcache = cx.alloc_device(kv_bytes);
    const size_t kv_layer_off = (size_t) maxctx * (size_t) kvdim * 4;

    auto lin = [&](std::vector<vk::Dispatch>& ds, const vk::Buffer& w, const vk::Buffer& x, const vk::Buffer& y, int N, int K) {
        vk::Dispatch d;
        d.p = &p_q8mv;
        d.args = { nb_b(w), nb_b(x), nb_b(y), vk::Arg::V(N), vk::Arg::V(K), vk::Arg::V(1) };
        d.grid[0] = (uint32_t) ((N + 15) / 16);
        d.tg[0] = 256;
        ds.push_back(std::move(d));
    };

    ids.clear();
    const auto t_start = std::chrono::steady_clock::now();
    double gen_s = 0.0;
    int cur = 0;
    const int total = prompt_len + gen_len - 1; // last argmax is collected, not fed
    for (int pos = 0; pos < total; ++pos) {
        cur = pos < prompt_len ? (int) ((1000 + pos * 37) % g.vocab) : ids.back();
        // Embed (host dequant of one Q8 row).
        {
            float* xp = (float*) bx.ptr;
            const float s = m.embd.sc[(size_t) cur];
            const int8_t* row = m.embd.w.data() + (size_t) cur * (size_t) D;
            for (int c = 0; c < D; ++c) xp[c] = (float) row[c] * s;
        }
        std::vector<vk::Dispatch> ds;
        ds.reserve(700);
        for (int lp = 0; lp < g.n_loops; ++lp) {
            for (int il = 0; il < g.n_layer_phys; ++il) {
                const int vl = lp * g.n_layer_phys + il;
                const NbDevLayer& L = dev[(size_t) il];
                { vk::Dispatch d; d.p = &p_rms; d.args = { nb_b(bx), nb_b(L.attn_norm), nb_b(bxn), vk::Arg::V(D) }; d.grid[0] = 1; d.tg[0] = 256; ds.push_back(std::move(d)); }
                lin(ds, L.q.buf, bxn, bq, qdim, D);
                lin(ds, L.k.buf, bxn, bk, kvdim, D);
                lin(ds, L.v.buf, bxn, bv, kvdim, D);
                { vk::Dispatch d; d.p = &p_rope;
                  d.args = { nb_b(bq), nb_b(bk), nb_b(bv), vk::Arg::B(bkcache, (size_t) vl * kv_layer_off), vk::Arg::B(bvcache, (size_t) vl * kv_layer_off),
                             vk::Arg::V(pos), vk::Arg::V(NH), vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(g.rope_dim), vk::Arg::V(g.rope_base), vk::Arg::V(0), vk::Arg::V(0) };
                  d.grid[0] = (uint32_t) NH; d.tg[0] = 64; ds.push_back(std::move(d)); }
                { vk::Dispatch d; d.p = &p_attn;
                  d.args = { nb_b(bq), vk::Arg::B(bkcache, (size_t) vl * kv_layer_off), vk::Arg::B(bvcache, (size_t) vl * kv_layer_off), nb_b(battn),
                             vk::Arg::V(pos + 1), vk::Arg::V(NH), vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(1.0f / std::sqrt((float) HD)), vk::Arg::V(0), vk::Arg::V(0), vk::Arg::V(0) };
                  d.grid[0] = (uint32_t) NH; d.tg[0] = 128; ds.push_back(std::move(d)); }
                lin(ds, L.o.buf, battn, btmp, D, qdim);
                { vk::Dispatch d; d.p = &p_add; d.args = { nb_b(bx), nb_b(btmp), nb_b(bx), vk::Arg::V(D) }; d.grid[0] = (uint32_t) ((D + 255) / 256); d.tg[0] = 256; ds.push_back(std::move(d)); }
                { vk::Dispatch d; d.p = &p_rms; d.args = { nb_b(bx), nb_b(L.ffn_norm), nb_b(bxn), vk::Arg::V(D) }; d.grid[0] = 1; d.tg[0] = 256; ds.push_back(std::move(d)); }
                lin(ds, L.gate.buf, bxn, bgate, FF, D);
                lin(ds, L.up.buf, bxn, bup, FF, D);
                { vk::Dispatch d; d.p = &p_silu; d.args = { nb_b(bgate), nb_b(bup), nb_b(bact), vk::Arg::V(FF) }; d.grid[0] = (uint32_t) ((FF + 255) / 256); d.tg[0] = 256; ds.push_back(std::move(d)); }
                lin(ds, L.down.buf, bact, btmp, D, FF);
                { vk::Dispatch d; d.p = &p_add; d.args = { nb_b(bx), nb_b(btmp), nb_b(bx), vk::Arg::V(D) }; d.grid[0] = (uint32_t) ((D + 255) / 256); d.tg[0] = 256; ds.push_back(std::move(d)); }
            }
            if (lp + 1 < g.n_loops && !g.skip_loop_final_norm) {
                { vk::Dispatch d; d.p = &p_rms; d.args = { nb_b(bx), nb_b(dev_out_norm), nb_b(bxn), vk::Arg::V(D) }; d.grid[0] = 1; d.tg[0] = 256; ds.push_back(std::move(d)); }
                { vk::Dispatch d; d.p = &p_add; d.args = { nb_b(bxn), nb_b(bzero), nb_b(bx), vk::Arg::V(D) }; d.grid[0] = (uint32_t) ((D + 255) / 256); d.tg[0] = 256; ds.push_back(std::move(d)); }
            }
        }
        { vk::Dispatch d; d.p = &p_rms; d.args = { nb_b(bx), nb_b(dev_out_norm), nb_b(bxn), vk::Arg::V(D) }; d.grid[0] = 1; d.tg[0] = 256; ds.push_back(std::move(d)); }
        lin(ds, dev_out.buf, bxn, blogits, (int) g.vocab, D);
        { vk::Dispatch d; d.p = &p_argmax; d.args = { nb_b(blogits), nb_b(bid), vk::Arg::V((int) g.vocab) }; d.grid[0] = 1; d.tg[0] = 256; ds.push_back(std::move(d)); }
        const auto ts0 = std::chrono::steady_clock::now();
        cx.run_graph(ds);
        const auto ts1 = std::chrono::steady_clock::now();
        const int nxt = *(int*) bid.ptr;
        // Argmax after feeding prompt token prompt_len-1 is generation 0.
        if (pos >= prompt_len - 1) ids.push_back(nxt);
        if (pos >= prompt_len) gen_s += std::chrono::duration<double>(ts1 - ts0).count();
        (void) t_start;
    }
    if ((int) ids.size() != gen_len) { err = "nanbeige: internal token count mismatch"; return false; }
    if (out_token_s) *out_token_s = gen_len > 0 ? gen_s / gen_len : 0.0;
    return true;
}

} // namespace nb_detail
} // namespace ink2
