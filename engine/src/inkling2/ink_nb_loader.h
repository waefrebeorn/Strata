/* ink_nb_loader.h — Nanbeige (dense looped transformer) GGUF probe for strata-vk.
 * Slice 1 of the nanbeige runner: architecture recognition + geometry + tensor
 * census against strata::GgufModel. The runner itself (vk_rt composition +
 * K-quant -> SK_W8 transcode) builds on this probe; until it lands, open_into
 * fails with an explicit message instead of a misleading inkling arch error.
 * Geometry probed firsthand from Nanbeige/Nanbeige4.3-3B-GGUF Q4_K_M. */
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include "strata/artifact/gguf_reader.hpp"

namespace ink2 {
namespace nb_detail {

struct NbGeom {
    int n_layer_phys = 0, n_loops = 1, d_model = 0, d_ff = 0;
    int n_head = 0, n_kv_head = 0, head_dim = 0, rope_dim = 0;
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
    g.head_dim = g.d_model / g.n_head;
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

} // namespace nb_detail
} // namespace ink2
