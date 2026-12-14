// q4_runner.h - Qwen4 decode runner on vk_rt: dense-resident weights,
// per-token expert staging from mmap, sequential tape of the gated q4
// kernels (one ctx.run per dispatch; barrier-default). Geometry and layer
// order mirror wubu_qwen4_layer.c exactly; PLE mirrors the CPU tool
// (empty predecessor history). Positional limit: the CPU reference itself
// refuses pos>=16 (indexer unwired), so parity is only claimed there.
#pragma once

#include "q4_gguf.h"
#include "vk_rt.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4run {

struct Runner {
    vk::Context ctx;
    q4gguf::Model model;
    std::vector<void*> shard_base;  // mmap bases (page-aligned file starts)
    std::unordered_map<std::string, vk::Buffer> dev;
    std::unordered_map<std::string, vk::Buffer> dev_pk;  // leg144: planar-repacked Q6_K copies (decode)
    bool q6k_pk = false;  // leg144: Q6K_PACKED env
    bool pack_mode = false;  // leg174: Q4PACK env (Strata pack dense.bin BF16 overrides)
    std::unordered_map<std::string, vk::Buffer> dev16;  // leg176: F16 copies of pack BF16 tensors (cm2 prefill)
    vk::Buffer act16t;  // leg176: transposed-f16 activation scratch
    vk::Buffer act16t4;  // leg182: dedicated act16t for cm2_q4k branch (pack gemm2-sharing isolation)
    int cm2_lib = -1, cm2_lib_q6 = -1, cm2_lib_q4 = -1, cm2_lib_q8 = -1, cm2_lib_iq2b = -1, cm2_lib_iq2xxs = -1, cm2_lib_iq2s = -1, cm2_lib_iq3xxs = -1; bool cm2_on = true;  // leg176: Q4CM2=0 disables; leg181/182/184/187: separate libs per quant
    std::map<std::array<uint32_t, 8>, vk::Pipeline> cm2_pipes;  // leg176: per-shape spec pipelines
    const uint8_t* pack_base = nullptr;
    std::map<std::string, std::vector<std::pair<uint64_t, uint64_t>>> pack_segs;  // name -> [(off,bytes)] in dense.bin
    bool q4idot = false;  // leg147: Q4IDOT env (int8-act Q4_K decode MV)
    bool gu_fused = false;  // leg170 REJECTED as default (graph -6%, hybrid +0.6%): Q4GU_FUSED env-gated; interleaved PCIe streams lose prefetch
    bool q5k_pk = false;  // leg151 REJECTED (81.6 vs 77.6ms logits): packed-planar Q5_K slower than warp-per-row incumbent; env-gated off
    vk::Buffer xq_scratch, xs_scratch;  // leg147 activation quantize scratch
    std::unordered_map<std::string, vk::Pipeline> pipe;
    int nlay = 40;
    bool mtp_on = false;   // leg216: blk.<nlay> (MTP draft block) is resident
    uint32_t pos = 0;
    uint32_t cap = 4096;  // KV cache capacity (attn layers)

    // scratch / activations (device, host-visible)
    vk::Buffer streams, xn, loinj, gatebuf, mixed, inject, block;
    vk::Buffer qkvz, qkv, zbuf, ba, ybuf, yout;
    vk::Buffer qg, qq, gtbuf, kbuf, vbuf, attnout;
    vk::Buffer logits, idxbuf, wselbuf, eg, eu, edn, sgbuf, idbuf, emb1;
    vk::Buffer ple_emb, ple_key, ple_val, ple_kn, ple_qn, ple_gated, ple_nrm, ple_gate4, ple_hist;
    // Resident expert pool (only expert path; Q4RUN_POOL_MIB sizes it): LRU slots across all layers,
    // per-kind arrays [cap][kind expert bytes]. Key = layer*256+expert.
    vk::Buffer pool_g, pool_u, pool_dn, slotidx, yofftab, slotidx2, yofftab2, slotidx3;  // slotidx: decode batched-down slot table (leg76); yofftab: batched GU y-offsets (leg87); *2: hit-batch tables, separate so miss-batch host writes can't race GPU hit reads; *3: dn table (same-submission race with miss batch)
    vk::Buffer mk_bar;  // leg210: megakernel grid-barrier counters
    vk::Buffer slot_table, gpu_slotidx, gpu_yofftab;  // leg134: device-side routing (slot_table[key]=slot or -1; route_slots kernel outputs)
    std::vector<vk::Buffer> arena_g, arena_u, arena_dn;  // leg135: zero-copy host-RAM expert arena (per layer)
    vk::Buffer yoff_const;  // leg135: constant s*FF y-offsets for arena GU
    bool arena_on = false;
    bool graph_mode = false, recording_graph = false, graph_ready = false;  // leg163: token-graph replay (Q4GRAPH+full arena)
    vk::Buffer pos_buf, ple_rows_buf;  // leg163
    std::vector<vk::Buffer> ple_chunks;  // leg163: PLE table chunks (host-mapped, <=1.2GiB each; single binding would exceed maxStorageBufferRange)
    vk::Context::Recorded graph_rec;
    bool arena_hybrid = false;  // leg136: pool hits from VRAM tier, cold misses read arena (admit on 2nd sight)
    vk::Buffer cold_stab, cold_ytab;  // leg136: cold subset tables (dedicated - tape races)
    vk::Buffer cold_ytab_dn;  // leg136 fix: DN YOFF is element offset -> s*NE (GU tab is s*FF; sharing it corrupted DN rows)
    vk::Buffer eg_compact;  // leg136 fix: gathered eg rows (subset DN X must be consecutive ex rows)
    vk::Buffer cold_ptab;  // leg136 fix: pick-row table for gather_rows
    uint8_t arena_cnt[64][256] = {};  // leg136: per-expert sight counts for hybrid admission
    uint32_t arena_admit = 1;  // leg140: cold-serve while cnt<arena_admit (1 = admit on 2nd sight)
    size_t pool_cap = 0, pool_ebg = 0, pool_ebu = 0, pool_ebd = 0;
    bool pool_mapped = true;  // leg128: false when pool buffers are device-local (DMA staging)
    std::list<uint32_t> pool_lru;  // front = MRU
    std::unordered_map<uint32_t, std::pair<uint32_t, std::list<uint32_t>::iterator>> pool_map;
    uint64_t pool_hits = 0, pool_miss = 0;
    vk::Buffer pval, pidx, outidx, outval;
    std::vector<vk::Buffer> conv_state, delta_state, kcache, vcache;
    // leg219: MTP draft input chain (blk.<nlay>: enorm -> hnorm -> concat -> eh_proj)
    bool mtp_in_build(int32_t tok);
    vk::Buffer mtp_emb, mtp_ids, mtp_e, mtp_h, mtp_cur, mtp_z, mtp_yoff, mtp_rows;

    bool init(const std::vector<std::string>& shards, int nlay_, std::string* err);
    void reset_state();  // zero conv/delta/KV/PLE histories, pos=0 (ladder tests)
    // One decode token. Returns next-token id when nlay==40, else -1.
    int step(int32_t tok);
    void ensure_pool();  // leg199 lazy pool alloc
    void hot_preload(std::unordered_map<uint32_t, uint32_t>& cnt, uint32_t keep);  // leg234
    std::vector<uint32_t> hot_cnt;   // leg234: per-(layer,expert) access counts for self-calibration
    bool hot_auto = false;
    int step_impl(int32_t tok);  // leg163: raw step body (graph recording target)
    int replay_step(int32_t tok);  // leg163: persistent-tape replay
    // Prefill M tokens (leg44): dense projections via int8 coopmat GEMMs over
    // [M] token-major buffers; recurrent/expert parts replayed per token in
    // tape order (chunked scans land in later legs). Advances pos by M.
    // Returns argmax of last token when nlay==40, else -1. Per-token argmaxes
    // in pf_argmax; final streams in pf_streams ([M][HID]).
    int prefill(const int32_t* toks, int M);
    const float* streams_ptr() const { return streams.as<float>(); }
    const float* pf_streams_ptr() const { return pf_streams.as<float>(); }
    std::vector<int> pf_argmax;

private:
    const q4gguf::Tensor* T(const std::string& name) const;
    const uint8_t* bytes(const std::string& name) const;
    vk::Buffer& DW(const std::string& name);  // dense-uploaded tensor
    vk::Buffer& DWd(const std::string& name, uint32_t type);  // decode accessor: packed Q6_K if leg144 on
    std::unordered_map<std::string, vk::Buffer> q8conv;  // gate_inp f32->Q8_0 (leg82)
    const vk::Buffer& W8(const std::string& name, uint32_t& ty, uint32_t ty0) {
        auto it = q8conv.find(name);
        if (it != q8conv.end()) { ty = 8; return it->second; }
        ty = ty0; return DW(name);
    }
    void gemv(const vk::Buffer& W, const vk::Buffer& X, const vk::Buffer& Y,
              uint32_t type, uint32_t n_in, uint32_t rows, float scale = 1.0f, size_t woff = 0,
              size_t xoff = 0, size_t yoff = 0, bool packed = false);  // leg144: packed=planar Q6_K buffer
    void gemv_d(const vk::Buffer& W, const vk::Buffer& X, const vk::Buffer& Y,
                uint32_t type, uint32_t n_in, uint32_t rows, float scale = 1.0f, size_t woff = 0,
                size_t xoff = 0, size_t yoff = 0);  // leg144: decode wrapper (packed=q6k_pk)
    void hc_mix(const std::string& norm, const std::string& down, const std::string& up, bool head);
    // [M]-batched GEMM Y[M][N] = X[M][K] @ dequant(W)^T. Types 12/8/14 use the
    // coopmat GEMM kernels; other types fall back to per-token GEMV replay.
    // xoff/yoff/woff are byte offsets into X/Y/W token slices.
    void gemm_b(const vk::Buffer& W, uint32_t type, const vk::Buffer& X, const vk::Buffer& Y,
                uint32_t K, uint32_t N, float scale = 1.0f, size_t xoff = 0, size_t yoff = 0,
                size_t woff = 0, uint32_t M = 0, uint32_t xstride = 0, uint32_t ystride = 0, bool reuse_q = false,
                const vk::Buffer* W16 = nullptr);  // leg176: F16 weights for cm2 path
    void hc_mix_b(const std::string& norm, const std::string& down, const std::string& up, bool head, uint32_t M);
    // Grouped-expert batched MMV (IQ types): one expert, ntok gathered token rows.
    // IDX non-null -> segmented picks: group g reads expert IDX[g], X row g.
    void gemv_x(const vk::Buffer& W, const vk::Buffer& X, const vk::Buffer& Y, uint32_t type,
                uint32_t n_in, uint32_t rows_per, uint32_t ntok, uint32_t estr, uint32_t xstride,
                size_t yoff = 0, size_t xoff = 0, const vk::Buffer* IDX = nullptr,
                const vk::Buffer* YOFF = nullptr);
    void gu_fused_x(const vk::Buffer& Wg, const vk::Buffer& Wu, const vk::Buffer& X, const vk::Buffer& Yg, const vk::Buffer& Yu,
                    uint32_t n_in, uint32_t rows_per, uint32_t ntok, uint32_t estr,
                    const vk::Buffer* IDX, const vk::Buffer* YOFF);  // leg170
  // YOFF: per-group y row offsets (leg87, IQ2XXS/XS only)
    // Prefill [M] token-major buffers (allocated lazily, grown to fit).
    vk::Buffer pf_streams, pf_xn, pf_gate, pf_loinj, pf_inject, pf_mixed, pf_block;
    vk::Buffer pf_gx;  // gathered pick rows for segmented experts [M*KUSE][NE]
    vk::Buffer pf_expg[3], pf_expu[3], pf_expd[3];
    vk::Buffer exp_arena_lo, exp_arena_hi, exp_arena_stage;  // leg199 arena; leg204 split lo/hi/stage (single buffer >maxStorageBufferRange 4GiB-1 reads garbage)
    uint64_t arena_hi_base = 0; int arena_split = 0;  // leg204: hi-half resident byte base + split layer
    uint64_t res_off[64][3] = {}; uint64_t arena_stage_off[3] = {}; uint64_t arena_soff[3] = {}; uint64_t arena_res_total = 0;
    size_t pf_mxg = 0, pf_mxu = 0; int resmod = 0; uint32_t res_nmiss = 256;  // whole-tensor expert staging, rotating sets (leg47/51; leg155: 3 sets default)
    int pfsets = 2;  // leg186 default 2 (was 3, leg155); Q4PFSETS env clamps [2,3]
    vk::Buffer pf_qkvz, pf_qkv, pf_z, pf_y, pf_ba, pf_yo;
    vk::Buffer pf_qg, pf_qq, pf_gt, pf_k, pf_v, pf_attnout;
    vk::Buffer pf_famask; int pf_famask_kv = -1;  // leg203 fa_cm2 causal mask [M][KV] f16 (rebuilt when KV changes)
    vk::Buffer pf_logits, pf_idx, pf_wsel, pf_ednall, pf_egu, pf_euu, pf_edns, pf_sg, pf_ids, pf_emb, pf_egs;
    vk::Buffer pf_ple_emb, pf_ple_key, pf_ple_val, pf_ple_kn, pf_ple_qn, pf_ple_gate, pf_ple_gated, pf_ple_nrm;  // leg52 batched PLE
    vk::Buffer pf_pval, pf_pidx, pf_outidx, pf_outval;  // leg52 batched head
    vk::Buffer pf_headlog;  // leg54 GEMM head logits [M][248320]
    vk::Buffer pf_headlog_full, pf_embrows, emb_row_st;  // leg204: GEMM-head full logits (lazy), staged embed rows
    bool emb_staged = false;  // leg204: token_embd rows staged from mmap (no 286MiB device copy)
    vk::Buffer pf_eorder, pf_osc, pf_tokof, pf_edn2;  // leg55 expert-sorted picks
    vk::Buffer pf_Ae, pf_SXe;  // leg56 grouped-expert GEMM activations [NPpad][NE] int8 + scales
    vk::Buffer pf_gtab;  // leg56b GEMM group table {expert,start,rows16} slice entries
    vk::Buffer pf_gtab32, pf_osc32, pf_tok32, pf_nmeta32;  // leg187 cm2_iq2b 32-layout tables (sort32)
    vk::Buffer pf_gx32, pf_xt32, pf_egu32, pf_euu32;
    vk::Buffer pf_gbeta, pf_gg;  // leg200 gdn_cm2 prep outputs [M][NVH] (lazy)  // leg187 cm2_iq2b activations/outputs (pf_gx32 doubles as DN out)
    vk::Buffer pf_cnt, pf_cur, pf_pst, pf_nmeta;  // leg59 GPU sort state
    vk::Buffer pf_A, pf_SX, pf_SUM;
    uint32_t pf_M = 0;
    uint64_t subs_ctr = 0, subs_prev = 0, subs_ptok = 0;   // leg228
    void run1(vk::Dispatch& d) { tape.push_back(d); }
    void flush() {
        if (recording_graph) return;  // leg163: tape accumulates for persistent record
        if (tape.empty()) return;
        auto t0 = std::chrono::steady_clock::now();
        vk::Context::Recorded r = ctx.record_graph(tape);
        auto t1 = std::chrono::steady_clock::now();
        ctx.submit(r);
        if (std::getenv("Q4RUN_PROFILE")) {
            prof_rec_s += std::chrono::duration<double>(t1 - t0).count();
            prof_sub_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        }
        pending.push_back({r, cur_seg.empty() ? "other" : cur_seg, (uint64_t)tape.size(), ++seg_seq_ctr});  // leg155: seq for per-set waits
        ++subs_ctr;   // leg228: count submissions, so "80 per token" is measured and not inferred from tape sizes
        tape.clear();
    }
    void sync() {
        for (auto& pe : pending) {
            double s = ctx.wait(pe.r);
            if (std::getenv("Q4RUN_PROFILE")) {
                prof_wait_s += s;
                auto& e = prof_seg[pe.label];
                e.first += s * 1000.0; e.second += pe.nd;
            }
        }
        pending.clear();
    }
    void flushsync() { flush(); sync(); }
    // Wait all pending segments except the most recent (keep GPU 1 segment ahead).
    void drain_except_last() {
        if (pending.size() <= 1) return;
        size_t keep = pending.size() - 1;
        for (size_t i = 0; i < keep; ++i) {
            double s = ctx.wait(pending[i].r);
            if (std::getenv("Q4RUN_PROFILE")) prof_wait_s += s;
        }
        pending.erase(pending.begin(), pending.begin() + keep);
    }
    struct Pend { vk::Context::Recorded r; std::string label; uint64_t nd; uint64_t seq = 0; };  // leg155: seq
    uint64_t seg_seq_ctr = 0;  // leg155
    std::vector<Pend> pending;
    std::vector<vk::Dispatch> tape;
    std::string cur_seg;
    std::map<std::string, std::pair<double, uint64_t>> prof_seg;
    double prof_run_s = 0.0; uint64_t prof_nd = 0; double prof_stage_s = 0.0;
    double prof_rec_s = 0.0, prof_wait_s = 0.0, prof_sub_s = 0.0, prof_route_s = 0.0;
};

}  // namespace q4run
