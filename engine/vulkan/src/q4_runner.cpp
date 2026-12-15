// q4_runner.cpp - tape order per wubu_qwen4_layer.c:
//   embed broadcast -> [PLE if L1] -> per layer:
//     hc_mix(attn) -> GDN block | QSA block -> hc_combine(attn inject)
//     -> hc_mix(ffn) -> routed experts + shared expert -> hc_combine
//   head hc_mix -> Q5_K argmax (nlay==40 only)
// Weights: dense tensors uploaded once; 3D expert tensors staged per
// selected expert from the mmap (memcpy into host-visible staging).
#include "q4_runner.h"

#include <sys/mman.h>
#include <sched.h>
#include <thread>  // leg156  // leg142: DMA event spin-wait
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>

namespace q4run {
namespace {
const uint32_t NE = 2048, HC = 4, LR = 256;
const uint32_t HID = HC * NE;             // 8192
const uint32_t CONVD = 8192, VD = 4096;   // value_dim = 32*128
const uint32_t KEYD = 2048, DK = 128, DV = 128, NVH = 32, NKH = 16;
const uint32_t NEXP = 256, KUSE = 8, FF = 512;
const uint32_t NH = 16, NKV = 2, HD = 256, ROPE_DIM = 64;
const float EPS = 1e-6f, ROPE_BASE = 10000000.0f;
const float QSCALE = 0.08838834764831845f;  // 1/sqrt(128)

float fp16f(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1F, frac = h & 0x3FF;
    uint32_t b;
    if (exp == 0) {
        if (frac == 0) b = sign;
        else {  // subnormal: renormalize (frac<<13 alone yields 1e-37-class garbage)
            uint32_t e = 0, f = frac;
            while ((f & 0x400u) == 0) { f <<= 1; ++e; }
            b = sign | ((113u - e) << 23) | ((f & 0x3FFu) << 13);
        }
    }
    else if (exp == 31) b = sign | (0xFFu << 23) | (frac << 13);
    else b = sign | ((exp + 112) << 23) | (frac << 13);
    float f; std::memcpy(&f, &b, 4); return f;
}
static uint16_t f2h16(float v) {  // leg176: f32 -> f16 bits (saturating, RTNE-ish trunc)
    uint32_t b; std::memcpy(&b, &v, 4);
    uint32_t s = (b >> 31) & 1u; int e = (int)((b >> 23) & 0xff) - 112; uint32_t mm = (b & 0x7fffffu) >> 13;
    if (e <= 0) return (uint16_t)(s << 15); if (e > 30) return (uint16_t)((s << 15) | (31u << 10));
    return (uint16_t)((s << 15) | ((uint32_t)e << 10) | mm);
}
static uint16_t bf2h16(uint16_t u) { uint32_t b = (uint32_t)u << 16; float f; std::memcpy(&f, &b, 4); return f2h16(f); }  // leg176
const int8_t IQ4NL_KV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
void iq4nl_row(const uint8_t* src, float* y, uint32_t n) {
    for (uint32_t b = 0; b < n / 32; ++b) {
        const uint16_t dh = (uint16_t)src[b * 18] | ((uint16_t)src[b * 18 + 1] << 8);
        float d = fp16f(dh);
        const uint8_t* qs = src + b * 18 + 2;
        for (int j = 0; j < 16; ++j) {
            y[b * 32 + j] = d * (float)IQ4NL_KV[qs[j] & 0x0F];
            y[b * 32 + j + 16] = d * (float)IQ4NL_KV[qs[j] >> 4];
        }
    }
}
bool is_expert3d(const std::string& n) {
    return n.find("ffn_gate_exps") != std::string::npos ||
           n.find("ffn_up_exps") != std::string::npos ||
           n.find("ffn_down_exps") != std::string::npos;
}
std::string blk(int il, const char* fam) { return "blk." + std::to_string(il) + "." + fam; }
}  // namespace

const q4gguf::Tensor* Runner::T(const std::string& name) const {
    const q4gguf::Tensor* t = model.find(name);
    if (!t) std::fprintf(stderr, "runner: missing tensor %s\n", name.c_str());
    return t;
}
const uint8_t* Runner::bytes(const std::string& name) const {
    const q4gguf::Tensor* t = T(name);
    return (const uint8_t*)shard_base[t->shard] + t->file_off;
}
vk::Buffer& Runner::DW(const std::string& name) { return dev[name]; }
vk::Buffer& Runner::DWd(const std::string& name, uint32_t type) {  // leg144
    if ((q6k_pk && type == 14) || (q5k_pk && type == 13)) { auto it = dev_pk.find(name); if (it != dev_pk.end()) return it->second; }  // leg144+151
    return dev[name];
}

void Runner::gemv(const vk::Buffer& W, const vk::Buffer& X, const vk::Buffer& Y,
                  uint32_t type, uint32_t n_in, uint32_t rows, float scale, size_t woff,
                  size_t xoff, size_t yoff, bool packed) {  // leg144: packed selects pk kernel
    const char* nm = nullptr;
    static const bool mv3 = std::getenv("Q4MVLEGACY") == nullptr;  // leg207: q6k_mv3 (16-thread groups) is the default; Q4MVLEGACY=1 restores q6k_mv
    switch (type) {
        // leg242: q4k_mv_ilp (two superblocks in flight) is now the DEFAULT - 3 interleaved rounds at N=64 gave
        // medians 34.7 base vs 36.0 ilp (+3.7%, parity exact per leg214). Q4NILP=1 restores the single-flight body.
        case 12: nm = q4idot ? "q4k_mv_idot" : (std::getenv("Q4MVK") ? "q4k_mvk4_bench" : (std::getenv("Q4NILP") ? "q4k_mv" : "q4k_mv_ilp")); break;   // leg245: Q4MVK=4 -> K=4 rows of arithmetic, one output (bench)
        case 16: nm = "iq2xxs_mv"; break;
        case 17: nm = std::getenv("IQ2MVK") ? "iq2xs_mvk4_bench" : "iq2xs_mv"; break;   // leg247
        case 22: nm = "iq2s_mv"; break;
        case 18: nm = "iq3xxs_mv"; break;
        case 14: nm = packed ? "q6k_mv_pk" : (mv3 ? "q6k_mv3" : "q6k_mv"); break;  // leg207: q6k_mv3 (16-thread groups) default; Q4MVLEGACY=1 -> q6k_mv

        // leg243: q8_0_mv_ilp (two blocks in flight) measured SLOWER - 35.2/35.1 vs 36.0/35.8 - so the original
        // stays the default and the ILP body is kept behind Q8ILP=1 for future experiments.
        case 8: nm = std::getenv("Q8MVK") ? "q8_0_mvk4_bench" : (std::getenv("Q8ILP") ? "q8_0_mv_ilp" : "q8_0_mv"); break;   // leg246
        case 30: nm = "bf16_mv"; break;
        case 0: nm = "f32_mv"; break;
        default: std::fprintf(stderr, "runner: no GEMV for type %u\n", type); return;
    }
    vk::Dispatch d; d.p = &pipe[nm];
    // leg237: Q4NB_AFTER=<pipeline> drops the barrier before the gemv that follows a dispatch of that pipeline.
    // Rationale, measured elsewhere in the ledger: 1 dispatch = 89 GB/s, 8 overlapping dispatches = 214 GB/s (2.4x),
    // and every dispatch here carries a full memory barrier by default. This finds the pairs whose consumer does
    // not actually read the producer's output - those may overlap. seq: is the gate; a wrong token means keep it.
    {
        static const char* nba = std::getenv("Q4NB_AFTER");
        static const char* prev_nm = nullptr;
        if (nba && prev_nm && std::strcmp(prev_nm, nba) == 0) d.barrier = false;
        prev_nm = nm;
    }
    if (type == 12 && q4idot) {  // leg147: quantize activations, then packed-idot MV
        vk::Dispatch qd; qd.p = &pipe["q8_act32"];
        qd.args = {vk::Arg::B(X, xoff), vk::Arg::B(xq_scratch), vk::Arg::B(xs_scratch), vk::Arg::V(n_in)};
        qd.grid[0] = (n_in / 32u + 255u) / 256u; qd.tg[0] = 256; run1(qd);
        d.args = {vk::Arg::B(W, woff), vk::Arg::B(xq_scratch), vk::Arg::B(xs_scratch), vk::Arg::B(Y, yoff), vk::Arg::V(n_in), vk::Arg::V(rows)};
    } else
    d.args = {vk::Arg::B(W, woff), vk::Arg::B(X, xoff), vk::Arg::B(Y, yoff), vk::Arg::V(n_in), vk::Arg::V(rows)};
    {   // leg239: hazard metadata. W and X are read-only (read vs read never conflicts), Y is the only writer,
        // so its range is what decides whether this dispatch may overlap its neighbour.
        d.args[0].rw = 1; d.args[1].rw = 1;
        d.args[2].rw = 2;   // range left 0: some kernels write more than rows*4, so sizes must not be trusted
                            // until each one is verified (leg239 measured a seq divergence with sizes on).
    }
    if (type == 8 || type == 12) d.args.push_back(vk::Arg::V(scale));   // leg221: q4k_mv has out_scale too; dropping it made every Q4_K down-projection hc times too large
    if (type == 0) { d.args.push_back(vk::Arg::V(0u)); d.args.push_back(vk::Arg::V(rows)); }  // f32 xstride/ystride (decode M=1)
    if (type == 30) { d.args.push_back(vk::Arg::V(0u)); d.args.push_back(vk::Arg::V(rows)); d.args.push_back(vk::Arg::V(scale)); }  // leg174: bf16 xstride/ystride/scale (decode M=1)
    if (type == 16 || type == 17 || type == 22 || type == 18) {
        const uint32_t iqbs = type == 16 ? 66 : type == 17 ? 74 : type == 22 ? 82 : 98;
        d.args.push_back(vk::Arg::V(rows * (n_in / 256) * iqbs));  // estr (single expert)
        d.args.push_back(vk::Arg::V(0u));                                // xstride
        d.args.push_back(vk::Arg::V(rows));                              // rows_per
        d.args.push_back(vk::Arg::B(X, xoff));                           // IDX dummy (use_idx=0)
        d.args.push_back(vk::Arg::V(0u));                                // use_idx
        if (type == 16 || type == 17 || type == 22) {                     // leg87 YOFF dummy; 22 batched-down
            d.args.push_back(vk::Arg::B(X, xoff));
            d.args.push_back(vk::Arg::V(0u));                            // use_yoff
        }
    }
    d.grid[0] = (type == 16 || type == 17 || type == 22 || type == 18 || type == 12 || (type == 14 && packed)) ? (rows + 15) / 16  // leg144
                    : (type == 14 || type == 8 || type == 0)
                        ? (rows + 7) / 8 : type == 30 ? (rows + 15) / 16 : (rows + 255) / 256; d.tg[0] = 256;  // leg159 bf16 16 rows/WG
    if (mv3 && type == 14 && !packed) { d.grid[0] = rows; d.tg[0] = 128; }  // leg207: one row per 128-thread WG
    run1(d);
}

void Runner::gemv_d(const vk::Buffer& W, const vk::Buffer& X, const vk::Buffer& Y,
                    uint32_t type, uint32_t n_in, uint32_t rows, float scale, size_t woff,
                    size_t xoff, size_t yoff) {  // leg144
    gemv(W, X, Y, type, n_in, rows, scale, woff, xoff, yoff, q6k_pk);
}

// leg219: the MTP block's input chain, stages 1-3 of the draft. Reference is qwen4exp.cpp:641-648:
//   e_norm   = RMSNorm(token_embd[t], nextn.enorm)            (repeated across streams by mtp_input)
//   h_norm_c = RMSNorm(streams[c*n_embd], nextn.hnorm[c*n_embd])   <- hc_norm_gamma, per stream
//   cur_c    = eh_proj @ [e_norm ; h_norm_c]                 (4096 -> 2048 per stream)
// Stage 3 is ONE expert-batched dispatch: estr=0 keeps every stream on the same matrix while the
// X stride walks streams and the yoff table places each stream's 2048 rows.
bool Runner::mtp_in_build(int32_t tok) {
    if (nlay < 0) return false;
    const q4gguf::Tensor* te = T("token_embd.weight");
    if (!te) return false;
    const uint32_t emb_rowb = (uint32_t)(te->nbytes / te->dims[1]);
    if (!mtp_e.bytes) return false;   // allocated in init (mid-tape ctx.alloc crashed)
    if (std::getenv("Q4MTP_TRACE")) {
        std::fprintf(stderr, "mtp trace: pipe=%d emb=%d enorm=%d hnorm=%d eh=%zu\n",
                     (int)pipe.count("mtp_input"), (int)!!te,
                     (int)dev.count(blk(nlay, "nextn.enorm.weight")),
                     (int)dev.count(blk(nlay, "nextn.hnorm.weight")),
                     DW(blk(nlay, "nextn.eh_proj.weight")).bytes);
    }
    // 1) embedding row. token_embd is NOT device-resident in the default build (emb_staged: the loader
    // skips it deliberately), so the staged path is the correct one - DW() would return a default Buffer
    // and record_graph would dereference a null handle (measured: segfault inside flushsync).
    if (mtp_rows.bytes < emb_rowb) mtp_rows = ctx.alloc(emb_rowb);
    std::memcpy(mtp_rows.ptr, shard_base[te->shard] + te->file_off + (size_t)tok * emb_rowb, emb_rowb);
    {
        vk::Dispatch d; d.p = &pipe["iq4nl_embed_st"];
        d.args = {vk::Arg::B(mtp_rows), vk::Arg::B(mtp_emb), vk::Arg::V(NE), vk::Arg::V(emb_rowb)};
        d.grid[0] = 1; d.tg[0] = 256; run1(d);
    }
    if (std::getenv("Q4MTP_TRACE")) { std::fprintf(stderr, "mtp stage 1 ok\n"); flushsync(); }
    {   // 2a) e_norm (one stream, gamma = nextn.enorm)
        if (std::getenv("Q4MTP_TRACE")) std::fprintf(stderr, "mtp 2a: enter\n");
        vk::Dispatch d; d.p = &pipe["hc_norm_gamma"];
        d.args = {vk::Arg::B(mtp_emb), vk::Arg::B(DW(blk(nlay, "nextn.enorm.weight"))), vk::Arg::B(mtp_e),
                  vk::Arg::V(NE), vk::Arg::V(EPS), vk::Arg::V(NE)};
        if (std::getenv("Q4MTP_TRACE")) std::fprintf(stderr, "mtp 2a: args built (emb=%zu gamma=%zu out=%zu)\n",
                                                         mtp_emb.bytes, DW(blk(nlay, "nextn.enorm.weight")).bytes, mtp_e.bytes);
        d.grid[0] = 1; d.tg[0] = 256; run1(d);
        if (std::getenv("Q4MTP_TRACE")) std::fprintf(stderr, "mtp 2a: queued\n");
    }
    if (std::getenv("Q4MTP_TRACE")) { std::fprintf(stderr, "mtp stage 2a ok\n"); flushsync(); }
    {   // 2b) h_norm_c (HC streams, gamma = nextn.hnorm, which is hc*n_embd wide)
        vk::Dispatch d; d.p = &pipe["hc_norm_gamma"];
        d.args = {vk::Arg::B(streams), vk::Arg::B(DW(blk(nlay, "nextn.hnorm.weight"))), vk::Arg::B(mtp_h),
                  vk::Arg::V(NE), vk::Arg::V(EPS), vk::Arg::V(HC * NE)};
        d.grid[0] = HC; d.tg[0] = 256; run1(d);
    }
    if (std::getenv("Q4MTP_TRACE")) { std::fprintf(stderr, "mtp stage 2b ok\n"); flushsync(); }
    {   // 3a) concat [e_norm ; h_norm_c] per stream
        vk::Dispatch d; d.p = &pipe["mtp_input"];
        d.args = {vk::Arg::B(mtp_e), vk::Arg::B(mtp_h), vk::Arg::B(mtp_cur), vk::Arg::V(NE)};
        d.grid[0] = HC; d.tg[0] = 256; run1(d);
    }
    if (std::getenv("Q4MTP_TRACE")) {
        flushsync();
        auto rms_of = [](const vk::Buffer& b, size_t off, size_t n) {
            const float* p = b.as<float>() + off; double s2 = 0;
            for (size_t i = 0; i < n; ++i) s2 += (double)p[i] * p[i];
            return std::sqrt(s2 / (double)n);
        };
        std::fprintf(stderr, "mtp trace: e=%.6f", rms_of(mtp_e, 0, NE));
        for (uint32_t c = 0; c < HC; ++c) std::fprintf(stderr, " h%u=%.6f", c, rms_of(mtp_h, (size_t)c * NE, NE));
        std::fprintf(stderr, "\n");
        for (uint32_t c = 0; c < HC; ++c)
            std::fprintf(stderr, "mtp trace: cur%u e-part=%.6f h-part=%.6f\n", c,
                         rms_of(mtp_cur, (size_t)c * 2 * NE, NE),
                         rms_of(mtp_cur, (size_t)c * 2 * NE + NE, NE));
        std::fprintf(stderr, "mtp stage 3a ok\n");
    }
    // 3b) eh_proj per stream. Measured: the single expert-batched dispatch (gemv_x, ntok=HC, estr=0,
    // xstride=2*n_embd*4, yoff table) filled stream 0 and left streams 1-3 untouched - inputs were verified
    // good (cur has 4 distinct streams), so the fault is in that path, not the chain. Per-stream gemv_d is
    // the well-tested path; revisit the batched form once this is gated.
    const vk::Buffer& weh = DW(blk(nlay, "nextn.eh_proj.weight"));
    for (uint32_t c = 0; c < HC; ++c)
        gemv_d(weh, mtp_cur, mtp_z, 12, 2 * NE, NE, 1.0f, 0, (size_t)c * 2 * NE * 4, (size_t)c * NE * 4);
    // leg223: REQUIRED. Measured: with Q4MTP_TRACE=1 (which forces a flushsync after each stage) acceptance is
    // 6/8; without those flushes it is 0/8. The draft block reads mtp_z immediately after these writes, so the
    // input build needs an explicit completion point - the per-dispatch barrier policy does not order a
    // write into a buffer against a later dispatch that reads the same buffer through a different handle
    // alias. Cost: one sync per token, which is the price of being correct.
    flushsync();
    return true;
}

void Runner::hc_mix(const std::string& norm, const std::string& down, const std::string& up, bool head) {
    {   // xn = rmsnorm(streams) * gamma
        if (std::getenv("Q4RUN_TRACE")) {
            const float* gm = DW(norm).as<float>(); const float* st = streams.as<float>();
            std::fprintf(stderr, "trace norm(%s): gamma0=%g gamma1=%g streams0=%g streams2048=%g wbytes=%zu\n",
                         norm.c_str(), gm[0], gm[1], st[0], st[NE], DW(norm).bytes);
        }
        vk::Dispatch d; d.p = &pipe["hc_norm_gamma"];
        d.args = {vk::Arg::B(streams), vk::Arg::B(DW(norm)), vk::Arg::B(xn), vk::Arg::V(NE), vk::Arg::V(EPS), vk::Arg::V(HC * NE)};
        d.grid[0] = HC; d.tg[0] = 256; run1(d);
    }
    const uint32_t drows = head ? LR : LR + HC;
    const q4gguf::Tensor* td = T(down);
    gemv_d(DWd(down, td->type), xn, loinj, td->type, HID, drows, 1.0f / (float)HC);
    {   // silu lo in place; inject = tail rows (skipped for head: hc=0)
        vk::Dispatch d; d.p = &pipe["hc_silu_split"];
        d.args = {vk::Arg::B(loinj), vk::Arg::B(inject), vk::Arg::V(LR), vk::Arg::V(head ? 0u : HC), vk::Arg::V(LR + HC)};
        d.grid[0] = (drows + 255) / 256; d.tg[0] = 256; run1(d);
    }
    const q4gguf::Tensor* tu = T(up);
    { auto it16 = dev16.find(up);
      if (it16 != dev16.end() && tu->type == 30) {  // leg176: F16 hc_up decode via f16_mv (mirrors gemv type30 args exactly)
          vk::Dispatch d; d.p = &pipe["f16_mv"];
          d.args = {vk::Arg::B(it16->second), vk::Arg::B(loinj), vk::Arg::B(gatebuf), vk::Arg::V(LR), vk::Arg::V(HID), vk::Arg::V(0u), vk::Arg::V(HID), vk::Arg::V(1.0f)};
          d.grid[0] = (HID + 15) / 16; d.tg[0] = 256; run1(d);
      } else gemv_d(DWd(up, tu->type), loinj, gatebuf, tu->type, LR, HID);
    }
    {   // mixed = mean_s xn[s] * sigmoid(gate[s])
        vk::Dispatch d; d.p = &pipe["hc_mix_collapse"];
        d.args = {vk::Arg::B(xn), vk::Arg::B(gatebuf), vk::Arg::B(mixed), vk::Arg::V(NE), vk::Arg::V(HC), vk::Arg::V(HC * NE)};
        d.grid[0] = (NE + 255) / 256; d.tg[0] = 256; run1(d);
    }
    if (std::getenv("Q4RUN_TRACE")) {
        flushsync();
        const float* m = mixed.as<float>(); const float* g8 = gatebuf.as<float>(); const float* x8 = xn.as<float>();
        std::fprintf(stderr, "trace mix(%s): xn0=%g gate0=%g mixed0=%g mixed1=%g\n", norm.c_str(), x8[0], g8[0], m[0], m[1]);
    }
}

bool Runner::init(const std::vector<std::string>& shards, int nlay_, std::string* err) {
    nlay = nlay_;
    mtp_on = std::getenv("Q4MTP") != nullptr;   // leg216: load blk.<nlay> (MTP draft block)
    if (!model.load(shards, err)) return false;
    for (auto& p : shards) {
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) { *err = "open " + p; return false; }
        off_t sz = ::lseek(fd, 0, SEEK_END);
        void* m = ::mmap(nullptr, (size_t)sz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) { *err = "mmap " + p; return false; }
        shard_base.push_back(m);
    }
    if (const char* adv_env = std::getenv("Q4FADVISE")) {  // leg156: prefetch expert ranges (cold skeleton 13.6s fault-bound vs 3.1s warm)
        auto adv_t0 = std::chrono::steady_clock::now();
        if (adv_env[0] == '2') {  // parallel prefetch threads (madvise WILLNEED + readahead(2) measured inert; mode3=explicit reads)
            const int NT = 4;
            std::vector<std::thread> ths;
            for (int tid = 0; tid < NT; ++tid) ths.emplace_back([&, tid]() {
                std::vector<int> fds;
                for (auto& sp : shards) fds.push_back(::open(sp.c_str(), O_RDONLY));
                int idx = 0;
                std::vector<char> buf(1 << 20);
                for (auto& t : model.tensors) {
                    if (t.name.find("_exps.") == std::string::npos || (idx++ % NT) != tid) continue;
                    if (adv_env[1] == '3') {  // leg156 mode3: explicit parallel reads (populate cache deterministically)
                        size_t done = 0;
                        while (done < t.nbytes) {
                            size_t want = std::min(buf.size(), (size_t)t.nbytes - done);
                            ssize_t r = ::pread(fds[t.shard], buf.data(), want, (off_t)(t.file_off + done));
                            if (r <= 0) break;
                            done += (size_t)r;
                        }
                    } else ::readahead(fds[t.shard], (off_t)t.file_off, (size_t)t.nbytes);
                }
                for (int fd : fds) if (fd >= 0) ::close(fd);
            });
            for (auto& th : ths) th.join();
        } else {
            long ps = ::sysconf(_SC_PAGESIZE);
            for (auto& t : model.tensors) {
                if (t.name.find("_exps.") == std::string::npos) continue;
                size_t off = (size_t)t.file_off & ~(size_t)(ps - 1);
                size_t len = (size_t)t.file_off + t.nbytes - off;
                ::madvise((char*)shard_base[t.shard] + off, len, MADV_WILLNEED);
            }
        }
        if (std::getenv("Q4FADVISE_DBG")) std::fprintf(stderr, "fadvise block: %.3fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - adv_t0).count());
    }
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q4k_mv.comp", "q6k_mv.comp", "q6k_mv3.comp", "q4k_mv_idot.comp", "q8_act32.comp", "q6k_mv_pk.comp", "q8_0_mv.comp", "mk_gdn.comp", "q4k_mv_ilp.comp", "q4k_mv_q.comp", "q4k_mv_x.comp", "mtp_input.comp", "iq2xxs_mv.comp", "iq2xs_mv.comp",
                           "iq2s_mv.comp", "iq3xxs_mv.comp", "bf16_mv.comp", "iq4nl_embed.comp", "iq4nl_embed_st.comp",
                           "q5k_logits.comp", "q5k_logits_pk.comp", "argmax_reduce.comp", "hc_norm_gamma.comp", "hc_silu_split.comp",
                           "hc_mix_collapse.comp", "hc_combine.comp", "gdn_prep_conv.comp", "gdn_prep_shift.comp",
                           "gdn_prep_l2.comp", "gdn_step.comp", "gdn_prepb.comp", "gdn_cm2.comp", "gdn_norm_gate.comp", "qsa_rope_norm.comp",  // leg200
                           "qsa_split.comp", "qsa_attn.comp", "qsa_gate.comp", "fa_cm2.comp", "fa_up.comp", "kv_store.comp", "moe_route.comp", "silu_mul.comp",  // leg203 fa_cm2+qsa_gate
                           "wacc.comp", "dot1_sig.comp", "ple_gate.comp", "ple_bcast.comp", "ple_conv.comp", "f32_mv.comp",
                           "q4k_mvk4_bench.comp", "q4k_mvk4.comp", "q8_0_mvk4_bench.comp", "iq2xs_mvk4_bench.comp", "q8_0_mv_ilp.comp", "q8_act.comp", "q4k_gemm.comp", "q8_gemm.comp", "q6_gemm.comp", "gather_idx_rows.comp", "scatter_rows.comp", "q5_gemm.comp", "argmax_rows.comp", "iq2xxs_gemm.comp", "iq2xs_gemm.comp", "iq2s_gemm.comp", "iq3xxs_gemm.comp", "bf16_gemm.comp", "fill_zero.comp", "sort_hist.comp", "sort_scan.comp", "sort_scatter.comp", "sort_pad.comp", "sort32.comp", "stream_bcast.comp", "route_slots.comp", "gather_pickrows.comp", "qsa_rope_norm_g.comp", "qsa_attn_g.comp", "kv_store_g.comp", "ple_rows.comp", "ple_shift.comp", "ple_embed.comp", "iq2xxs_gu.comp", "cm2_gemm2.comp", "act_f16t.comp", "act_f16t2.comp", "silu_tpose.comp", "f16_mv.comp", "cm2_q5k.comp"});  // leg170+leg176+leg179 (cm2_q6k per-shape on demand, leg181)
    const char* names[] = {"q4k_mv", "q6k_mv", "q6k_mv3", "q4k_mv_idot", "q8_act32", "q6k_mv_pk", "q8_0_mv", "q8_0_mv_ilp", "q8_0_mvk4_bench", "iq2xs_mvk4_bench", "q4k_mvk4_bench", "q4k_mvk4", "mk_gdn", "q4k_mv_ilp", "q4k_mv_q", "q4k_mv_x", "mtp_input", "iq2xxs_mv", "iq2xs_mv", "iq2s_mv", "iq3xxs_mv",
                           "bf16_mv", "iq4nl_embed", "iq4nl_embed_st", "q5k_logits", "q5k_logits_pk", "argmax_reduce", "hc_norm_gamma",
                           "hc_silu_split", "hc_mix_collapse", "hc_combine", "gdn_prep_conv", "gdn_prep_shift",
                           "gdn_prep_l2", "gdn_step", "gdn_prepb", "gdn_cm2", "gdn_norm_gate", "qsa_rope_norm", "qsa_split", "qsa_attn", "qsa_gate", "fa_cm2", "fa_up",  // leg203 + leg212
                           "kv_store", "moe_route", "silu_mul", "wacc", "dot1_sig", "ple_gate", "ple_bcast", "ple_conv", "f32_mv",
                           "q8_act", "q4k_gemm", "q8_gemm", "q6_gemm", "gather_idx_rows", "scatter_rows", "q5_gemm", "argmax_rows", "iq2xxs_gemm", "iq2xs_gemm", "iq2s_gemm", "iq3xxs_gemm", "bf16_gemm", "fill_zero", "sort_hist", "sort_scan", "sort_scatter", "sort_pad", "sort32", "stream_bcast", "route_slots", "gather_pickrows", "q6k_mv_pk", "qsa_rope_norm_g", "qsa_attn_g", "kv_store_g", "ple_rows", "ple_shift", "ple_embed", "iq2xxs_gu", "act_f16t", "act_f16t2", "silu_tpose", "f16_mv"};  // leg170+leg176+leg179 (cm2_gemm2/cm2_q5k built per-shape on demand)
    for (auto* n : names) { if (std::string(n) != "fa_cm2" && std::string(n) != "fa_up") pipe[n] = ctx.pipeline(lib, n); }  // leg203: fa_cm2 created below with spec constants (default Br=1 FPEs driver nvvm)
    {   vk::Constants fac;  // leg203 fa_cm2 specs {WGS,Br,Bc,HSK,HSV,Clamp,D_split}: ggml coopmat2 tuning (HD>=256 -> Bc=32)
        const uint32_t fa_br = 64, fa_bc = std::getenv("FA_BC") ? (uint32_t)atoi(std::getenv("FA_BC")) : (HD >= 256 ? 32 : 64);
        fac.u(0, 128); fac.u(1, fa_br); fac.u(2, fa_bc); fac.u(3, HD); fac.u(4, HD); fac.u(5, getenv("FA_CLAMP") ? (uint32_t)atoi(getenv("FA_CLAMP")) : 0u); fac.u(6, 8);  // leg203: FA_BC env kept for sweep
        pipe["fa_cm2"] = ctx.pipeline(lib, "fa_cm2", fac); }
    if (std::getenv("Q4FA_UPSTREAM")) {  // leg212: load the ported upstream shader so its
        // 18 spec constants are validated at pipeline creation (loud failure, not silent).
        // Not dispatched yet - see the port template at the fa_cm2 dispatch site.
        vk::Constants fac18;
        const uint32_t sub = 32u;  // device subgroup size (queried: subgroupSizeControl=1)
        fac18.u(0, 128); fac18.u(1, 64); fac18.u(2, HD >= 256 ? 32u : 64u);
        fac18.u(3, HD); fac18.u(4, HD); fac18.u(5, 0); fac18.u(6, 16); fac18.u(7, 1);
        fac18.u(8, sub); fac18.u(9, 0); fac18.u(10, 0); fac18.u(11, 0);
        fac18.u(12, 0); fac18.u(13, 0);          // FaTypeK/V = 0 (F32)
        fac18.u(14, 4); fac18.u(15, 4);          // block bytes: 4 for our f32 KV, NOT 2
        fac18.u(16, 0); fac18.u(17, 1);          // BiasBins off, GQA_TOK=1
        pipe["fa_up"] = ctx.pipeline(lib, "fa_up", fac18);
        fprintf(stderr, "runner: Q4FA_UPSTREAM loaded (18 spec constants accepted)\n"); }
    cm2_lib = lib; cm2_on = !std::getenv("Q4CM2");  // leg176

    auto A = [&](size_t floats) { return ctx.alloc(floats * 4); };
    streams = A(HID); xn = A(HID); loinj = A(LR + HC); gatebuf = A(HID);
    mixed = A(NE); inject = A(HC); block = A(NE);
    qkvz = A(CONVD + VD); qkv = A(CONVD); zbuf = A(VD); ba = A(2 * NVH);
    ybuf = A(VD); yout = A(VD);
    qg = A(NH * 2 * HD); qq = A(NH * HD); gtbuf = A(NH * HD);
    kbuf = A(NKV * HD); vbuf = A(NKV * HD); attnout = A(NH * HD);
    logits = A(NEXP); idxbuf = A(KUSE); wselbuf = A(KUSE);
    mk_bar = A(8);  // leg210: megakernel grid-barrier state
    eg = A(FF * KUSE); eu = A(FF * KUSE); edn = A(NE * KUSE); sgbuf = A(1); idbuf = A(1); emb1 = A(NE);
    ple_emb = A(NE); ple_key = A(HID); ple_val = A(NE); ple_kn = A(HID); ple_qn = A(HID);
    ple_gated = A(HID); ple_nrm = A(HID); ple_gate4 = A(HC); ple_hist = A(9 * HID);
    pval = A(1024); pidx = A(1024); outidx = A(1); outval = A(1);
    if (std::getenv("Q4RESIDENT") && std::atoi(std::getenv("Q4RESIDENT")) == 2 && cap > 2048) cap = 2048;  // leg204: RES2 arena (4.96GiB) needs heap0; tradeoff: ctx <=2048 tokens
    const int nl_state = nlay + (mtp_on ? 1 : 0);   // leg217: blk.<nlay> gets its own attn KV + states
    conv_state.assign(nl_state, {}); delta_state.assign(nl_state, {}); kcache.assign(nl_state, {}); vcache.assign(nl_state, {});
    size_t maxexp = 0;
    for (int il = 0; il < nl_state; ++il) {
        conv_state[il] = A(3 * CONVD);
        delta_state[il] = A((size_t)NVH * DV * DK);
        kcache[il] = A((size_t)cap * NKV * HD);
        vcache[il] = A((size_t)cap * NKV * HD);
        std::memset(conv_state[il].ptr, 0, 3 * CONVD * 4);
        std::memset(delta_state[il].ptr, 0, (size_t)NVH * DV * DK * 4);
        std::memset(kcache[il].ptr, 0, (size_t)cap * NKV * HD * 4);
        std::memset(vcache[il].ptr, 0, (size_t)cap * NKV * HD * 4);
    }
    std::memset(ple_hist.ptr, 0, 9 * HID * 4);
    if (mtp_on) {   // leg219: draft input buffers, allocated with everything else
        mtp_emb = A(NE); mtp_ids = A(1);
        mtp_e = A(NE); mtp_h = A((size_t)HC * NE);
        mtp_cur = A((size_t)HC * 2 * NE); mtp_z = A((size_t)HC * NE);
        mtp_yoff = A(HC);
        uint32_t* yo = mtp_yoff.as<uint32_t>();
        for (uint32_t c = 0; c < HC; ++c) yo[c] = c * NE;
    }
    for (auto& t : model.tensors) if (is_expert3d(t.name)) maxexp = std::max(maxexp, (size_t)t.nbytes);
    {   // resident expert pool (only expert path): default 2048 MiB, Q4RUN_POOL_MIB sizes it
        const char* pm = std::getenv("Q4RUN_POOL_MIB");
        size_t budget = pm ? ((size_t)std::atoll(pm) << 20) : ((size_t)3584 << 20);   // leg236: 3584 measured best (30.2 vs 28.8 at 2048, 28.1 at 5120)
        if (!budget) budget = (size_t)3584 << 20;  // Q4RUN_POOL_MIB=0 means default: pool is the only expert path
        if (budget) {
            size_t mg = 0, mu = 0, md = 0;
            for (int il = 0; il < nl_state; ++il) {
                const q4gguf::Tensor* tg = T(blk(il, "ffn_gate_exps.weight"));
                const q4gguf::Tensor* tu = T(blk(il, "ffn_up_exps.weight"));
                const q4gguf::Tensor* td = T(blk(il, "ffn_down_exps.weight"));
                if (tg) mg = std::max(mg, (size_t)tg->nbytes / NEXP);
                if (tu) mu = std::max(mu, (size_t)tu->nbytes / NEXP);
                if (td) md = std::max(md, (size_t)td->nbytes / NEXP);
            }
            pool_ebg = mg; pool_ebu = mu; pool_ebd = md;
            pool_cap = budget / (mg + mu + md);
            // leg128/133: pool staging mode. Q4STAGE_DMA=1 -> device-local pool +
            // transfer-queue DMA with GPU event wait (Strata pattern, leg133);
            // default -> mapped alloc + BAR memcpy (leg128: measured faster than
            // the old host-polled DMA; leg133 retests with pre-wait overlap).
            // leg199: pool alloc DEFERRED to first decode step (ensure_pool) — pool counts against heap0
            // (ctx.alloc picks the DL|HV type on heap 0) and starved the resident arena (2.0 GiB). Prefill never touches pool.
            slotidx = ctx.alloc(64);
            yofftab = ctx.alloc(64);
            slotidx2 = ctx.alloc(64);
            yofftab2 = ctx.alloc(64);
            slotidx3 = ctx.alloc(64);
            eg_compact = ctx.alloc(2048 * 64);  // leg136 fix: gathered eg rows for subset DN (FF*KUSE floats max)
            cold_ptab = ctx.alloc(64);  // leg136 fix: pick-row table for gather
            if (std::getenv("Q4ROUTE_GPU")) {  // leg134 device-side routing tables
                slot_table = ctx.alloc(64 * 256 * 4);
                gpu_slotidx = ctx.alloc(64);
                gpu_yofftab = ctx.alloc(64);
                if (!cold_ytab_dn.handle) cold_ytab_dn = ctx.alloc(64);  // Slice B missDN ytab (s*NE)
                int32_t* st = slot_table.as<int32_t>();
                for (int i = 0; i < 64 * 256; ++i) st[i] = -1;
            }
            q6k_pk = std::getenv("Q6K_PACKED") != nullptr;  // leg144
    q4idot = std::getenv("Q4IDOT") != nullptr;  // leg147
    gu_fused = std::getenv("Q4GU_FUSED") != nullptr;  // leg170
    q5k_pk = std::getenv("Q5K_PACKED") != nullptr;  // leg151
    pfsets = std::getenv("Q4PFSETS") ? std::max(2, std::min(3, std::atoi(std::getenv("Q4PFSETS")))) : 2;
    resmod = std::getenv("Q4RESIDENT") ? std::atoi(std::getenv("Q4RESIDENT")) : 3; if (resmod < 2 || resmod > 16) resmod = 0;  // leg199 default 4; leg202 default 3 (dead pf_pval/pf_edn2 reclaimed; interleaved 731 vs 719)  // leg155 (was 3); leg186: 2 measured +3.4% under DMA2 (577 vs 558), pack neutral; clamp [2,3]: pf_exp* arrays are [3] (SETS=4 segfaulted), SETS=1 wrong (last=0)
    if (q4idot) { xq_scratch = ctx.alloc(1 << 16); xs_scratch = ctx.alloc((1 << 16) / 32 * 4); }
    const char* arena_env = std::getenv("Q4ARENA");  // leg135/136: 1=full arena, 2=hybrid pool+arena
            if (arena_env && arena_env[0] != '0') {
                arena_g.assign(nlay, vk::Buffer{}); arena_u.assign(nlay, vk::Buffer{}); arena_dn.assign(nlay, vk::Buffer{});
                yoff_const = ctx.alloc(64);
                { uint32_t* yp = yoff_const.as<uint32_t>(); for (uint32_t s = 0; s < 64; ++s) yp[s] = s * FF; }
                bool ok = true;
                auto t_ar0 = std::chrono::steady_clock::now();
                for (int il2 = 0; il2 < nlay && ok; ++il2) {
                    const q4gguf::Tensor* tg2 = T(blk(il2, "ffn_gate_exps.weight"));
                    const q4gguf::Tensor* tu2 = T(blk(il2, "ffn_up_exps.weight"));
                    const q4gguf::Tensor* td2 = T(blk(il2, "ffn_down_exps.weight"));
                    if (!tg2 || !tu2 || !td2) { ok = false; break; }  // leg135: types vary per layer (16/17/22); same gemv_x kernels as pool path
                    arena_g[il2] = ctx.alloc_staging(tg2->nbytes);  // leg135: host-RAM tier forced (alloc() aperture quota dies ~7GB)
                    arena_u[il2] = ctx.alloc_staging(tu2->nbytes);
                    arena_dn[il2] = ctx.alloc_staging(td2->nbytes);
                    if (!arena_g[il2].handle || !arena_u[il2].handle || !arena_dn[il2].handle) { ok = false; break; }
                    std::memcpy(arena_g[il2].ptr, (const uint8_t*)shard_base[tg2->shard] + tg2->file_off, tg2->nbytes);
                    std::memcpy(arena_u[il2].ptr, (const uint8_t*)shard_base[tu2->shard] + tu2->file_off, tu2->nbytes);
                    std::memcpy(arena_dn[il2].ptr, (const uint8_t*)shard_base[td2->shard] + td2->file_off, td2->nbytes);
                }
                arena_on = ok && arena_env[0] != '2';
                arena_hybrid = ok && arena_env[0] == '2';
                graph_mode = arena_on && std::getenv("Q4GRAPH") != nullptr && std::getenv("Q4ROUTE_GPU") == nullptr;  // leg163
                if (std::getenv("Q4GRAPH") != nullptr && !arena_on)
                    std::fprintf(stderr, "runner: Q4GRAPH needs full arena (Q4ARENA=1) - graph off\n");
                if (graph_mode) {
                    pos_buf = ctx.alloc(16); ple_rows_buf = ctx.alloc(64);
                    const q4gguf::Tensor* tt2 = T("per_layer_token_embd.weight");  // leg163: 150M-row table stays host-resident in <=1.2GiB chunks (single SSBO binding > maxStorageBufferRange reads garbage); GPU reads rows over PCIe
                    const size_t rowb2 = (size_t)(tt2->dims[0] / 32) * 18;
                    const uint32_t chunk_rows = 1u << 24;  // x72B = 1.21 GiB per chunk
                    const uint64_t nch = (tt2->nbytes / rowb2 + chunk_rows - 1) / chunk_rows;
                    const uint8_t* tbl2 = (const uint8_t*)shard_base[tt2->shard] + tt2->file_off;
                    for (uint64_t ci = 0; ci < nch; ++ci) {
                        const size_t coff = (size_t)ci * chunk_rows * rowb2;
                        const size_t clen = std::min(tt2->nbytes - coff, (size_t)chunk_rows * rowb2);
                        vk::Buffer cb = ctx.alloc_staging(clen);
                        std::memcpy(cb.ptr, tbl2 + coff, clen);
                        ple_chunks.push_back(cb);
                    }
                    std::fprintf(stderr, "runner: graph mode on (persistent token tape, PLE table %.2f GiB in %llu host chunks)\n", tt2->nbytes / 1073741824.0, (unsigned long long)nch);
                }
                if (arena_hybrid) { cold_stab = ctx.alloc(64); cold_ytab = ctx.alloc(64); cold_ytab_dn = ctx.alloc(64); }
                if (!ok) {  // leg135: free partial arena (quota exhaustion must not poison pool tiers)
                    for (int il2 = 0; il2 < nlay; ++il2) {
                        if (arena_g[il2].handle) ctx.free(arena_g[il2]);
                        if (arena_u[il2].handle) ctx.free(arena_u[il2]);
                        if (arena_dn[il2].handle) ctx.free(arena_dn[il2]);
                        arena_g[il2] = {}; arena_u[il2] = {}; arena_dn[il2] = {};
                    }
                }
                double ar_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ar0).count();
                std::fprintf(stderr, "runner: arena %s (%d layers, %.2fs fill)\n", ok ? "on" : "FAILED", nlay, ar_s);
            }
            std::fprintf(stderr, "runner: expert pool cap=%zu slots (%.2f GiB budget)\n",
                         pool_cap, budget / 1073741824.0);
        }
    }

    if (const char* pd = std::getenv("Q4PACK")) {  // leg174: load what Strata loads (pack dense.bin BF16)
        pack_mode = true;
        std::string ipath = std::string(pd) + "/index.txt", dpath = std::string(pd) + "/dense.bin";
        struct Row { int kind; uint64_t dst_off, dst_bytes; };
        std::map<std::string, Row> rows;
        std::FILE* f = std::fopen(ipath.c_str(), "rb");
        if (!f) std::fprintf(stderr, "runner: Q4PACK cannot open %s\n", ipath.c_str());
        char line[1024];
        while (f && std::fgets(line, sizeof line, f)) {
            if (line[0] == '#' || line[0] == '\n') continue;
            char nm[256] = {0}; long long file = 0, kind = 0;
            unsigned long long so = 0, sb = 0, doff = 0, dby = 0;
            long long ne0 = 0, ne1 = 0; int cb = 0, cbi = 0, ge = 0, bk = 0, ho = 0, sfp = 0, ak = 0;
            unsigned long long cby = 0, sby = 0, oby = 0;
            int n = std::sscanf(line, "%255s %lld %lld %llu %llu %llu %llu %lld %lld %d %d %d %d %d %llu %llu %llu %d %d",
                                nm, &file, &kind, &so, &sb, &doff, &dby, &ne0, &ne1, &cb, &cbi, &ge, &bk, &ho, &cby, &sby, &oby, &sfp, &ak);
            if (n == 19 && file == 0 && dby > 0) rows[nm] = {(int)kind, doff, dby};
        }
        if (f) std::fclose(f);
        int fd = ::open(dpath.c_str(), O_RDONLY);
        struct stat st{};
        uint8_t* pb = nullptr;
        if (fd >= 0 && ::fstat(fd, &st) == 0) pb = (uint8_t*)::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (!pb || pb == MAP_FAILED) std::fprintf(stderr, "runner: Q4PACK cannot mmap %s\n", dpath.c_str());
        else {
            pack_base = pb;
            auto ends = [](const std::string& n, const char* suf) { size_t L = std::strlen(suf); return n.size() > L && n.compare(n.size() - L, L, suf) == 0; };
            int nov = 0, nskip = 0;
            for (auto& t : model.tensors) {
                uint64_t elems = 1; for (uint32_t di = 0; di < t.ndims; ++di) elems *= t.dims[di];
                std::vector<std::pair<uint64_t, uint64_t>> segs;
                auto addrow = [&](const std::string& pn) {
                    auto it = rows.find(pn);
                    if (it != rows.end() && it->second.kind == 4) segs.push_back({it->second.dst_off, it->second.dst_bytes});
                };
                if (ends(t.name, "hc_attn_up.weight") || ends(t.name, "hc_ffn_up.weight") ||
                    ends(t.name, "output_hc_down.weight") || ends(t.name, "output_hc_up.weight") ||
                    ends(t.name, "ffn_gate_inp.weight"))
                    addrow(t.name);
                else if (ends(t.name, "hc_attn_down_inject.weight")) { std::string p = t.name.substr(0, t.name.find("hc_attn_down_inject")); addrow(p + "hc_attn_down.weight"); addrow(p + "hc_attn_inject.weight"); }
                else if (ends(t.name, "hc_ffn_down_inject.weight")) { std::string p = t.name.substr(0, t.name.find("hc_ffn_down_inject")); addrow(p + "hc_ffn_down.weight"); addrow(p + "hc_ffn_inject.weight"); }
                else if (ends(t.name, "ssm_beta_alpha.weight")) { std::string p = t.name.substr(0, t.name.find("ssm_beta_alpha")); addrow(p + "ssm_beta.weight"); addrow(p + "ssm_alpha.weight"); }
                else continue;
                uint64_t tot = 0; for (auto& sg : segs) tot += sg.second;
                const char* cls = ends(t.name, "down_inject") ? "down_inject" : ends(t.name, "beta_alpha") ? "beta_alpha" : ends(t.name, "gate_inp") ? "gate_inp" : "up";
                if (segs.empty() || tot != elems * 2) { if (nskip < 3) std::fprintf(stderr, "packskip %s %s elems=%llu tot=%llu segs=%zu\n", cls, t.name.c_str(), (unsigned long long)elems, (unsigned long long)tot, segs.size()); ++nskip; continue; }  // leg174: BF16 bytes must match GGUF elems
                pack_segs[t.name] = segs;
                t.type = 30; t.nbytes = tot;  // leg174: BF16 override (gemv/gemm dispatch by type)
                ++nov;
            }
            std::fprintf(stderr, "runner: Q4PACK %s dense.bin %.2f GiB, %d BF16 overrides (%d skipped)\n",
                         pd, st.st_size / 1073741824.0, nov, nskip);
        }
    }
    // dense uploads (skip experts + PLE table tensor)
    size_t up_bytes = 0;
    for (auto& t : model.tensors) {
        if (is_expert3d(t.name)) continue;
        if (t.name == "per_layer_token_embd.weight") continue;
        if (t.name == "token_embd.weight" && !std::getenv("Q4EMBD_DEV") && !graph_mode) { emb_staged = true; continue; }  // leg204: staged rows from mmap (leg206: graph mode needs device-resident table - idbuf-indexed embed inside the tape)
        const int ilayer = t.name.rfind("blk.", 0) == 0 ? std::atoi(t.name.c_str() + 4) : -1;
        // leg216: Q4MTP=1 also residents blk.<nlay> - the MTP/draft block. It is a full attention
        // layer plus the nextn head (eh_proj, enorm, hnorm, hc_head_*), ~25 MB, and without it the
        // engine has no draft head at all (measured: every blk.40 tensor read "absent 0 B").
        if (ilayer >= nlay && !(mtp_on && ilayer == nlay)) continue;
        const bool cm2up = cm2_on && pack_segs.count(t.name) &&  // leg176: hc_up pack tensors keep ONE F16 copy (decode f16_mv, prefill cm2); BF16 original dropped (extra device copies spill pf staging to PCIe heap -- measured 114 vs 403 tok/s)
            (t.name.size() > 16 && t.name.compare(t.name.size() - 16, 16, "hc_attn_up.weight") == 0 ||
             t.name.size() > 16 && t.name.compare(t.name.size() - 16, 16, "hc_ffn_up.weight") == 0 ||
             t.name.size() > 17 && t.name.compare(t.name.size() - 17, 17, "output_hc_up.weight") == 0);
        if (std::getenv("Q4DW_LOG") && t.nbytes >= (16ull << 20)) std::fprintf(stderr, "dw %s type=%u %.1fMiB\n", t.name.c_str(), t.type, t.nbytes / 1048576.0);  // leg202 inventory
        vk::Buffer b = cm2up ? vk::Buffer{} : ctx.alloc((size_t)t.nbytes);  // leg176
        const uint8_t* src = (const uint8_t*)shard_base[t.shard] + t.file_off;
        if (t.name == "blk.1.ple_conv1d.weight") {
            // F16 -> F32 upload (kernel reads tap-major f32)
            size_t n = (size_t)t.dims[0] * t.dims[1];
            vk::Buffer bf = ctx.alloc(n * 4);
            float* dst = bf.as<float>();
            for (size_t i = 0; i < n; ++i) {
                uint16_t h = (uint16_t)src[2 * i] | ((uint16_t)src[2 * i + 1] << 8);
                dst[i] = fp16f(h);
            }
            dev[t.name] = bf;
            up_bytes += n * 4;
        } else if (pack_segs.count(t.name)) {  // leg174: pack BF16 bytes (concat segments for fused GGUF tensors)
            size_t o = 0;
            for (auto& sg : pack_segs[t.name]) o += (size_t)sg.second;
            if (cm2up) {  // leg176: single F16 copy; dev[] aliases it (decode f16_mv reads it, prefill cm2 reads dev16)
                vk::Buffer b16 = ctx.alloc(o);
                std::vector<uint16_t> tmp;
                size_t doff = 0;
                for (auto& sg : pack_segs[t.name]) {
                    const uint16_t* sp = (const uint16_t*)(pack_base + sg.first);
                    tmp.resize(sg.second / 2);
                    for (size_t i = 0; i < sg.second / 2; ++i) tmp[i] = bf2h16(sp[i]);
                    std::memcpy((uint8_t*)b16.ptr + doff, tmp.data(), (size_t)sg.second);
                    doff += (size_t)sg.second;
                }
                dev[t.name] = b16; dev16[t.name] = b16;
            } else {
                size_t oo = 0;
                for (auto& sg : pack_segs[t.name]) { std::memcpy((uint8_t*)b.ptr + oo, pack_base + sg.first, (size_t)sg.second); oo += (size_t)sg.second; }
                dev[t.name] = b;
            }
            up_bytes += o;
        } else {
            std::memcpy(b.ptr, src, (size_t)t.nbytes);
            dev[t.name] = b;
            up_bytes += (size_t)t.nbytes;
            if (q6k_pk && t.type == 14) {  // leg144: planar repack for decode; original kept for prefill GEMM
                const uint32_t nin = t.dims[0], nrows = t.dims[1], nb = nin / 256;
                if (!(nb && nin % 256 == 0 && t.nbytes == (size_t)nrows * nb * 210)) q6k_pk = false;  // leg144 guard
                else if (true) {
                    const uint32_t stride = ((nb * 210u + 15u) >> 4u) << 4u;
                    std::vector<uint8_t> pk((size_t)nrows * stride, 0);
                    for (uint32_t r = 0; r < nrows; ++r) {
                        uint8_t* dst = &pk[(size_t)r * stride];
                        for (uint32_t bb = 0; bb < nb; ++bb) {
                            const uint8_t* blk = src + ((size_t)r * nb + bb) * 210;
                            std::memcpy(dst + bb * 128, blk, 128);
                            std::memcpy(dst + nb * 128 + bb * 64, blk + 128, 64);
                            std::memcpy(dst + nb * 192 + bb * 16, blk + 192, 16);
                            std::memcpy(dst + nb * 208 + bb * 2, blk + 208, 2);
                        }
                    }
                    vk::Buffer pb = ctx.alloc(pk.size());
                    std::memcpy(pb.ptr, pk.data(), pk.size());
                    dev_pk[t.name] = pb;
                }
            }
            if (q5k_pk && t.type == 13) {  // leg151: packed-planar Q5_K (same 176B stride); original kept for prefill GEMM head
                const uint32_t nin = t.dims[0], nrows = t.dims[1], nb = nin / 256;
                if (!(nb && nin % 256 == 0 && t.nbytes == (size_t)nrows * nb * 176)) q5k_pk = false;  // leg151 guard
                else {
                    std::vector<uint8_t> pk((size_t)nrows * nb * 176, 0);
                    for (uint32_t r = 0; r < nrows; ++r) {
                        for (uint32_t bb = 0; bb < nb; ++bb) {
                            const uint8_t* blk = src + ((size_t)r * nb + bb) * 176;
                            uint8_t* dst = &pk[((size_t)r * nb + bb) * 176];
                            std::memcpy(dst, blk + 48, 128);          // QL
                            std::memcpy(dst + 128, blk + 16, 32);      // QH
                            std::memcpy(dst + 160, blk + 4, 12);       // SC
                            std::memcpy(dst + 172, blk, 4);            // d,dmin
                        }
                    }
                    vk::Buffer pb = ctx.alloc(pk.size());
                    std::memcpy(pb.ptr, pk.data(), pk.size());
                    dev_pk[t.name] = pb;
                }
            }
        }
    }
    if (!std::getenv("Q4RUN_NO_Q8GATE")) {  // leg82: gate_inp f32 -> Q8_0 for GEMM path
        auto f2h = [](float v) -> uint16_t {
            uint32_t x; std::memcpy(&x, &v, 4);
            uint32_t s = (x >> 31) & 1u; int e = (int)((x >> 23) & 0xffu) - 112;
            uint32_t m = (x & 0x7fffffu) >> 13;
            if (e <= 0) return (uint16_t)(s << 15);
            if (e > 30) return (uint16_t)((s << 15) | (31u << 10));
            return (uint16_t)((s << 15) | ((uint32_t)e << 10) | m);
        };
        for (auto& t : model.tensors) {
            if (t.type != 0 || t.name.find("ffn_gate_inp.weight") == std::string::npos ||
                t.name.find("_shexp") != std::string::npos || !dev.count(t.name)) continue;
            const uint32_t K = NE, rows = (uint32_t)(t.nbytes / ((size_t)K * 4));
            if (!rows || t.nbytes != (size_t)rows * K * 4) continue;
            const float* src = DW(t.name).as<float>();
            const uint32_t nb = K / 32;
            std::vector<uint8_t> dst((size_t)rows * nb * 34);
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t b = 0; b < nb; ++b) {
                    const float* blk = src + (size_t)r * K + b * 32;
                    float amax = 0; for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(blk[j]));
                    const float d = amax / 127.0f;
                    uint8_t* o = dst.data() + ((size_t)r * nb + b) * 34;
                    uint16_t h = f2h(d); o[0] = h & 0xff; o[1] = h >> 8;
                    for (int j = 0; j < 32; ++j) {
                        int q = d > 0 ? (int)std::lround(blk[j] / d) : 0;
                        q = std::max(-127, std::min(127, q));
                        o[2 + j] = (uint8_t)(int8_t)q;
                    }
                }
            vk::Buffer bf = ctx.alloc(dst.size());
            std::memcpy(bf.ptr, dst.data(), dst.size());
            q8conv[t.name] = bf;
        }
        if (!q8conv.empty()) std::fprintf(stderr, "runner: %zu gate_inp tensors converted to Q8_0\n", q8conv.size());
    }
    if (std::getenv("Q4MTP_PROBE")) {   // leg215: is the blk.40 MTP block actually resident on the GPU?
        const char* want[] = {"blk.40.nextn.eh_proj.weight", "blk.40.nextn.hc_head_down.weight",
                              "blk.40.nextn.hc_head_up.weight", "blk.40.nextn.enorm.weight",
                              "blk.40.nextn.hnorm.weight", "blk.40.nextn.hc_head_norm.weight",
                              "blk.40.attn_q.weight", "blk.40.ffn_gate_exps.weight", "output.weight"};
        for (const char* w : want) {
            auto it = dev.find(w);
            std::fprintf(stderr, "q4mtp: %-38s %s %zu B\n", w,
                         it != dev.end() ? "RESIDENT" : "absent  ",
                         it != dev.end() ? it->second.bytes : (size_t)0);
        }
    }
    std::fprintf(stderr, "runner: %zu dense tensors, %.2f GiB uploaded, max expert %.0f KiB\n",
                 dev.size(), up_bytes / 1073741824.0, maxexp / 1024.0);
    return true;
}

void Runner::reset_state() {
    flushsync();
    pos = 0;
    for (auto& b : conv_state) std::memset(b.ptr, 0, b.bytes);
    for (auto& b : delta_state) std::memset(b.ptr, 0, b.bytes);
    for (auto& b : kcache) std::memset(b.ptr, 0, b.bytes);
    for (auto& b : vcache) std::memset(b.ptr, 0, b.bytes);
    std::memset(ple_hist.ptr, 0, ple_hist.bytes);
}

int Runner::replay_step(int32_t tok) {  // leg163: update per-token inputs, replay persistent tape
    *idbuf.as<uint32_t>() = (uint32_t)tok;
    *pos_buf.as<uint32_t>() = pos;
    ctx.submit(graph_rec);
    ctx.wait_keep(graph_rec);
    ++pos;
    return nlay == 40 ? (int)outidx.as<uint32_t>()[0] : -1;
}
int Runner::step(int32_t tok) {  // leg163 wrapper
    if (!graph_mode) return step_impl(tok);
    if (!graph_ready) {
        const uint32_t pos0 = pos;
        recording_graph = true;
        step_impl(tok);  // records into tape; pos++ inside accounts this token
        recording_graph = false;
        const size_t nd = tape.size();
        graph_rec = ctx.record_graph(tape, tape.size(), true);
        tape.clear();
        graph_ready = true;
        pos = pos0;
        std::fprintf(stderr, "runner: graph recorded (%zu dispatches, persistent)\n", nd);
    }
    return replay_step(tok);
}
void Runner::hot_preload(std::unordered_map<uint32_t, uint32_t>& cnt, uint32_t keep) {  // leg233/234
    if (!pool_mapped || !pool_g.bytes) return;
    std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> per;
    for (auto& kv : cnt) if (kv.second) per[kv.first / NEXP].push_back({kv.second, kv.first % NEXP});
    uint32_t staged = 0;
    for (auto& lay : per) {
        auto& v = lay.second;
        std::sort(v.begin(), v.end(), [](const auto& a_, const auto& b_) { return a_.first > b_.first; });
        if (v.size() > keep) v.resize(keep);
        const int il = (int)lay.first;
        const q4gguf::Tensor* tg = T(blk(il, "ffn_gate_exps.weight"));
        const q4gguf::Tensor* tu = T(blk(il, "ffn_up_exps.weight"));
        const q4gguf::Tensor* td = T(blk(il, "ffn_down_exps.weight"));
        if (!tg || !tu || !td) continue;
        const size_t ebg = (size_t)tg->nbytes / NEXP, ebu = (size_t)tu->nbytes / NEXP, ebd = (size_t)td->nbytes / NEXP;
        for (auto& ent : v) {
            const uint32_t e = ent.second, k = (uint32_t)il * NEXP + e;
            if (pool_map.size() >= pool_cap) break;
            auto itp = pool_map.find(k);
            if (itp != pool_map.end()) {   // already resident: touch to MRU so the hot set is PROTECTED from LRU churn
                // Without this the self-calibrating path preloads 0 bytes and gains nothing (measured 32.1 vs 31.9):
                // the experts are already there, they just get evicted. Protection, not insertion, is the lever.
                pool_lru.erase(itp->second.second);
                itp->second.second = pool_lru.insert(pool_lru.begin(), k);
                continue;
            }
            const uint32_t slot = (uint32_t)pool_map.size();
            std::memcpy((uint8_t*)pool_g.ptr + (size_t)slot * pool_ebg, (const uint8_t*)shard_base[tg->shard] + tg->file_off + (size_t)e * ebg, ebg);
            std::memcpy((uint8_t*)pool_u.ptr + (size_t)slot * pool_ebu, (const uint8_t*)shard_base[tu->shard] + tu->file_off + (size_t)e * ebu, ebu);
            std::memcpy((uint8_t*)pool_dn.ptr + (size_t)slot * pool_ebd, (const uint8_t*)shard_base[td->shard] + td->file_off + (size_t)e * ebd, ebd);
            pool_map[k] = {slot, pool_lru.insert(pool_lru.begin(), k)};   // front = MRU, survives longest
            ++staged;
        }
    }
    std::fprintf(stderr, "hot: preloaded %u experts (%u per layer max) into %zu/%zu slots\n",
                 staged, keep, pool_map.size(), pool_cap);
}
void Runner::ensure_pool() {  // leg199: lazy decode expert pool (was load-time; frees heap0 for prefill arena)
    if (pool_g.bytes || !pool_cap) return;
    if (std::getenv("Q4STAGE_DMA")) {
        pool_g = ctx.alloc_device(pool_cap * pool_ebg);
        pool_u = ctx.alloc_device(pool_cap * pool_ebu);
        pool_dn = ctx.alloc_device(pool_cap * pool_ebd);
        pool_mapped = pool_g.ptr != nullptr;
        if (!pool_mapped) ctx.transfer({vk::Context::zero(pool_g, 0, 4)});
    } else {
        pool_g = ctx.alloc(pool_cap * pool_ebg);
        pool_u = ctx.alloc(pool_cap * pool_ebu);
        pool_dn = ctx.alloc(pool_cap * pool_ebd);
        pool_mapped = true;
    }
    // leg233/234: hot-expert preload. Measured (leg232): per-layer top-32 covers 89.9% of accesses, and
    // staging costs 8.3 ms of a 33 ms token (Q4SKIPSTAGE delta). Two sources for the hot set: a Q4HOTDUMP file
    // from an earlier run (Q4HOTLOAD), or counts gathered live (Q4HOT_AUTO, leg234 - removes the two-pass need).
    // sized by nlay+1: nl_state is a local in init, and +1 covers the MTP layer
    if (std::getenv("Q4HOT_AUTO")) { hot_auto = true; hot_cnt.assign(((size_t)nlay + 1u) * NEXP, 0u); }
    if (const char* hl = std::getenv("Q4HOTLOAD")) {
        if (!pool_mapped) { std::fprintf(stderr, "hot: pool is device-local; preload needs the BAR path, skipped\n"); return; }
        std::FILE* hf = std::fopen(hl, "r");
        if (!hf) { std::fprintf(stderr, "hot: cannot open %s\n", hl); return; }
        std::unordered_map<uint32_t, uint32_t> cnt;
        unsigned key;
        while (std::fscanf(hf, "%u", &key) == 1) ++cnt[key];
        std::fclose(hf);
        const char* kp = std::getenv("Q4HOT_KEEP");
        hot_preload(cnt, kp ? (uint32_t)std::atoi(kp) : 32u);
    }
}
int Runner::step_impl(int32_t tok) {
    ensure_pool();  // leg199
    static const uint32_t hot_cal = std::getenv("Q4HOT_CAL") ? (uint32_t)std::atoi(std::getenv("Q4HOT_CAL")) : 16u;
    if (hot_auto && hot_cal && pos >= hot_cal && pos % hot_cal == 0u) {   // leg235: recalibrate periodically - protection is just list moves
        std::unordered_map<uint32_t, uint32_t> cnt;
        for (size_t i = 0; i < hot_cnt.size(); ++i) if (hot_cnt[i]) cnt[(uint32_t)i] = hot_cnt[i];
        const char* kp = std::getenv("Q4HOT_KEEP");
        hot_preload(cnt, kp ? (uint32_t)std::atoi(kp) : 32u);
    }
    cur_seg = "embed";
    // embed broadcast
    {
        uint32_t* id = idbuf.as<uint32_t>(); *id = (uint32_t)tok;
        const q4gguf::Tensor* te = T("token_embd.weight");
        const uint32_t emb_rowb = (uint32_t)(te->nbytes / te->dims[1]);
        vk::Dispatch d;
        if (emb_staged && !graph_mode) {  // leg204: stage this token's row from mmap (graph_mode: idbuf-indexed device embed below; host memcpy would bake record-time token into the tape)
            if (!emb_row_st.bytes) emb_row_st = ctx.alloc(emb_rowb);
            std::memcpy(emb_row_st.as<void>(), shard_base[te->shard] + te->file_off + (size_t)tok * emb_rowb, emb_rowb);
            d.p = &pipe["iq4nl_embed_st"];
            d.args = {vk::Arg::B(emb_row_st), vk::Arg::B(emb1), vk::Arg::V(NE), vk::Arg::V(emb_rowb)};
        } else {
            d.p = &pipe["iq4nl_embed"];
            d.args = {vk::Arg::B(DW("token_embd.weight")), vk::Arg::B(idbuf), vk::Arg::B(emb1),
                      vk::Arg::V(NE), vk::Arg::V(emb_rowb)};
        }
        d.grid[0] = 1; d.tg[0] = 256; run1(d);
        if (graph_mode) {  // leg163: broadcast on GPU (tape-safe, no host readback)
            vk::Dispatch d2; d2.p = &pipe["stream_bcast"];
            d2.args = {vk::Arg::B(emb1), vk::Arg::B(streams), vk::Arg::V(NE)};
            d2.grid[0] = 1; d2.grid[1] = HC; d2.tg[0] = 256; run1(d2);
        } else {
        flushsync();  // host reads emb1 below
        float* st = streams.as<float>(); const float* e = emb1.as<float>();
        for (uint32_t s = 0; s < HC; ++s) std::memcpy(st + (size_t)s * NE, e, NE * 4);
        if (std::getenv("Q4RUN_TRACE"))
            std::fprintf(stderr, "trace embed: emb[0..3]=%g %g %g %g streams[0]=%g\n", e[0], e[1], e[2], e[3], st[0]);
        }  // leg163 non-graph
    }

    vk::Buffer trunk_streams = streams;   // leg220: the draft block runs on its own stream buffer
    // leg222 FALSIFIED: forcing the draft block to pos 0 (to give it a clean single-entry KV) dropped acceptance
    // from 6/8 to 0/16 and brought back the 220 attractor. The block needs the REAL position; its accumulating KV
    // is not the defect I assumed it was. Kept as a comment so the idea is not re-tried a third time.
    // Q4MTP_SKIPBLOCK=1: A/B against the C oracle's IN2_Q4_SKIP_BLOCK. Head on the block INPUT, no block.
    // Same D, so agreement here isolates the fault to the block; disagreement puts it in the head.
    const bool mtp_skipblk = std::getenv("Q4MTP_SKIPBLOCK") != nullptr;
    const int nl_dec = nlay + (mtp_on && std::getenv("Q4MTP_DRAFT") && !mtp_skipblk ? 1 : 0);   // leg220: draft block enabled by Q4MTP_DRAFT
    for (int il = 0; il < nl_dec; ++il) {
        cur_seg = il < nlay ? "dense" : "mtp";
        // leg217: blk.<nlay> (the MTP block) is a FULL ATTENTION layer, not GDN - il%4==3 would put it
        // on the GDN path and ask for attn_qkv_gate/ssm_* that the draft block does not have.
        if (mtp_on && il == nlay) {   // leg220: the draft block consumes eh_proj(trunk state), not the trunk streams
            if (!mtp_in_build(tok)) { std::fprintf(stderr, "mtp: input build failed\n"); return -1; }
            if (const char* dp = std::getenv("Q4MTP_DUMP")) {   // oracle: the C lineage's IN2_Q4_IN consumes this
                flushsync();
                std::FILE* fo = std::fopen(dp, "wb");
                if (fo) { std::fwrite(mtp_z.as<float>(), 4, (size_t)HC * NE, fo); std::fclose(fo); }
            }
            streams = mtp_z;
        }
        const bool is_attn = (il % 4 == 3) || (mtp_on && il == nlay);
        if (il == 1 && !std::getenv("Q4RUN_NOPLE")) {
            // PLE (CPU-tool semantics: empty predecessor history)
                        if (graph_mode) {  // leg163: hash + row decode on GPU
                vk::Dispatch d; d.p = &pipe["ple_rows"];
                d.args = {vk::Arg::B(idbuf), vk::Arg::B(ple_rows_buf)};
                d.grid[0] = 1; d.tg[0] = 256; run1(d);
                const q4gguf::Tensor* tt = T("per_layer_token_embd.weight");
                const uint32_t rowb3 = (tt->dims[0] / 32) * 18;
                const uint32_t chunk_rows3 = 1u << 24;
                for (uint32_t ci = 0; ci < ple_chunks.size(); ++ci) {  // leg163: one dispatch per table chunk (row filter in kernel)
                    vk::Dispatch d2; d2.p = &pipe["ple_embed"];
                    d2.args = {vk::Arg::B(ple_chunks[ci]), vk::Arg::B(ple_rows_buf), vk::Arg::B(ple_emb),
                               vk::Arg::V(128u), vk::Arg::V(rowb3), vk::Arg::V(ci), vk::Arg::V(chunk_rows3)};
                    d2.grid[0] = 16; d2.tg[0] = 256; run1(d2);
                }
            } else {
static const uint64_t MULT[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
            static const int64_t VOC[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                                            10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                                            10000261, 10000271, 10000303, 10000339};
            static const int64_t OFF[16] = {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602,
                                            70000771, 80000960, 90001183, 100001412, 110001659, 120001912,
                                            130002173, 140002444, 150002747};
            const int32_t EOS = 248044;
            int32_t ctxv[3] = {tok, EOS, EOS};
            int64_t rows16[16];
            for (int n = 2; n <= 3; ++n) {
                uint64_t mixedh = (uint64_t)(int64_t)ctxv[0] * MULT[0];
                for (int j = 1; j < n; ++j) mixedh ^= (uint64_t)(int64_t)ctxv[j] * MULT[j];
                for (int g = 0; g < 8; ++g) {
                    int h = (n - 2) * 8 + g;
                    rows16[h] = (int64_t)(mixedh % (uint64_t)VOC[h]) + OFF[h];
                }
            }
            const q4gguf::Tensor* tt = T("per_layer_token_embd.weight");
            const uint8_t* tbl = (const uint8_t*)shard_base[tt->shard] + tt->file_off;
            const size_t rowb = (size_t)(tt->dims[0] / 32) * 18;
            float* pe = ple_emb.as<float>();
            for (int h = 0; h < 16; ++h) iq4nl_row(tbl + (size_t)rows16[h] * rowb, pe + h * 128, 128);
            if (std::getenv("Q4RUN_TRACE")) {
                std::fprintf(stderr, "trace ple rows:");
                for (int h = 0; h < 16; ++h) std::fprintf(stderr, " %lld", (long long)rows16[h]);
                std::fprintf(stderr, "\ntrace ple emb[0..3]=%g %g %g %g emb128=%g\n", pe[0], pe[1], pe[2], pe[3], pe[128]);
            }
                        }  // leg163 non-graph PLE host decode
            gemv(DW("blk.1.ple_key.weight"), ple_emb, ple_key, 30, 2048, HID);
            gemv(DW("blk.1.ple_value.weight"), ple_emb, ple_val, 30, 2048, NE);
            auto gn = [&](const vk::Buffer& X, const std::string& wname, const vk::Buffer& Y) {
                vk::Dispatch d; d.p = &pipe["hc_norm_gamma"];
                d.args = {vk::Arg::B(X), vk::Arg::B(DW(wname)), vk::Arg::B(Y), vk::Arg::V(NE), vk::Arg::V(EPS), vk::Arg::V(HC * NE)};
                d.grid[0] = HC; d.tg[0] = 256; run1(d);
            };
            gn(ple_key, "blk.1.ple_norm_key.weight", ple_kn);
            gn(streams, "blk.1.ple_norm_query.weight", ple_qn);
            {   vk::Dispatch d; d.p = &pipe["ple_gate"];
                d.args = {vk::Arg::B(ple_kn), vk::Arg::B(ple_qn), vk::Arg::B(ple_gate4), vk::Arg::V(NE), vk::Arg::V(HC)};
                d.grid[0] = HC; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["ple_bcast"];
                d.args = {vk::Arg::B(ple_val), vk::Arg::B(ple_gate4), vk::Arg::B(ple_gated), vk::Arg::V(NE), vk::Arg::V(HC)};
                d.grid[0] = (HID + 255) / 256; d.tg[0] = 256; run1(d); }
            gn(ple_gated, "blk.1.ple_norm_conv.weight", ple_nrm);
            {   vk::Dispatch d; d.p = &pipe["ple_conv"];
                d.args = {vk::Arg::B(ple_nrm), vk::Arg::B(ple_hist), vk::Arg::B(DW("blk.1.ple_conv1d.weight")),
                          vk::Arg::B(ple_gated), vk::Arg::B(streams), vk::Arg::V(HID), vk::Arg::V(4u),
                          vk::Arg::V(3u), vk::Arg::V(9u)};
                d.grid[0] = (HID + 255) / 256; d.tg[0] = 256; run1(d); }
            if (graph_mode) {  // leg163: slot shift on GPU, after ple_conv in tape order. ASCENDING slot order replicates memmove (each read of slot s+1 precedes any write to it); descending cascades values down all slots in one shift.
                for (uint32_t sl = 1; sl <= 8; ++sl) {
                    vk::Dispatch d; d.p = &pipe["ple_shift"];
                    d.args = {vk::Arg::B(ple_hist), vk::Arg::B(ple_nrm), vk::Arg::V(HID), vk::Arg::V(sl), vk::Arg::V(0u)};
                    d.grid[0] = (HID + 255) / 256; d.tg[0] = 256; run1(d);
                }
                vk::Dispatch d; d.p = &pipe["ple_shift"];
                d.args = {vk::Arg::B(ple_hist), vk::Arg::B(ple_nrm), vk::Arg::V(HID), vk::Arg::V(0u), vk::Arg::V(1u)};
                d.grid[0] = (HID + 255) / 256; d.tg[0] = 256; run1(d);
            } else {
            flushsync();  // ple_conv (in tape) reads ple_hist; host shifts it below
            float* hist = ple_hist.as<float>();
            std::memmove(hist, hist + HID, 8 * HID * 4);
            std::memcpy(hist + 8 * HID, ple_nrm.as<float>(), HID * 4);
            }  // leg163 non-graph
            if (std::getenv("Q4RUN_TRACE")) {
                const float* st2 = streams.as<float>();
                const float* g4 = ple_gate4.as<float>();
                std::fprintf(stderr, "trace ple out streams[0..3]=%g %g %g %g gate=%g %g %g %g key0=%g val0=%g\n",
                             st2[0], st2[1], st2[2], st2[3], g4[0], g4[1], g4[2], g4[3],
                             ple_key.as<float>()[0], ple_val.as<float>()[0]);
                if (const char* dp = std::getenv("Q4RUN_DUMP_PLE")) {
                    FILE* f = std::fopen(dp, "wb");
                    if (f) { std::fwrite(st2, 4, HID, f); std::fclose(f); }
                    char buf2[640]; std::snprintf(buf2, sizeof buf2, "%s.key", dp);
                    f = std::fopen(buf2, "wb");
                    if (f) { std::fwrite(ple_key.as<float>(), 4, HID, f); std::fclose(f); }
                    std::snprintf(buf2, sizeof buf2, "%s.val", dp);
                    f = std::fopen(buf2, "wb");
                    if (f) { std::fwrite(ple_val.as<float>(), 4, NE, f); std::fclose(f); }
                    std::snprintf(buf2, sizeof buf2, "%s.emb", dp);
                    f = std::fopen(buf2, "wb");
                    if (f) { std::fwrite(ple_emb.as<float>(), 4, NE, f); std::fclose(f); }
                }
            }
        }

        // ---- attn half ----
        hc_mix(blk(il, "hc_attn_norm.weight"), blk(il, "hc_attn_down_inject.weight"), blk(il, "hc_attn_up.weight"), false);
        if (!is_attn) {
            const q4gguf::Tensor* tq = T(blk(il, "attn_qkv_gate.weight"));
            const q4gguf::Tensor* tb = T(blk(il, "ssm_beta_alpha.weight"));
            const q4gguf::Tensor* to = T(blk(il, "ssm_out.weight"));
            // leg210: the whole GDN dense trunk as one persistent dispatch. Sound
            // only while every workgroup is resident (Vulkan gives no forward
            // progress between workgroups, KhronosGroup/Vulkan-Docs#2233), which
            // persist_bar_test gates; Q4MK_OFF restores the per-stage path.
            // The megakernel carries the weight-free tail only (conv, state
            // shift, q/k L2, delta-rule step, grouped RMSNorm+gate); the three
            // projections keep their own dequant kernels, so this path is
            // dtype-agnostic.
            // Measured at LEG210: bit-identical output (mk_gdn_test) and correct
            // logits, but 33.4 tok/s against 34.6 for the five-dispatch path -
            // the grid barriers plus a 240-workgroup grid that idles through the
            // head-wide stages cost more than the four dispatch boundaries it
            // removes. Opt-in only (Q4MK_ON=1) as the fusion harness.
            const bool mk = std::getenv("Q4MK_ON") != nullptr;
            if (mk) {
                static const uint32_t mkn = std::getenv("Q4MK_NWG") ? (uint32_t)std::atoi(std::getenv("Q4MK_NWG")) : 80u;
                gemv_d(DWd(blk(il, "attn_qkv_gate.weight"), tq->type), mixed, qkvz, tq->type, NE, CONVD + VD);
                gemv_d(DWd(blk(il, "ssm_beta_alpha.weight"), tb->type), mixed, ba, tb->type, NE, 2 * NVH);
                vk::Dispatch d; d.p = &pipe["mk_gdn"];
                d.args = {vk::Arg::B(qkvz), vk::Arg::B(ba),
                          vk::Arg::B(DW(blk(il, "ssm_conv1d.weight"))), vk::Arg::B(conv_state[il]),
                          vk::Arg::B(qkv), vk::Arg::B(zbuf),
                          vk::Arg::B(DW(blk(il, "ssm_a"))), vk::Arg::B(DW(blk(il, "ssm_dt.bias"))),
                          vk::Arg::B(delta_state[il]), vk::Arg::B(ybuf), vk::Arg::B(yout),
                          vk::Arg::B(DW(blk(il, "ssm_norm.weight"))), vk::Arg::B(mk_bar),
                          vk::Arg::V(CONVD), vk::Arg::V(VD), vk::Arg::V(4u), vk::Arg::V(KEYD),
                          vk::Arg::V(DK), vk::Arg::V(DV), vk::Arg::V(NVH), vk::Arg::V(NKH),
                          vk::Arg::V(NE), vk::Arg::V(mkn), vk::Arg::V(CONVD + VD), vk::Arg::V(2 * NVH),
                          vk::Arg::V(NE), vk::Arg::V(VD),
                          vk::Arg::V(QSCALE), vk::Arg::V(EPS), vk::Arg::V(CONVD), vk::Arg::V(0x1Fu)};
                d.grid[0] = mkn; d.grid[1] = 1; d.grid[2] = 1; d.tg[0] = 128; run1(d);
                gemv_d(DWd(blk(il, "ssm_out.weight"), to->type), ybuf, block, to->type, VD, NE);
            } else {
            // leg213: the two GDN projections read the SAME activation and write disjoint outputs, so
            // one queue-driven dispatch (q4k_mv_q) replaces two grid dispatches with a barrier between
            // them. q4k_q_test: 4 dispatches 0.060 ms vs 1 dispatch 0.016 ms, bit-identical, across 2
            // weight buffers and 2 output buffers (Q4QFUSE=1; default path untouched).
            bool qfused = false;
            if (std::getenv("Q4QFUSE_DBG")) {
                static bool q_dbg = false;
                if (!q_dbg) { std::fprintf(stderr, "q4fuse dbg: layer %u qkv_gate type=%u beta_alpha type=%u ssm_out type=%u\n", il, tq->type, tb->type, to->type); q_dbg = true; }
            }
            const bool qt_ok = (tq->type == 12u || tq->type == 8u) && (tb->type == 12u || tb->type == 8u);  // q4k or q8_0 units
            if (std::getenv("Q4QFUSE") && qt_ok) {
                static vk::Buffer qU, qD, qC, qCtl;
                if (!qU.handle) { qU = ctx.alloc(8192); qD = ctx.alloc(512); qC = ctx.alloc(64); qCtl = ctx.alloc(16); }
                const uint32_t nbq = NE / 256u;
                const uint32_t r0 = CONVD + VD, r1 = 2u * NVH, nq0 = (r0 + 15u) / 16u, nq1 = (r1 + 15u) / 16u;
                uint32_t* un = qU.as<uint32_t>();
                for (uint32_t i = 0; i < nq0; ++i) { un[2 * i] = 0u; un[2 * i + 1] = i * 16u; }
                for (uint32_t i = 0; i < nq1; ++i) { un[2 * (nq0 + i)] = 1u; un[2 * (nq0 + i) + 1] = i * 16u; }
                uint32_t* de = qD.as<uint32_t>();
                // stride 7: {w_buf, w_off, y_buf, y_off, rows, nb, code}
                de[0] = 0u; de[1] = 0u; de[2] = 0u; de[3] = 0u; de[4] = r0; de[5] = NE / 256u; de[6] = tq->type;
                de[7] = 1u; de[8] = 0u; de[9] = 1u; de[10] = 0u; de[11] = r1; de[12] = NE / 32u; de[13] = tb->type;
                // nb is per-type: Q4_K has 256-weight superblocks, Q8_0 has 32-weight blocks
                uint32_t* cc = qC.as<uint32_t>();
                cc[0] = 0u; cc[1] = 0u; cc[2] = 0u; cc[3] = 0u;
                // run1() only pushes onto the tape, and Arg holds POINTERS to the buffer objects, so
                // these arrays must outlive the layer loop (a local array here segfaulted the host).
                static vk::Buffer wbs_st[64][2], ybs_st[64][2];
                vk::Buffer* wbs = wbs_st[il & 63u];
                vk::Buffer* ybs = ybs_st[il & 63u];
                wbs[0] = DWd(blk(il, "attn_qkv_gate.weight"), tq->type);
                wbs[1] = DWd(blk(il, "ssm_beta_alpha.weight"), tb->type);
                ybs[0] = qkvz; ybs[1] = ba;
                auto Bb = [](vk::Buffer& b, int bind) { vk::Arg a = vk::Arg::B(b); a.bind = bind; return a; };
                vk::Dispatch dq; dq.p = &pipe["q4k_mv_q"];
                dq.args = {Bb(wbs[0], 0), Bb(mixed, 1), Bb(qkvz, 2), Bb(qU, 3), Bb(qD, 4), Bb(qC, 5),
                           vk::Arg::BArr(ybs, 2, 6), Bb(qCtl, 7), vk::Arg::BArr(wbs, 2, 8),
                           vk::Arg::V(nq0 + nq1), vk::Arg::V(nq0 + nq1), vk::Arg::V(0u), vk::Arg::V(0u)};
                // Grid = number of units: one block per 16-row chunk, exactly the parallelism the two
                // grid dispatches had, but in ONE dispatch so the small matrix overlaps the big one.
                // Safe with no co-residency: nothing in this kernel waits on another workgroup.
                dq.grid[0] = nq0 + nq1; dq.tg[0] = 256; run1(dq);
                qfused = true;
                static bool q_warned = false;
                if (!q_warned) { std::fprintf(stderr, "q4fuse: engaged (layer %u, types %u/%u, units %u)\n", il, tq->type, tb->type, nq0 + nq1); q_warned = true; }
            }
            if (!qfused)
                gemv_d(DWd(blk(il, "attn_qkv_gate.weight"), tq->type), mixed, qkvz, tq->type, NE, CONVD + VD);
            {   vk::Dispatch d; d.p = &pipe["gdn_prep_conv"];
                d.args = {vk::Arg::B(qkvz), vk::Arg::B(DW(blk(il, "ssm_conv1d.weight"))), vk::Arg::B(conv_state[il]),
                          vk::Arg::B(qkv), vk::Arg::B(zbuf), vk::Arg::V(CONVD), vk::Arg::V(VD), vk::Arg::V(4u)};
                d.grid[0] = (CONVD + VD + 255) / 256; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["gdn_prep_shift"];
                d.args = {vk::Arg::B(qkvz), vk::Arg::B(conv_state[il]), vk::Arg::V(CONVD), vk::Arg::V(4u), vk::Arg::V(1u), vk::Arg::V(CONVD + VD)};
                d.grid[0] = (CONVD + 255) / 256; d.tg[0] = 256; run1(d); }
            if (!qfused)
                gemv_d(DWd(blk(il, "ssm_beta_alpha.weight"), tb->type), mixed, ba, tb->type, NE, 2 * NVH);
            {   vk::Dispatch d; d.p = &pipe["gdn_prep_l2"];
                d.args = {vk::Arg::B(qkv), vk::Arg::V(KEYD), vk::Arg::V(DK), vk::Arg::V(EPS), vk::Arg::V(CONVD)};
                d.grid[0] = NKH; d.grid[1] = 2; d.tg[0] = DK; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["gdn_step"];
                d.args = {vk::Arg::B(qkv), vk::Arg::B(qkv), vk::Arg::B(qkv),
                          vk::Arg::B(zbuf), vk::Arg::B(ba), vk::Arg::B(ba),
                          vk::Arg::B(DW(blk(il, "ssm_a"))), vk::Arg::B(DW(blk(il, "ssm_dt.bias"))),
                          vk::Arg::B(delta_state[il]), vk::Arg::B(ybuf), vk::Arg::B(yout),
                          vk::Arg::V(NVH), vk::Arg::V(NKH), vk::Arg::V(DK), vk::Arg::V(DV), vk::Arg::V(QSCALE),
                          vk::Arg::V(1u), vk::Arg::V(CONVD), vk::Arg::V(2 * NVH)};
                d.grid[0] = NVH; d.tg[0] = DV; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["gdn_norm_gate"];
                d.args = {vk::Arg::B(ybuf), vk::Arg::B(zbuf), vk::Arg::B(DW(blk(il, "ssm_norm.weight"))),
                          vk::Arg::V(NVH), vk::Arg::V(DV), vk::Arg::V(EPS)};
                d.grid[0] = NVH; d.tg[0] = DV; run1(d); }
            gemv_d(DWd(blk(il, "ssm_out.weight"), to->type), ybuf, block, to->type, VD, NE);
            }  // leg210: end of per-stage GDN fallback
            if (il == 0 && std::getenv("Q4RUN_TRACE")) {
                flushsync();
                const float* bl = block.as<float>(); const float* yy = ybuf.as<float>();
                std::fprintf(stderr, "trace L0 gdn qkvz0=%g y0=%g block0=%g %g %g %g\n",
                             qkvz.as<float>()[0], yy[0], bl[0], bl[1], bl[2], bl[3]);
            }
        } else {
            const q4gguf::Tensor* tq = T(blk(il, "attn_q.weight"));
            gemv_d(DWd(blk(il, "attn_q.weight"), tq->type), mixed, qg, tq->type, NE, NH * 2 * HD);
            {   vk::Dispatch d; d.p = &pipe["qsa_split"];
                d.args = {vk::Arg::B(qg), vk::Arg::B(qq), vk::Arg::B(gtbuf), vk::Arg::V(NH), vk::Arg::V(HD)};
                d.grid[0] = (NH * HD + 255) / 256; d.tg[0] = 256; run1(d); }
            auto rope = [&](const char* wname, const vk::Buffer& V, uint32_t heads) {
                vk::Dispatch d;
                if (graph_mode) {  // leg163: pos from SSBO
                    d.p = &pipe["qsa_rope_norm_g"];
                    d.args = {vk::Arg::B(V), vk::Arg::B(DW(blk(il, wname))), vk::Arg::V(heads), vk::Arg::V(HD),
                              vk::Arg::V(ROPE_DIM), vk::Arg::V(ROPE_BASE), vk::Arg::V(EPS), vk::Arg::B(pos_buf)};
                } else {
                    d.p = &pipe["qsa_rope_norm"];
                    d.args = {vk::Arg::B(V), vk::Arg::B(DW(blk(il, wname))), vk::Arg::V(heads), vk::Arg::V(HD),
                              vk::Arg::V(ROPE_DIM), vk::Arg::V(pos), vk::Arg::V(ROPE_BASE), vk::Arg::V(EPS)};
                }
                d.grid[0] = heads; d.tg[0] = 256; run1(d);
            };
            rope("attn_q_norm.weight", qq, NH);
            const q4gguf::Tensor* tk = T(blk(il, "attn_k.weight"));
            gemv_d(DWd(blk(il, "attn_k.weight"), tk->type), mixed, kbuf, tk->type, NE, NKV * HD);
            rope("attn_k_norm.weight", kbuf, NKV);
            const q4gguf::Tensor* tv = T(blk(il, "attn_v.weight"));
            gemv_d(DWd(blk(il, "attn_v.weight"), tv->type), mixed, vbuf, tv->type, NE, NKV * HD);
            {   vk::Dispatch d; d.p = &pipe[graph_mode ? "kv_store_g" : "kv_store"];
                d.args = {vk::Arg::B(kbuf), vk::Arg::B(vbuf), vk::Arg::B(kcache[il]), vk::Arg::B(vcache[il]),
                          vk::Arg::V(NKV), vk::Arg::V(HD)};
                if (graph_mode) d.args.push_back(vk::Arg::B(pos_buf)); else d.args.push_back(vk::Arg::V(pos));
                d.grid[0] = (NKV * HD + 255) / 256; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe[graph_mode ? "qsa_attn_g" : "qsa_attn"];
                d.args = {vk::Arg::B(qq), vk::Arg::B(gtbuf), vk::Arg::B(kcache[il]), vk::Arg::B(vcache[il]),
                          vk::Arg::B(attnout), vk::Arg::V(NH), vk::Arg::V(NKV), vk::Arg::V(HD)};
                if (graph_mode) { d.args.push_back(vk::Arg::V(1.0f / 16.0f)); d.args.push_back(vk::Arg::B(pos_buf)); }
                else { d.args.push_back(vk::Arg::V(pos)); d.args.push_back(vk::Arg::V(1.0f / 16.0f)); }
                d.grid[0] = NH; d.tg[0] = 256; run1(d); }
            const q4gguf::Tensor* to = T(blk(il, "attn_output.weight"));
            gemv_d(DWd(blk(il, "attn_output.weight"), to->type), attnout, block, to->type, NH * HD, NE);
        }
        {   vk::Dispatch d; d.p = &pipe["hc_combine"];
            d.args = {vk::Arg::B(streams), vk::Arg::B(block), vk::Arg::B(inject), vk::Arg::V(NE), vk::Arg::V(HC), vk::Arg::V(HC * NE)};
            d.grid[0] = (HID + 255) / 256; d.tg[0] = 256; run1(d); }

        // ---- ffn half ----
        hc_mix(blk(il, "hc_ffn_norm.weight"), blk(il, "hc_ffn_down_inject.weight"), blk(il, "hc_ffn_up.weight"), false);
        const q4gguf::Tensor* tr = T(blk(il, "ffn_gate_inp.weight"));
        uint32_t gty; const vk::Buffer& gw = W8(blk(il, "ffn_gate_inp.weight"), gty, tr->type);
        gemv(gw, mixed, logits, gty, NE, NEXP);
        {   vk::Dispatch d; d.p = &pipe["moe_route"];
            d.args = {vk::Arg::B(logits), vk::Arg::B(idxbuf), vk::Arg::B(wselbuf), vk::Arg::V(NEXP), vk::Arg::V(KUSE)};
            d.grid[0] = 1; d.tg[0] = 256; run1(d); }
        // leg134 Slice B: async device routing (Q4ROUTE_ASYNC). seg1 =
        // [ffn tape..., moe_route, route_slots], seg2 = GU_full (miss slots
        // clamped to 0, garbage overwritten by missGU/missDN in seg3).
        // Host waits ONLY seg1's fence to read idx + stage misses while
        // GU_full executes - no full drain between route and experts.
        const bool async_route = !arena_on && !arena_hybrid && slot_table.handle && std::getenv("Q4ROUTE_ASYNC") &&
            T(blk(il, "ffn_gate_exps.weight"))->type == 16 && T(blk(il, "ffn_up_exps.weight"))->type == 16;
        if (async_route) {
            cur_seg = "expert";
            {   vk::Dispatch d; d.p = &pipe["route_slots"];
                d.args = {vk::Arg::B(idxbuf), vk::Arg::B(slot_table), vk::Arg::B(gpu_slotidx), vk::Arg::B(gpu_yofftab),
                          vk::Arg::V((uint32_t)il), vk::Arg::V(FF), vk::Arg::V(KUSE), vk::Arg::V(NEXP)};
                d.grid[0] = 1; d.tg[0] = 32; run1(d); }
            flush();  // seg1
            gemv_x(pool_g, mixed, eg, 16, NE, FF, KUSE, (uint32_t)pool_ebg, 0, 0, 0, &gpu_slotidx, &gpu_yofftab);
            gemv_x(pool_u, mixed, eu, 16, NE, FF, KUSE, (uint32_t)pool_ebu, 0, 0, 0, &gpu_slotidx, &gpu_yofftab);
            flush();  // seg2 = GU_full
            if (pending.size() >= 2) {
                size_t seg1 = pending.size() - 2;
                (void)ctx.wait(pending[seg1].r);
                pending.erase(pending.begin(), pending.begin() + (ptrdiff_t)seg1 + 1);
            } else flushsync();
        } else if (!arena_on) flushsync();  // leg135 arena: no host read needed - tape flows through GU/DN
        const auto route_t0 = std::chrono::steady_clock::now();  // GPU queue drained here: host window below is pure bubble
        cur_seg = "expert";
        {   vk::Dispatch d; d.p = &pipe["fill_zero"];  // leg84: GPU zero (host BAR memset was 33us/layer)
            d.args = {vk::Arg::B(block), vk::Arg::V(NE / 4)};
            d.grid[0] = (NE / 4 + 255) / 256; d.tg[0] = 256; run1(d); }
        uint32_t eidx_buf[KUSE];
        if (!arena_on) std::memcpy(eidx_buf, idxbuf.ptr, KUSE * 4);  // leg84: one wide BAR read vs 8 scalar loads (leg135: arena reads idx on-device)
        const uint32_t* eidx = eidx_buf;
        {
            const bool prof = std::getenv("Q4RUN_PROFILE") != nullptr;
            const q4gguf::Tensor* tg_all = T(blk(il, "ffn_gate_exps.weight"));
            const q4gguf::Tensor* tu_all = T(blk(il, "ffn_up_exps.weight"));
            const q4gguf::Tensor* td_all = T(blk(il, "ffn_down_exps.weight"));
            const size_t ebg = (size_t)tg_all->nbytes / NEXP, ebu = (size_t)tu_all->nbytes / NEXP,
                         ebd = (size_t)td_all->nbytes / NEXP;
            const bool gpu_route = slot_table.handle && tg_all->type == 16 && tu_all->type == 16;  // leg134 Slice A (Q4ROUTE_GPU)
            uint32_t nmiss_live = 0;  // leg134 Slice B: pool-block miss count for DN subset
            uint32_t ncold_live = 0;  // leg136: cold count for arena DN subset
            auto t0 = std::chrono::steady_clock::now();
            uint32_t slots[KUSE];
            if (!arena_on) {   // Resident pool (only expert path). Hit GEMVs are recorded and
                // submitted FIRST (leg33) so the GPU runs them while miss slots
                // are memcpy-staged; miss GEMVs follow in the same tape order
                // before silu_mul. Eviction skips this layer's picks (a hit
                // slot may have a recorded-but-not-run GEMV in the tape).
                uint32_t keys[KUSE];
                for (uint32_t s = 0; s < KUSE; ++s) keys[s] = (uint32_t)il * NEXP + eidx[s] % NEXP;
                if (!hot_cnt.empty()) for (uint32_t s_ = 0; s_ < KUSE; ++s_) if (keys[s_] < hot_cnt.size()) ++hot_cnt[keys[s_]];   // leg234 self-calibration
                if (const char* hd = std::getenv("Q4HOTDUMP")) {   // leg232: is expert usage skewed enough to preload?
                    static std::FILE* hf = std::fopen(hd, "a");
                    if (hf) for (uint32_t s = 0; s < KUSE; ++s) std::fprintf(hf, "%u\n", keys[s]);
                }
                const bool deferred = pool_cap >= 2 * KUSE;
                uint32_t miss_s[KUSE], miss_e[KUSE]; uint32_t nmiss = 0;
                auto record_gu = [&](uint32_t s, uint32_t slot) {
                    gemv(pool_g, mixed, eg, tg_all->type, NE, FF, 1.0f, (size_t)slot * pool_ebg, 0, (size_t)s * FF * 4);
                    gemv(pool_u, mixed, eu, tu_all->type, NE, FF, 1.0f, (size_t)slot * pool_ebu, 0, (size_t)s * FF * 4);
                };
                // Leg87: batched gate/up for hit/miss subsets (one IDX+YOFF gemv_x
                // per kind instead of 2 dispatches/slot). Falls back to singles
                // unless gate/up types are IQ2XXS/IQ2XS (YOFF-capable kernels).
                const bool gu_batch = (tg_all->type == 16 && tu_all->type == 16);  // IQ2XXS gate+up in this model
                uint32_t hit_s[KUSE]; uint32_t nhit = 0;
                static const bool skip_stage = std::getenv("Q4SKIPSTAGE") != nullptr;  // leg153 probe: timing-only, results WRONG by design
                uint32_t cold_s[KUSE]; uint32_t cold_e[KUSE]; uint32_t ncold = 0;  // leg136 hybrid cold picks
                auto batch_gu = [&](const uint32_t* ss, uint32_t n, vk::Buffer& stab, vk::Buffer& ytab) {
                    if (!n) return;
                    uint32_t* sp = stab.as<uint32_t>(); uint32_t* yp = ytab.as<uint32_t>();
                    for (uint32_t i = 0; i < n; ++i) { sp[i] = slots[ss[i]]; yp[i] = ss[i] * FF; }
                    if (gu_fused && tg_all->type == 16 && tu_all->type == 16)  // leg170 fused gate+up
                        gu_fused_x(pool_g, pool_u, mixed, eg, eu, NE, FF, n, (uint32_t)pool_ebg, &stab, &ytab);
                    else {
                        gemv_x(pool_g, mixed, eg, tg_all->type, NE, FF, n, (uint32_t)pool_ebg, 0, 0, 0, &stab, &ytab);
                        gemv_x(pool_u, mixed, eu, tu_all->type, NE, FF, n, (uint32_t)pool_ebu, 0, 0, 0, &stab, &ytab);
                    }
                };
                for (uint32_t s = 0; s < KUSE; ++s) {
                    const uint32_t e = eidx[s] % NEXP;
                    const uint32_t key = keys[s];
                    auto it = pool_map.find(key);
                    if (it != pool_map.end()) {
                        ++pool_hits;
                        slots[s] = it->second.first;
                        pool_lru.erase(it->second.second);
                        it->second.second = pool_lru.insert(pool_lru.begin(), key);
                        if (gu_batch) hit_s[nhit++] = s;  // batched after loop (leg87)
                        else record_gu(s, slots[s]);
                    } else if (arena_hybrid && gu_batch && td_all->type != 22 && arena_cnt[il][e] < arena_admit) {  // leg140: admit on Nth sight (env Q4ARENA_ADMIT, default 1 = cold iff cnt==0)
                        // leg136 cold pick: served from zero-copy arena, no slot/stage.
                        // 2nd sight admits to VRAM tier via the normal path below.
                        ++pool_miss;
                        arena_cnt[il][e] += 1;
                        slots[s] = 0;  // safe dummy row; arena subset overwrites
                        cold_s[ncold] = s; cold_e[ncold] = e; ++ncold;
                    } else {
                        ++pool_miss;
                        uint32_t slot;
                        if (pool_map.size() >= pool_cap) {
                            auto itr = pool_lru.end();
                            uint32_t victim;
                            do { --itr; victim = *itr; } while (itr != pool_lru.begin() &&
                                std::find(keys, keys + KUSE, victim) != keys + KUSE);
                            slot = pool_map[victim].first;
                            pool_lru.erase(itr);
                            pool_map.erase(victim);
                            if (slot_table.handle) slot_table.as<int32_t>()[victim] = -1;  // leg134
                        } else {
                            slot = (uint32_t)pool_map.size();
                        }
                        slots[s] = slot;
                        pool_map[key] = {slot, pool_lru.insert(pool_lru.begin(), key)};
                        if (slot_table.handle) slot_table.as<int32_t>()[key] = (int32_t)slot;  // leg134
                        if (deferred) {
                            miss_s[nmiss] = s; miss_e[nmiss] = e; ++nmiss;
                        } else {  // tiny pool: stage now, in-order (old behavior)
                            if (!pool_mapped) {
                                ctx.transfer({
                                    vk::Context::write(pool_g, (size_t)slot * pool_ebg,
                                        (const uint8_t*)shard_base[tg_all->shard] + tg_all->file_off + (size_t)e * ebg, ebg),
                                    vk::Context::write(pool_u, (size_t)slot * pool_ebu,
                                        (const uint8_t*)shard_base[tu_all->shard] + tu_all->file_off + (size_t)e * ebu, ebu),
                                    vk::Context::write(pool_dn, (size_t)slot * pool_ebd,
                                        (const uint8_t*)shard_base[td_all->shard] + td_all->file_off + (size_t)e * ebd, ebd)});
                            } else {
                            if (!skip_stage) std::memcpy((uint8_t*)pool_g.ptr + (size_t)slot * pool_ebg,
                                        (const uint8_t*)shard_base[tg_all->shard] + tg_all->file_off + (size_t)e * ebg, ebg);
                            if (!skip_stage) std::memcpy((uint8_t*)pool_u.ptr + (size_t)slot * pool_ebu,
                                        (const uint8_t*)shard_base[tu_all->shard] + tu_all->file_off + (size_t)e * ebu, ebu);
                            if (!skip_stage) std::memcpy((uint8_t*)pool_dn.ptr + (size_t)slot * pool_ebd,
                                        (const uint8_t*)shard_base[td_all->shard] + td_all->file_off + (size_t)e * ebd, ebd);
                            }
                            record_gu(s, slot);
                        }
                    }
                }
                if (prof) prof_route_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - route_t0).count();
                if (gu_batch && !gpu_route) batch_gu(hit_s, nhit, slotidx2, yofftab2);  // own tables: miss writes below can't race (leg87)
                if (arena_hybrid && ncold) {  // leg136: cold GU read straight from arena (expert-id tables, no staging)
                    uint32_t* sp = cold_stab.as<uint32_t>(); uint32_t* yp = cold_ytab.as<uint32_t>();
                    uint32_t* yd = cold_ytab_dn.as<uint32_t>();
                    uint32_t* pt = cold_ptab.as<uint32_t>();
                    for (uint32_t i = 0; i < ncold; ++i) { sp[i] = cold_e[i]; yp[i] = cold_s[i] * FF; yd[i] = cold_s[i] * NE; pt[i] = cold_s[i]; }
                    if (gu_fused && tg_all->type == 16 && tu_all->type == 16 && ebg == ebu)  // leg170
                        gu_fused_x(arena_g[il], arena_u[il], mixed, eg, eu, NE, FF, ncold, (uint32_t)ebg, &cold_stab, &cold_ytab);
                    else {
                        gemv_x(arena_g[il], mixed, eg, tg_all->type, NE, FF, ncold, (uint32_t)ebg, 0, 0, 0, &cold_stab, &cold_ytab);
                        gemv_x(arena_u[il], mixed, eu, tu_all->type, NE, FF, ncold, (uint32_t)ebu, 0, 0, 0, &cold_stab, &cold_ytab);
                    }
                }
                // leg134 Slice A: GPU-routed path replaces hit+miss batches with
                // route_slots-resolved full-KUSE grouped GU, recorded after the
                // miss-staging block below (slot_table complete by then).
                if (nmiss) {
                    flush();  // hit GEMVs executing on GPU during miss staging below
                    static const bool dma_stage = std::getenv("Q4STAGE_DMA") != nullptr;
                    static const bool stage_split = std::getenv("Q4NO_SPLIT") == nullptr;  // leg143: default on (Q4NO_SPLIT opts out) +1.3% interleaved
                    bool split_done = false;
                    if (dma_stage && !pool_mapped) {
                        // leg128: pinned/staged DMA instead of BAR memcpy into the
                        // host-visible pool (measured ~2.7 GB/s). One async transfer
                        // for all misses; host polls the xfer event (DMA overlaps
                        // the hit GEMVs already submitted above).
                        std::vector<vk::Context::Transfer> ops;
                        ops.reserve((size_t)nmiss * 3);
                        for (uint32_t m = 0; m < nmiss; ++m) {
                            const uint32_t slot = slots[miss_s[m]], e = miss_e[m];
                            ops.push_back(vk::Context::write(pool_g, (size_t)slot * pool_ebg,
                                (const uint8_t*)shard_base[tg_all->shard] + tg_all->file_off + (size_t)e * ebg, ebg));
                            ops.push_back(vk::Context::write(pool_u, (size_t)slot * pool_ebu,
                                (const uint8_t*)shard_base[tu_all->shard] + tu_all->file_off + (size_t)e * ebu, ebu));
                            ops.push_back(vk::Context::write(pool_dn, (size_t)slot * pool_ebd,
                                (const uint8_t*)shard_base[td_all->shard] + td_all->file_off + (size_t)e * ebd, ebd));
                        }
                        // leg133 (Strata pattern): DMA on the transfer queue +
                        // GPU-side event wait baked into the miss tape CB
                        // (set_pre_wait) - host never polls; DMA overlaps the
                        // hit GEMVs. Slot rotates per layer (reuse fence-waits
                        // inside transfer_async_slot).
                        void* xev = ctx.transfer_async_slot(ops, (int)(il & 7u));
                        if (xev) ctx.set_pre_wait(xev);
                    } else if (stage_split) {
                        // leg143: stage GU only, record missGU, THEN stage DN (host memcpy
                        // overlaps GPU missGU+silu instead of preceding them)
                        for (uint32_t m = 0; m < nmiss; ++m) {
                            const uint32_t slot = slots[miss_s[m]], e = miss_e[m];
                            if (!skip_stage) std::memcpy((uint8_t*)pool_g.ptr + (size_t)slot * pool_ebg,
                                        (const uint8_t*)shard_base[tg_all->shard] + tg_all->file_off + (size_t)e * ebg, ebg);
                            if (!skip_stage) std::memcpy((uint8_t*)pool_u.ptr + (size_t)slot * pool_ebu,
                                        (const uint8_t*)shard_base[tu_all->shard] + tu_all->file_off + (size_t)e * ebu, ebu);
                        }
                        if (gu_batch && !gpu_route) batch_gu(miss_s, nmiss, slotidx, yofftab);
                        else if (!gpu_route) for (uint32_t m = 0; m < nmiss; ++m) record_gu(miss_s[m], slots[miss_s[m]]);
                        split_done = true;
                        for (uint32_t m = 0; m < nmiss; ++m) {
                            const uint32_t slot = slots[miss_s[m]], e = miss_e[m];
                            if (!skip_stage) std::memcpy((uint8_t*)pool_dn.ptr + (size_t)slot * pool_ebd,
                                        (const uint8_t*)shard_base[td_all->shard] + td_all->file_off + (size_t)e * ebd, ebd);
                        }
                    } else for (uint32_t m = 0; m < nmiss; ++m) {
                        const uint32_t slot = slots[miss_s[m]], e = miss_e[m];
                        if (!skip_stage) std::memcpy((uint8_t*)pool_g.ptr + (size_t)slot * pool_ebg,
                                    (const uint8_t*)shard_base[tg_all->shard] + tg_all->file_off + (size_t)e * ebg, ebg);
                        if (!skip_stage) std::memcpy((uint8_t*)pool_u.ptr + (size_t)slot * pool_ebu,
                                    (const uint8_t*)shard_base[tu_all->shard] + tu_all->file_off + (size_t)e * ebu, ebu);
                        if (!skip_stage) std::memcpy((uint8_t*)pool_dn.ptr + (size_t)slot * pool_ebd,
                                    (const uint8_t*)shard_base[td_all->shard] + td_all->file_off + (size_t)e * ebd, ebd);
                    }
                    if (!split_done) {
                        if (gu_batch && !gpu_route) batch_gu(miss_s, nmiss, slotidx, yofftab);
                        else if (!gpu_route) for (uint32_t m = 0; m < nmiss; ++m) record_gu(miss_s[m], slots[miss_s[m]]);
                    }
                }
                if (gpu_route && !async_route) {  // leg134 Slice A: device-resolved full-KUSE grouped GU
                    vk::Dispatch d; d.p = &pipe["route_slots"];
                    d.args = {vk::Arg::B(idxbuf), vk::Arg::B(slot_table), vk::Arg::B(gpu_slotidx), vk::Arg::B(gpu_yofftab),
                              vk::Arg::V((uint32_t)il), vk::Arg::V(FF), vk::Arg::V(KUSE), vk::Arg::V(NEXP)};
                    d.grid[0] = 1; d.tg[0] = 32; run1(d);
                    gemv_x(pool_g, mixed, eg, tg_all->type, NE, FF, KUSE, (uint32_t)pool_ebg, 0, 0, 0, &gpu_slotidx, &gpu_yofftab);
                    gemv_x(pool_u, mixed, eu, tu_all->type, NE, FF, KUSE, (uint32_t)pool_ebu, 0, 0, 0, &gpu_slotidx, &gpu_yofftab);
                }
                if (async_route && nmiss) { batch_gu(miss_s, nmiss, slotidx, yofftab);  // leg134 Slice B: missGU overwrites clamped rows
                    uint32_t* yd = cold_ytab_dn.as<uint32_t>();
                    uint32_t* pt = cold_ptab.as<uint32_t>();
                    for (uint32_t i = 0; i < nmiss; ++i) { yd[i] = miss_s[i] * NE; pt[i] = miss_s[i]; } }
                nmiss_live = nmiss;
                ncold_live = ncold;
            }
            if (prof) prof_stage_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (arena_on) {  // leg135: zero-copy arena GU - IDX=idxbuf expert ids directly
                if (gu_fused && tg_all->type == 16 && tu_all->type == 16 && ebg == ebu)  // leg170
                    gu_fused_x(arena_g[il], arena_u[il], mixed, eg, eu, NE, FF, KUSE, (uint32_t)ebg, &idxbuf, &yoff_const);
                else {
                    gemv_x(arena_g[il], mixed, eg, tg_all->type, NE, FF, KUSE, (uint32_t)ebg, 0, 0, 0, &idxbuf, &yoff_const);
                    gemv_x(arena_u[il], mixed, eu, tu_all->type, NE, FF, KUSE, (uint32_t)ebu, 0, 0, 0, &idxbuf, &yoff_const);
                }
            }
            {   vk::Dispatch d; d.p = &pipe["silu_mul"];
                d.args = {vk::Arg::B(eg), vk::Arg::B(eu), vk::Arg::V(FF * KUSE)};
                d.args[0].rw = 3; d.args[1].rw = 1;   // leg240: silu in-place into eg; eu is read-only
                d.grid[0] = (FF * KUSE + 255) / 256; d.tg[0] = 256; run1(d); }
            {   // batched down-experts (leg76): one gemv_x dispatch for all
                // KUSE slots via GPU slot table (was 8 single gemv dispatches).
                vk::Buffer* dn_tab = &slotidx3;
                if (arena_on) {  // leg135: arena DN reads idxbuf expert ids directly
                    gemv_x(arena_dn[il], eg, edn, td_all->type, FF, NE, KUSE, (uint32_t)ebd, FF, 0, 0, &idxbuf);
                } else {
                if (gpu_route) dn_tab = &gpu_slotidx;  // leg134 Slice A
                else {
                    uint32_t* sp = slotidx3.as<uint32_t>();
                    for (uint32_t s = 0; s < KUSE; ++s) sp[s] = slots[s];
                }
                gemv_x(pool_dn, eg, edn, td_all->type, FF, NE, KUSE, (uint32_t)pool_ebd, FF, 0, 0, dn_tab);
                if (async_route && nmiss_live) {  // leg134 Slice B fix: gather + subset (same scattered-X issue)
                    vk::Dispatch d; d.p = &pipe["gather_pickrows"];
                    d.args = {vk::Arg::B(eg), vk::Arg::B(eg_compact), vk::Arg::B(cold_ptab), vk::Arg::V(FF), vk::Arg::V(nmiss_live)};
                    d.grid[0] = (nmiss_live * FF + 255) / 256; d.tg[0] = 256; run1(d);
                    gemv_x(pool_dn, eg_compact, edn, td_all->type, FF, NE, nmiss_live, (uint32_t)pool_ebd, FF, 0, 0, &slotidx, &cold_ytab_dn);
                }
                if (arena_hybrid && ncold_live) {  // leg136 fix: gather cold eg rows compact, then ONE subset DN (kernel X index = ex*xstride assumes consecutive pick rows)
                    vk::Dispatch d; d.p = &pipe["gather_pickrows"];
                    d.args = {vk::Arg::B(eg), vk::Arg::B(eg_compact), vk::Arg::B(cold_ptab), vk::Arg::V(FF), vk::Arg::V(ncold_live)};
                    d.grid[0] = (ncold_live * FF + 255) / 256; d.tg[0] = 256; run1(d);
                    gemv_x(arena_dn[il], eg_compact, edn, td_all->type, FF, NE, ncold_live, (uint32_t)ebd, FF, 0, 0, &cold_stab, &cold_ytab_dn);
                }
                }
            }
            {   vk::Dispatch d; d.p = &pipe["wacc"];
                d.args = {vk::Arg::B(block), vk::Arg::B(edn), vk::Arg::B(wselbuf), vk::Arg::V(NE), vk::Arg::V(KUSE)};
                d.args[0].rw = 3; d.args[1].rw = 1; d.args[2].rw = 1;   // leg240: accumulate into block
                d.grid[0] = (NE + 255) / 256; d.tg[0] = 256; run1(d); }
        }
        {   // shared expert
            vk::Dispatch d; d.p = &pipe["dot1_sig"];
            d.args = {vk::Arg::B(DW(blk(il, "ffn_gate_inp_shexp.weight"))), vk::Arg::B(mixed), vk::Arg::B(sgbuf),
                      vk::Arg::V(NE), vk::Arg::V(0u)};
            d.grid[0] = 1; d.tg[0] = 256; run1(d);
            const q4gguf::Tensor* tg = T(blk(il, "ffn_gate_shexp.weight"));
            gemv_d(DWd(blk(il, "ffn_gate_shexp.weight"), tg->type), mixed, eg, tg->type, NE, FF);
            const q4gguf::Tensor* tu = T(blk(il, "ffn_up_shexp.weight"));
            gemv_d(DWd(blk(il, "ffn_up_shexp.weight"), tu->type), mixed, eu, tu->type, NE, FF);
            vk::Dispatch d2; d2.p = &pipe["silu_mul"];
            d2.args = {vk::Arg::B(eg), vk::Arg::B(eu), vk::Arg::V(FF)};
            d2.args[0].rw = 3; d2.args[1].rw = 1;   // leg240
            d2.grid[0] = (FF + 255) / 256; d2.tg[0] = 256; run1(d2);
            const q4gguf::Tensor* td = T(blk(il, "ffn_down_shexp.weight"));
            gemv_d(DWd(blk(il, "ffn_down_shexp.weight"), td->type), eg, edn, td->type, FF, NE);
            vk::Dispatch d3; d3.p = &pipe["wacc"];
            d3.args = {vk::Arg::B(block), vk::Arg::B(edn), vk::Arg::B(sgbuf), vk::Arg::V(NE), vk::Arg::V(1u)};
            d3.args[0].rw = 3; d3.args[1].rw = 1; d3.args[2].rw = 1;   // leg240
            d3.grid[0] = (NE + 255) / 256; d3.tg[0] = 256; run1(d3);
        }
        {   vk::Dispatch d; d.p = &pipe["hc_combine"];
            d.args = {vk::Arg::B(streams), vk::Arg::B(block), vk::Arg::B(inject), vk::Arg::V(NE), vk::Arg::V(HC), vk::Arg::V(HC * NE)};
            d.grid[0] = (HID + 255) / 256; d.tg[0] = 256; run1(d); }
        // leg229: NO flush here. Measured 107-121 submits/token at ~264 us of GPU-side serialisation each
        // = 29 ms of a 33 ms token, so the per-layer boundary submit was the single largest cost in decode.
        // The next layer's staging point starts with a flush+wait for the routing readback, so the pool cannot
        // be overwritten while these expert dispatches are still in flight. Correctness is gated by `seq:`.
        if (std::getenv("Q4SPLIT_FLUSH")) flush();   // profiling only: restores per-layer segments
    }

    cur_seg = "tail";
    streams = trunk_streams;   // leg220: the trunk's own head must read the TRUNK state (draft ran on mtp_z)
    flushsync();  // caller reads streams / argmax after step()
    ++pos;
    if (std::getenv("Q4RUN_PROFILE") && pos % 8 == 0) {
        subs_ptok = (subs_ctr - subs_prev) / 8u; subs_prev = subs_ctr;
        std::fprintf(stderr, "profile @pos %u: %llu submits/token (%llu total)\n", pos,
                     (unsigned long long)subs_ptok, (unsigned long long)subs_ctr);
        std::fprintf(stderr, "profile @pos %u segments:\n", pos);
        for (auto& kv : prof_seg)
            std::fprintf(stderr, "  %-8s %8.1f ms  %llu disp\n", kv.first.c_str(), kv.second.first,
                         (unsigned long long)kv.second.second);
        std::fprintf(stderr, "  stage=%.2fs rec=%.2fs sub=%.2fs wait=%.2fs route=%.2fs pool hits=%llu miss=%llu\n",
                     prof_stage_s, prof_rec_s, prof_sub_s, prof_wait_s, prof_route_s,
                     (unsigned long long)pool_hits, (unsigned long long)pool_miss);
    }
    if (nlay != 40) return -1;
    if (mtp_on && std::getenv("Q4MTP_BUILD")) {   // leg219: build the draft input from the trunk state
        if (!mtp_in_build(tok)) std::fprintf(stderr, "mtp build: unavailable (no token_embd?)\n");
        else {
            flushsync();
            const float* z = mtp_z.as<float>();
            double s2 = 0; float mn = 1e30f, mx = -1e30f;
            for (uint32_t i = 0; i < HC * NE; ++i) {
                const float v = z[i]; s2 += (double)v * v;
                if (v < mn) mn = v; if (v > mx) mx = v;
            }
            std::fprintf(stderr, "mtp build: eh_proj -> %u floats rms=%.6f min=%.4f max=%.4f\n",
                         HC * NE, std::sqrt(s2 / (HC * NE)), mn, mx);
            for (uint32_t c = 0; c < HC; ++c) {   // streams must DIFFER: identical rms = a collapsed input
                double t2 = 0;
                for (uint32_t i = 0; i < NE; ++i) { const float v = z[c * NE + i]; t2 += (double)v * v; }
                std::fprintf(stderr, "   stream %u rms=%.6f\n", c, std::sqrt(t2 / NE));
            }
        }
    }
    // head
    hc_mix("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", true);
    const uint32_t ROWS = 248320;
    const uint32_t tiles = q5k_pk ? (ROWS + 15) / 16 : (ROWS + 7) / 8;  // leg151
    {   vk::Dispatch d; d.p = &pipe[q5k_pk ? "q5k_logits_pk" : "q5k_logits"];
        d.args = {vk::Arg::B(DWd("output.weight", 13)), vk::Arg::B(mixed), vk::Arg::B(pval), vk::Arg::B(pidx),
                  vk::Arg::V(NE), vk::Arg::V(ROWS)};
        d.grid[0] = tiles; d.tg[0] = 256; run1(d); }
    {   vk::Dispatch d; d.p = &pipe["argmax_reduce"];
        d.args = {vk::Arg::B(pval), vk::Arg::B(pidx), vk::Arg::B(outidx), vk::Arg::B(outval), vk::Arg::V(tiles)};
        d.grid[0] = 1; d.tg[0] = 256; run1(d); }
    flushsync();  // argmax result read below
    const int trunk_nxt = (int)outidx.as<uint32_t>()[0];
    if (mtp_on && std::getenv("Q4MTP_DRAFT")) {   // leg220: draft head from the block output
        if (mtp_skipblk) {   // block skipped: rebuild the input so the head still has a defined state
            mtp_in_build(tok);
            std::fprintf(stderr, "mtp draft: block SKIPPED (head reads the block input)\n");
        }
        streams = mtp_z;   // the draft block wrote here (layer <nlay> ran on mtp_z); head must read it
        hc_mix(blk(nlay, "nextn.hc_head_norm.weight"), blk(nlay, "nextn.hc_head_down.weight"),
               blk(nlay, "nextn.hc_head_up.weight"), true);
        flushsync();
        if (std::getenv("Q4MTP_TRACE")) {   // oracle prints |mixed| for the same D: compare magnitudes first
            const float* mx = mixed.as<float>(); double s2 = 0;
            for (uint32_t i = 0; i < NE; ++i) s2 += (double)mx[i] * mx[i];
            std::fprintf(stderr, "mtp draft head: |mixed|=%.6f\n", std::sqrt(s2));
        }
        { vk::Dispatch d; d.p = &pipe[q5k_pk ? "q5k_logits_pk" : "q5k_logits"];
          d.args = {vk::Arg::B(DWd("output.weight", 13)), vk::Arg::B(mixed), vk::Arg::B(pval), vk::Arg::B(pidx),
                    vk::Arg::V(NE), vk::Arg::V(ROWS)};
          d.grid[0] = tiles; d.tg[0] = 256; run1(d); }
        { vk::Dispatch d; d.p = &pipe["argmax_reduce"];
          d.args = {vk::Arg::B(pval), vk::Arg::B(pidx), vk::Arg::B(outidx), vk::Arg::B(outval), vk::Arg::V(tiles)};
          d.grid[0] = 1; d.tg[0] = 256; run1(d); }
        flushsync();
        const int draft_nxt = (int)outidx.as<uint32_t>()[0];
        if (std::getenv("Q4MTP_TRACE")) {   // did the block actually move the state, or is it a dead residual?
            const float* z = mtp_z.as<float>();
            for (uint32_t c = 0; c < HC; ++c) {
                double s2 = 0; for (uint32_t i = 0; i < NE; ++i) { const float v = z[c * NE + i]; s2 += (double)v * v; }
                std::fprintf(stderr, "mtp block out: stream %u rms=%.6f (in was eh_proj)\n", c, std::sqrt(s2 / NE));
            }
        }
        std::fprintf(stderr, "mtp draft: trunk=%d draft=%d %s\n", trunk_nxt, draft_nxt,
                     draft_nxt == trunk_nxt ? "MATCH" : "miss");
        if (const char* vk_env = std::getenv("Q4VERIFY")) {   // leg224/225: is prefill() a viable k-token verify?
            // Q4VERIFY=1,4,8: run each M twice, report ms and the per-token cost, so fixed overhead vs
            // per-token scaling is a measurement instead of a guess.
            // prefill() has NO call site in this runner, so this is the first time it is exercised at M=1.
            const auto vt0 = std::chrono::steady_clock::now();
            for (const char* q = vk_env; *q; ) {
                int k = std::atoi(q);
                while (*q && *q != ',') ++q;
                if (*q == ',') ++q;
                if (k < 1) continue;
                std::vector<int32_t> tv((size_t)k, (int32_t)draft_nxt);
                for (int rep = 0; rep < 2; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const int rc = prefill(tv.data(), k);
                    const auto t1 = std::chrono::steady_clock::now();
                    flushsync();   // leg226: does prefill() return before its work completes?
                    const auto t2 = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double>(t1 - t0).count() * 1e3;
                    const double sync_ms = std::chrono::duration<double>(t2 - t1).count() * 1e3;
                    std::fprintf(stderr, "verify: M=%d rep=%d rc=%d submit=%.2fms fence=%.2fms total=%.2fms (%.1f ms/token) argmax=%d\n",
                                 k, rep, rc, ms, sync_ms, ms + sync_ms, (ms + sync_ms) / k,
                                 pf_argmax.empty() ? -1 : pf_argmax.back());
                }
            }
        }
        outidx.as<uint32_t>()[0] = (uint32_t)trunk_nxt;   // caller must still see the trunk answer
        outval.as<float>()[0] = (float)trunk_nxt;
        streams = trunk_streams;
    }
    // leg244: standalone k-token verify cost probe, independent of the MTP draft path (which does not execute in
    // this runner). prefill() is the only batched forward we have; if M rows cost far less than M single decode
    // steps, speculative decoding pays - and that is how Strata reaches 113 tok/s on this box (--spec 2).
    if (const char* vk_env = std::getenv("Q4VERIFY_STANDALONE")) {
        const int32_t seed = (int32_t)outidx.as<uint32_t>()[0];
        for (const char* q = vk_env; *q; ) {
            int k = std::atoi(q);
            while (*q && *q != ',') ++q;
            if (*q == ',') ++q;
            if (k < 1) continue;
            std::vector<int32_t> tv((size_t)k, seed);
            for (int rep = 0; rep < 2; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                const int rc = prefill(tv.data(), k);
                flushsync();
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double>(t1 - t0).count() * 1e3;
                std::fprintf(stderr, "vstd: M=%d rep=%d rc=%d total=%.2fms (%.2f ms/token) argmax=%d\n",
                             k, rep, rc, ms, ms / k, pf_argmax.empty() ? -1 : pf_argmax.back());
            }
        }
    }
    return (int)outidx.as<uint32_t>()[0];
}

void Runner::gemm_b(const vk::Buffer& W, uint32_t type, const vk::Buffer& X, const vk::Buffer& Y,
                    uint32_t K, uint32_t N, float scale, size_t xoff, size_t yoff, size_t woff, uint32_t M,
                    uint32_t xstride, uint32_t ystride, bool reuse_q, const vk::Buffer* W16) {  // leg176
    if (M == 0) M = pf_M;
    if (xstride == 0) xstride = K;
    if (ystride == 0) ystride = N;
    if (type == 30 && scale == 1.0f && W16 && woff == 0 &&  // leg176: F16 weights have no BF16 copy; cm2-ineligible shapes take batched f16_mv (bf16_gemm would read F16 bits as BF16)
        !(cm2_on && cm2_lib >= 0 && !std::getenv("PF_GEMV") && M % 128 == 0 && N % 128 == 0 && K % 32 == 0)) {
        vk::Dispatch d; d.p = &pipe["f16_mv"];
        d.args = {vk::Arg::B(*W16), vk::Arg::B(X, xoff), vk::Arg::B(Y, yoff),
                  vk::Arg::V(K), vk::Arg::V(N), vk::Arg::V(xstride), vk::Arg::V(ystride), vk::Arg::V(scale)};
        d.grid[0] = (N + 15) / 16; d.grid[1] = M; d.tg[0] = 256; run1(d);
        return;
    }
    const bool use_gemm = !std::getenv("PF_GEMV") &&
                          (type == 12 || type == 8 || type == 14 || type == 30) && (scale == 1.0f || type == 8 || type == 30 || type == 12);  // leg177: scaled BF16 (hc down 1/HC) via bf16_gemm oscale -- batched MV at M=512 was latency-bound (ggml switches GEMV->GEMM above batch 8)
    if (!use_gemm) {
        if (type == 0) {  // batched F32 matvec over tokens (leg49): one dispatch
            vk::Dispatch d; d.p = &pipe["f32_mv"];
            d.args = {vk::Arg::B(W, woff), vk::Arg::B(X, xoff), vk::Arg::B(Y, yoff),
                      vk::Arg::V(K), vk::Arg::V(N), vk::Arg::V(xstride), vk::Arg::V(ystride)};
            d.grid[0] = (N + 7) / 8; d.grid[2] = M; d.tg[0] = 256; run1(d);
            return;
        }
        if (type == 30) {  // batched BF16 matvec over tokens (leg52): one dispatch
            vk::Dispatch d; d.p = &pipe[(W16 && woff == 0) ? "f16_mv" : "bf16_mv"];  // leg176: F16 hc_up tensors have no BF16 copy
            d.args = {vk::Arg::B((W16 && woff == 0) ? *W16 : W, woff), vk::Arg::B(X, xoff), vk::Arg::B(Y, yoff),
                      vk::Arg::V(K), vk::Arg::V(N), vk::Arg::V(xstride), vk::Arg::V(ystride), vk::Arg::V(scale)};  // leg174: scale push
            d.grid[0] = (N + 15) / 16; d.grid[1] = M; d.tg[0] = 256; run1(d);  // leg159
            return;
        }
        if (type == 4 && M >= 4 && woff == 0 && xstride == K && ystride == N && std::getenv("Q4BATCH4")) {  // leg248: batched Q4_K matvec - 4 tokens/dispatch, weight block decoded once
            const uint32_t fours = M / 4u;
            for (uint32_t t = 0; t < fours * 4u; t += 4u) {
                vk::Dispatch d; d.p = &pipe["q4k_mvk4"];
                d.args = {vk::Arg::B(W), vk::Arg::B(X, xoff + (size_t)t * xstride * 4),
                          vk::Arg::B(Y, yoff + (size_t)t * ystride * 4),
                          vk::Arg::V(K), vk::Arg::V(N), vk::Arg::V(scale)};
                d.grid[0] = (N + 15u) / 16u; d.tg[0] = 256; run1(d);
            }
            for (uint32_t t = fours * 4u; t < M; ++t)
                gemv(W, X, Y, type, K, N, scale, woff, xoff + (size_t)t * xstride * 4, yoff + (size_t)t * ystride * 4);
            return;
        }
        for (uint32_t t = 0; t < M; ++t)
            gemv(W, X, Y, type, K, N, scale, woff, xoff + (size_t)t * xstride * 4, yoff + (size_t)t * ystride * 4);
        return;
    }
    if (type == 30 && scale == 1.0f && W16 && cm2_on && cm2_lib >= 0 && !std::getenv("PF_GEMV") && woff == 0 &&
        M % 128 == 0 && N % 128 == 0 && K % 32 == 0) {  // leg176: cm2 GEMM (20 TFLOPS) vs bf16_gemm (2.9T)
        if (!act16t.bytes) act16t = ctx.alloc((size_t)8 << 20);  // leg182: fixed-size, never realloc (_descriptor-cache stale-handle race, leg180 root cause_)
        vk::Dispatch dq; dq.p = &pipe["act_f16t2"];
        dq.args = {vk::Arg::B(X, xoff), vk::Arg::B(act16t), vk::Arg::V(M), vk::Arg::V(K), vk::Arg::V(xstride)};
        dq.grid[0] = (K + 31) / 32; dq.grid[1] = (M + 31) / 32; dq.tg[0] = 256; run1(dq);  // leg184: act_f16t2 tiled transpose grid
        const std::array<uint32_t, 8> key{M, N, K, 128u, 128u, 64u, 0u, ystride};
        auto pit = cm2_pipes.find(key);
        if (pit == cm2_pipes.end()) {
            vk::Constants cst; cst.u(0, M).u(1, N).u(2, K).u(3, 128).u(4, 128).u(5, 64).u(7, ystride);
            pit = cm2_pipes.emplace(key, ctx.pipeline(cm2_lib, "cm2_gemm2", cst)).first;
        }
        vk::Dispatch d; d.p = &pit->second;
        d.args = {vk::Arg::B(*W16), vk::Arg::B(act16t), vk::Arg::B(Y, yoff)};
        d.grid[0] = N / 128; d.grid[1] = M / 128; d.tg[0] = 256; run1(d);
        return;
    }
    if (type == 12 && scale == 1.0f && cm2_on && !pack_mode && !std::getenv("Q4CM2Q4") && !std::getenv("PF_GEMV") && woff == 0 &&  // leg182: pack_mode excluded (gemm2-interaction corruption, unresolved; GGUF clean x9)
        M % 128 == 0 && N % 64 == 0 && K % 256 == 0) {  // leg182 (=leg180 retry): cm2 Q4_K dense GEMM (probe 12.85 TFLOPS TM128/TN64)
        if (!act16t4.bytes) act16t4 = ctx.alloc((size_t)8 << 20);  // leg182: fixed-size dedicated buffer
        vk::Dispatch dq; dq.p = &pipe["act_f16t2"];
        dq.args = {vk::Arg::B(X, xoff), vk::Arg::B(act16t4), vk::Arg::V(M), vk::Arg::V(K), vk::Arg::V(xstride)};
        dq.grid[0] = (K + 31) / 32; dq.grid[1] = (M + 31) / 32; dq.tg[0] = 256; run1(dq);  // leg184: act_f16t2 tiled transpose grid
        const uint32_t DTK = std::getenv("Q4DENSE_TK") ? (uint32_t)atoi(std::getenv("Q4DENSE_TK")) : 64;  // leg201 default (interleaved 703 vs TK256 677; 32/64/128 wash) dense TK sweep (probe TK32 +42%)
        const std::array<uint32_t, 8> key{M, N, K, 128u, 64u, DTK, 12u, ystride};  // leg184: key[6]=type tag (was 0; q4/q6 keys collided on same shapes)
        auto pit = cm2_pipes.find(key);
        if (pit == cm2_pipes.end()) {
            if (cm2_lib_q4 < 0) cm2_lib_q4 = ctx.compile({"cm2_q4k.comp"});
            vk::Constants cst; cst.u(0, M).u(1, N).u(2, K).u(3, 128).u(4, 64).u(5, DTK).u(7, ystride);  // leg201
            pit = cm2_pipes.emplace(key, ctx.pipeline(cm2_lib_q4, "cm2_q4k", cst)).first;
        }
        vk::Dispatch d; d.p = &pit->second;
        d.args = {vk::Arg::B(W), vk::Arg::B(act16t4), vk::Arg::B(Y, yoff)};
        d.grid[0] = N / 64; d.grid[1] = M / 128; d.tg[0] = 256; run1(d);
        return;
    }
    if (type == 14 && scale == 1.0f && cm2_on && !std::getenv("Q4CM2Q6") && !std::getenv("PF_GEMV") && woff == 0 &&
        M % 128 == 0 && N % 64 == 0 && K % 256 == 0) {  // leg181: cm2 Q6_K dense GEMM (probe 14.07 TFLOPS TM128/TN64 vs q6_gemm 4.48T)
        if (!act16t.bytes) act16t = ctx.alloc((size_t)8 << 20);  // leg182: fixed-size, never realloc (_descriptor-cache stale-handle race, leg180 root cause_)
        vk::Dispatch dq; dq.p = &pipe["act_f16t2"];
        dq.args = {vk::Arg::B(X, xoff), vk::Arg::B(act16t), vk::Arg::V(M), vk::Arg::V(K), vk::Arg::V(xstride)};
        dq.grid[0] = (K + 31) / 32; dq.grid[1] = (M + 31) / 32; dq.tg[0] = 256; run1(dq);  // leg184: act_f16t2 tiled transpose grid
        const uint32_t DTK = std::getenv("Q4DENSE_TK") ? (uint32_t)atoi(std::getenv("Q4DENSE_TK")) : 64;  // leg201 default (interleaved 703 vs TK256 677; 32/64/128 wash) dense TK sweep (probe TK32 +42%)
        const std::array<uint32_t, 8> key{M, N, K, 128u, 64u, DTK, 14u, ystride};  // leg184: key[6]=type tag
        auto pit = cm2_pipes.find(key);
        if (pit == cm2_pipes.end()) {
            if (cm2_lib_q6 < 0) cm2_lib_q6 = ctx.compile({"cm2_q6k.comp"});
            vk::Constants cst; cst.u(0, M).u(1, N).u(2, K).u(3, 128).u(4, 64).u(5, DTK).u(7, ystride);  // leg201
            pit = cm2_pipes.emplace(key, ctx.pipeline(cm2_lib_q6, "cm2_q6k", cst)).first;
        }
        vk::Dispatch d; d.p = &pit->second;
        d.args = {vk::Arg::B(W), vk::Arg::B(act16t), vk::Arg::B(Y, yoff)};
        d.grid[0] = N / 64; d.grid[1] = M / 128; d.tg[0] = 256; run1(d);
        return;
    }
    if (type == 8 && scale == 1.0f && cm2_on && !std::getenv("Q4CM2Q8") && !std::getenv("PF_GEMV") && woff == 0 &&
        M % 128 == 0 && N % 64 == 0 && K % 256 == 0) {  // leg184: cm2 Q8_0 dense GEMM (probe 15.38 TFLOPS TM128/TN64 vs q8_gemm 7.42T); leg198 scaled-shape widening REVERTED (633 vs 642: scaled cm2 slower than q8_gemm in-situ + clamp tax)
        if (!act16t.bytes) act16t = ctx.alloc((size_t)8 << 20);  // leg182: fixed-size, never realloc (descriptor-cache stale-handle race)
        vk::Dispatch dq; dq.p = &pipe["act_f16t2"];
        dq.args = {vk::Arg::B(X, xoff), vk::Arg::B(act16t), vk::Arg::V(M), vk::Arg::V(K), vk::Arg::V(xstride)};
        dq.grid[0] = (K + 31) / 32; dq.grid[1] = (M + 31) / 32; dq.tg[0] = 256; run1(dq);  // leg184: act_f16t2 tiled transpose grid
        const uint32_t DTK = std::getenv("Q4DENSE_TK") ? (uint32_t)atoi(std::getenv("Q4DENSE_TK")) : 64;  // leg201 default (interleaved 703 vs TK256 677; 32/64/128 wash) dense TK sweep (probe TK32 +42%)
        const std::array<uint32_t, 8> key{M, N, K, 128u, 64u, DTK, 8u, ystride};  // leg184: key[6]=type tag
        auto pit = cm2_pipes.find(key);
        if (pit == cm2_pipes.end()) {
            if (cm2_lib_q8 < 0) cm2_lib_q8 = ctx.compile({"cm2_q8.comp"});
            vk::Constants cst; cst.u(0, M).u(1, N).u(2, K).u(3, 128).u(4, 64).u(5, DTK).u(7, ystride);  // leg201
            pit = cm2_pipes.emplace(key, ctx.pipeline(cm2_lib_q8, "cm2_q8", cst)).first;
        }
        vk::Dispatch d; d.p = &pit->second;
        d.args = {vk::Arg::B(W), vk::Arg::B(act16t), vk::Arg::B(Y, yoff), vk::Arg::V(scale)};  // leg198 PC oscale
        d.grid[0] = (N + 63) / 64; d.grid[1] = (M + 127) / 128; d.tg[0] = 256; run1(d);  // leg198 ceil (clamp drops OOB stores)
        return;
    }
    const uint32_t Mp = (M + 63) / 64 * 64;
    const uint32_t gx = (N + 31) / 32, gy = (Mp + 63) / 64;
    {   // q8_act: X[M][K] f32 -> A int8 + SX scales + SUM sums (per 32-group).
        // reuse_q: X identical to previous gemm_b call (leg81 dedup).
        if (!reuse_q) {
            vk::Dispatch d; d.p = &pipe["q8_act"];
            d.args = {vk::Arg::B(X, xoff), vk::Arg::B(pf_A), vk::Arg::B(pf_SX), vk::Arg::B(pf_SUM), vk::Arg::V(K), vk::Arg::V(xstride)};
            d.grid[0] = M; d.tg[0] = 64; run1(d);
        }
    }
    vk::Dispatch d;
    if (type == 12) {
        d.p = &pipe["q4k_gemm"];
        d.args = {vk::Arg::B(W, woff), vk::Arg::B(pf_A), vk::Arg::B(pf_SX), vk::Arg::B(Y, yoff),
                  vk::Arg::B(pf_SUM),
                  vk::Arg::V(M), vk::Arg::V(Mp), vk::Arg::V(N), vk::Arg::V(K), vk::Arg::V(gx), vk::Arg::V(scale), vk::Arg::V(ystride)};  // leg177: oscale
    } else if (type == 8) {
        d.p = &pipe["q8_gemm"];
        d.args = {vk::Arg::B(W, woff), vk::Arg::B(pf_A), vk::Arg::B(pf_SX), vk::Arg::B(Y, yoff),
                  vk::Arg::V(M), vk::Arg::V(Mp), vk::Arg::V(N), vk::Arg::V(K), vk::Arg::V(gx), vk::Arg::V(scale), vk::Arg::V(ystride)};
    } else if (type == 30) {
        d.p = &pipe["bf16_gemm"];
        d.args = {vk::Arg::B(W, woff), vk::Arg::B(pf_A), vk::Arg::B(pf_SX), vk::Arg::B(Y, yoff),
                  vk::Arg::V(M), vk::Arg::V(Mp), vk::Arg::V(N), vk::Arg::V(K), vk::Arg::V(gx), vk::Arg::V(scale), vk::Arg::V(ystride)};
    } else {
        d.p = &pipe["q6_gemm"];
        d.args = {vk::Arg::B(W, woff), vk::Arg::B(pf_A), vk::Arg::B(pf_SX), vk::Arg::B(Y, yoff),
                  vk::Arg::V(M), vk::Arg::V(Mp), vk::Arg::V(N), vk::Arg::V(K), vk::Arg::V(gx), vk::Arg::V(ystride)};
    }
    d.grid[0] = gx; d.grid[1] = gy; d.tg[0] = 256; run1(d);
}

void Runner::gemv_x(const vk::Buffer& W, const vk::Buffer& X, const vk::Buffer& Y, uint32_t type,
                    uint32_t n_in, uint32_t rows_per, uint32_t ntok, uint32_t estr, uint32_t xstride,
                    size_t yoff, size_t xoff, const vk::Buffer* IDX, const vk::Buffer* YOFF) {
    const char* nm = nullptr;
    switch (type) {
        case 16: nm = "iq2xxs_mv"; break;
        case 17: nm = "iq2xs_mv"; break;
        case 22: nm = "iq2s_mv"; break;
        case 18: nm = "iq3xxs_mv"; break;
        case 12: nm = "q4k_mv_x"; break;   // leg218: Q4_K experts (the MTP block's) - iq2xxs_mv addressing, q4k_mv arithmetic
        default: std::fprintf(stderr, "runner: gemv_x unsupported type %u\n", type); return;
    }
    const uint32_t rows = rows_per * ntok;
    vk::Dispatch d; d.p = &pipe[nm];
    d.args = {vk::Arg::B(W), vk::Arg::B(X, xoff), vk::Arg::B(Y, yoff), vk::Arg::V(n_in), vk::Arg::V(rows),
              vk::Arg::V(estr), vk::Arg::V(xstride), vk::Arg::V(rows_per),
              vk::Arg::B(IDX ? *IDX : X), vk::Arg::V(IDX ? 1u : 0u)};
    if (type == 16 || type == 17 || type == 22 || type == 12) {  // leg87/leg218: YOFF binding/push
        d.args.push_back(vk::Arg::B(YOFF ? *YOFF : X));
        d.args.push_back(vk::Arg::V(YOFF ? 1u : 0u));
    }
    d.grid[0] = (rows + 15) / 16; d.tg[0] = 256; run1(d);
}

void Runner::gu_fused_x(const vk::Buffer& Wg, const vk::Buffer& Wu, const vk::Buffer& X, const vk::Buffer& Yg, const vk::Buffer& Yu,
                        uint32_t n_in, uint32_t rows_per, uint32_t ntok, uint32_t estr,
                        const vk::Buffer* IDX, const vk::Buffer* YOFF) {  // leg170: one dispatch, gate+up streams (n_in=NE, rows_per=FF like gemv_x)
    const uint32_t rows = rows_per * ntok;
    vk::Dispatch d; d.p = &pipe["iq2xxs_gu"];
    d.args = {vk::Arg::B(Wg), vk::Arg::B(X), vk::Arg::B(Yg), vk::Arg::V(n_in), vk::Arg::V(rows),
              vk::Arg::V(estr), vk::Arg::V(0u), vk::Arg::V(rows_per),
              vk::Arg::B(IDX ? *IDX : X), vk::Arg::V(IDX ? 1u : 0u),
              vk::Arg::B(YOFF ? *YOFF : X), vk::Arg::V(YOFF ? 1u : 0u),
              vk::Arg::B(Wu), vk::Arg::B(Yu)};
    d.grid[0] = (rows + 15) / 16; d.tg[0] = 256; run1(d);
}

void Runner::hc_mix_b(const std::string& norm, const std::string& down, const std::string& up, bool head, uint32_t M) {
    {   vk::Dispatch d; d.p = &pipe["hc_norm_gamma"];
        d.args = {vk::Arg::B(pf_streams), vk::Arg::B(DW(norm)), vk::Arg::B(pf_xn),
                  vk::Arg::V(NE), vk::Arg::V(EPS), vk::Arg::V(HC * NE)};
        d.grid[0] = HC; d.grid[2] = M; d.tg[0] = 256; run1(d); }
    const uint32_t drows = head ? LR : LR + HC;
    const q4gguf::Tensor* td = T(down);
    gemm_b(DW(down), td->type, pf_xn, pf_loinj, HID, drows, 1.0f / (float)HC, 0, 0, 0, M, 0, LR + HC);
    {   vk::Dispatch d; d.p = &pipe["hc_silu_split"];
        d.args = {vk::Arg::B(pf_loinj), vk::Arg::B(pf_inject), vk::Arg::V(LR),
                  vk::Arg::V(head ? 0u : HC), vk::Arg::V(LR + HC)};
        d.grid[0] = (drows + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
    const q4gguf::Tensor* tu = T(up);
    { auto it16 = dev16.find(up); gemm_b(DW(up), tu->type, pf_loinj, pf_gate, LR, HID, 1.0f, 0, 0, 0, M, LR + HC, 0, false, it16 != dev16.end() ? &it16->second : nullptr); }  // leg176
    {   vk::Dispatch d; d.p = &pipe["hc_mix_collapse"];
        d.args = {vk::Arg::B(pf_xn), vk::Arg::B(pf_gate), vk::Arg::B(pf_mixed),
                  vk::Arg::V(NE), vk::Arg::V(HC), vk::Arg::V(HC * NE)};
        d.grid[0] = (NE + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
}

int Runner::prefill(const int32_t* toks, int M_) {
    flushsync();
    static auto pf_t0 = std::chrono::steady_clock::now(); pf_t0 = std::chrono::steady_clock::now();
    const uint32_t M = (uint32_t)M_;
    const uint32_t pos0 = pos;
    auto A = [&](size_t floats) { return ctx.alloc(floats * 4); };
    if (M > pf_M) {
        const uint32_t Mp = (M + 63) / 64 * 64;
        pf_streams = A((size_t)M * HID); pf_xn = A((size_t)M * HID); pf_gate = A((size_t)M * HID);
        pf_loinj = A((size_t)M * (LR + HC)); pf_inject = A((size_t)M * HC);
        pf_mixed = A((size_t)M * NE); pf_block = A((size_t)M * NE);
        pf_qkvz = A((size_t)M * (CONVD + VD)); pf_qkv = A((size_t)M * CONVD);
        pf_z = A((size_t)M * VD); pf_y = A((size_t)M * VD); pf_ba = A((size_t)M * 2 * NVH); pf_yo = A((size_t)M * VD);
        pf_qg = A((size_t)M * NH * 2 * HD); pf_qq = A((size_t)M * NH * HD); pf_gt = A((size_t)M * NH * HD);
        pf_k = A((size_t)M * NKV * HD); pf_v = A((size_t)M * NKV * HD); pf_attnout = A((size_t)M * NH * HD);
        pf_logits = A((size_t)M * NEXP); pf_idx = A((size_t)M * KUSE); pf_wsel = A((size_t)M * KUSE);
        pf_ednall = A((size_t)M * KUSE * NE);  // leg204: pf_egu/pf_euu lazy at incumbent GU sites (dead under cm2 GU)
        pf_edns = A((size_t)M * NE); pf_sg = A(M); pf_ids = A(M); pf_emb = A((size_t)M * NE); pf_egs = A((size_t)M * FF);
        pf_ple_emb = A((size_t)M * 2048); pf_ple_key = A((size_t)M * HID); pf_ple_val = A((size_t)M * NE);
        pf_ple_kn = A((size_t)M * HID); pf_ple_qn = A((size_t)M * HID); pf_ple_gate = A((size_t)M * HC);
        pf_ple_gated = A((size_t)M * HID); pf_ple_nrm = A((size_t)M * HID);
        pf_outidx = A((size_t)M * 4); pf_outval = A((size_t)M * 4);  // leg202: pf_pval/pf_pidx allocs REMOVED (dead leg52 buffers, zero reads tree-wide; freed 508MiB heap0 for arena)
        // leg204: pf_headlog alloc moved lazy: cm2 branch uses fixed 256-row chunk buffer, GEMM branch pf_headlog_full (frees 254MiB heap0 for arena vs full eager)
        pf_gx = A((size_t)(M * KUSE + 4096) * NE);  // gathered expert-major rows (leg55, padded)
        pf_eorder = A((size_t)(M * KUSE + 4096) * 4); pf_osc = A((size_t)(M * KUSE + 4096) * 4); pf_tokof = A((size_t)(M * KUSE + 4096) * 4);
        // leg202: pf_edn2 alloc moved lazy to incumbent-DN branch (dead under cm2 DN; freed 268MiB heap0)
        pf_Ae = A((size_t)(M * KUSE + 4096) * NE); pf_SXe = A((size_t)(M * KUSE + 4096) * (NE / 32) * 4);
        pf_gtab = A(4096 * 16);
        pf_cnt = A(1024); pf_cur = A(1024); pf_pst = A(1024); pf_nmeta = A(16);
        pf_gtab32 = A((256 + (size_t)(M * KUSE) / 32) * 16); pf_osc32 = A((size_t)(M * KUSE + 7936) * 4); pf_tok32 = A((size_t)(M * KUSE + 7936) * 4); pf_nmeta32 = A(16);  // leg187/188: gtab32 slices bound = 256+NP/32 entries (was 256: overflow+truncation)
        pf_gx32 = A((size_t)(M * KUSE + 7936) * NE);  // leg187 DN out; leg188: pf_egu32/pf_euu32 allocated lazily at first cm2gu use (pack aperture pressure: eager allocs cost pack 40% wall)
        pf_xt32 = A((size_t)(M * KUSE + 7936) * NE / 2);  // leg187: f16 transposed activations [K][NP32], GU K=NE dominates DN K=FF; leg204: was *2 floats (4x over-alloc of f16 data)
        pf_A = ctx.alloc((size_t)Mp * 8192); pf_SX = ctx.alloc((size_t)Mp * 256 * 4); pf_SUM = ctx.alloc((size_t)Mp * 256 * 4);
        std::memset(pf_A.ptr, 0, pf_A.bytes);
        std::memset(pf_SX.ptr, 0, pf_SX.bytes);
        std::memset(pf_SUM.ptr, 0, pf_SUM.bytes);
        {  // leg155: exact-size sets (max whole-tensor bytes over layers) - 192/128MiB constants starved aperture quota at 3 sets
            size_t mxg = 1 << 20, mxu = 1 << 20, mxd = 1 << 20;
            for (int l2 = 0; l2 < nlay; ++l2) {
                if (auto* t2 = T(blk(l2, "ffn_gate_exps.weight"))) mxg = std::max(mxg, t2->nbytes);
                if (auto* t2 = T(blk(l2, "ffn_up_exps.weight"))) mxu = std::max(mxu, t2->nbytes);
                if (auto* t2 = T(blk(l2, "ffn_down_exps.weight"))) mxd = std::max(mxd, t2->nbytes);
            }
            auto rnd = [](size_t v) { return (v + (1 << 20) - 1) & ~((size_t)(1 << 20) - 1); };
            if (std::getenv("PFSETS_DBG")) std::fprintf(stderr, "pfsets sizes g=%zu u=%zu d=%zu (x%d)\n", mxg, mxu, mxd, pfsets);
            bool all_res = false;  // leg199: arena replaces pf sets when every layer is resident-eligible (frees ~0.55GB heap0)
            if (resmod > 0 && nlay <= 64 && !exp_arena_lo.bytes) {
                const bool dma2eq = std::getenv("Q4PF_DMA2") != nullptr || (!pack_mode && !std::getenv("Q4PF_MEMCPY"));
                all_res = dma2eq && cm2_on && !std::getenv("Q4CM2GU_OFF") && !std::getenv("Q4CM2IQ") && !std::getenv("PF_GEMV");
                for (int l2 = 0; l2 < nlay && all_res; ++l2) {
                    const q4gguf::Tensor* tg2 = T(blk(l2, "ffn_gate_exps.weight"));
                    const q4gguf::Tensor* tu2 = T(blk(l2, "ffn_up_exps.weight"));
                    const q4gguf::Tensor* td2 = T(blk(l2, "ffn_down_exps.weight"));
                    all_res = tg2 && tu2 && td2 && tg2->dims[2] == 256 && tg2->type == tu2->type &&
                        (tg2->type == 16 || tg2->type == 17 || tg2->type == 22) && (td2->type == 17 || td2->type == 22 || td2->type == 18);
                }
                if (all_res) std::fprintf(stderr, "leg199: all layers resident-eligible, pf sets skipped\n");
            }
            for (int i = 0; i < pfsets && !all_res; ++i) {  // rotating expert staging sets (leg51; leg155: 3 default)
                if (std::getenv("Q4PF_DMA2") || (!pack_mode && !std::getenv("Q4PF_MEMCPY"))) {  // leg142: DMA staging needs unmapped device-local dst; leg157 DMA2; leg185 DMA2 default GGUF (keep predicate in sync with pf_dma2 below)
                    pf_expg[i] = ctx.alloc_device(rnd(mxg)); pf_expu[i] = ctx.alloc_device(rnd(mxu)); pf_expd[i] = ctx.alloc_device(rnd(mxd));
                } else if (std::getenv("Q4PF_STAGING")) {  // leg149 REJECTED (102 vs 458 tok/s): staging-heap memcpy 2x faster (22 vs 11 GB/s) but GEMM reads over PCIe collapse; aperture stays
                    pf_expg[i] = ctx.alloc_staging(rnd(mxg)); pf_expu[i] = ctx.alloc_staging(rnd(mxu)); pf_expd[i] = ctx.alloc_staging(rnd(mxd));
                } else { pf_expg[i] = ctx.alloc(rnd(mxg)); pf_expu[i] = ctx.alloc(rnd(mxu)); pf_expd[i] = ctx.alloc(rnd(mxd)); }
            }
            pf_mxg = mxg; pf_mxu = mxu;  // leg199 stage-region sizing
            if (resmod > 0 && all_res && nlay <= 64 && !exp_arena_lo.bytes) {  // leg199: resident-experts arena; leg204 split into lo/hi/stage buffers (maxStorageBufferRange 4GiB-1)
                const q4gguf::Tensor* tchk = T(blk(0, "ffn_gate_exps.weight"));
                if (tchk && tchk->dims[2] == 256) {
                    const uint64_t LALIGN = 4905978ULL;  // lcm(66,74,82,98): stage bases block-divisible for every grouped kernel type
                    auto aln = [](uint64_t v, uint64_t a) { return (v + a - 1) / a * a; };
                    const char* tn[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
                    const uint32_t nres = 255 / (uint32_t)resmod + 1;
                    uint64_t off = 0;
                    for (int l2 = 0; l2 < nlay; ++l2) for (int k = 0; k < 3; ++k) {
                        const q4gguf::Tensor* t2 = T(blk(l2, tn[k]));
                        const uint64_t eb = t2->nbytes / 256;
                        off = aln(off, eb);  // eb-aligned: resbase blocks exact for this tensor's kernel type
                        res_off[l2][k] = off;
                        off += eb * nres;
                    }
                    arena_res_total = aln(off, LALIGN);
                    res_nmiss = 256 - nres;
                    arena_soff[0] = 0;
                    arena_soff[1] = aln((uint64_t)res_nmiss * (mxg / 256), LALIGN);  // leg199: mx* are full-tensor bytes; per-expert = /256
                    arena_soff[2] = aln(arena_soff[1] + (uint64_t)res_nmiss * (mxu / 256), LALIGN);
                    const uint64_t set_bytes = aln(arena_soff[2] + (uint64_t)res_nmiss * (mxd / 256), LALIGN);
                    for (int s2 = 0; s2 < 3; ++s2) arena_stage_off[s2] = (uint64_t)s2 * set_bytes;  // leg204: relative to stage buffer
                    if (cm2_on && (M % 128 == 0) && !pf_headlog.bytes) pf_headlog = ctx.alloc_device((size_t)128 * 248320 * 4);  // leg205: 128-row chunk (127MiB saved vs 256)  // leg204 FIX: headlog chunk device-resident BEFORE arena (RES2 heap0 exhausts -> sysmem mirror in 2 pieces; single cm2_q5k dispatch spanning pieces binds piece0 only, rows>=piece0_rows lost (zero runs 136..255))
                    arena_split = nlay / 2;  // leg204: resident halves each < 4GiB SSBO range (RES2 total 4.95GiB measured last=0)
                    if (arena_split < 1) arena_split = 1; if (arena_split > nlay - 1) arena_split = nlay - 1;  // leg204: clamp (split==nlay read res_off OOB)
                    arena_hi_base = res_off[arena_split][0] - res_off[arena_split][0] % LALIGN;  // leg204 FIX: hi_base rounded DOWN to LALIGN=lcm(66,74,82,98) multiple so (res_off-hi_base)/bb_of is EXACT for every kind (truncation misaligned hi reads by <bb bytes -> NaN scales; il20 exact-by-luck, il21+ poisoned)
                    exp_arena_lo = ctx.alloc_device(rnd((size_t)res_off[arena_split][0]));  // leg204: lo covers [0,res_off[split][0]); hi_base<=that (LALIGN round-down)
                    exp_arena_hi = ctx.alloc_device(rnd((size_t)(arena_res_total - arena_hi_base)));
                    exp_arena_stage = ctx.alloc_device(rnd((size_t)(pfsets * set_bytes)));
                    if (ctx.mirrored(exp_arena_lo) || ctx.mirrored(exp_arena_hi) || ctx.mirrored(exp_arena_stage)) {  // leg202 mirrored fallback
                        std::fprintf(stderr, "leg202 arena mirrored -> fallback pf sets (resident off)\n");
                        ctx.free(exp_arena_lo); exp_arena_lo = {}; ctx.free(exp_arena_hi); exp_arena_hi = {}; ctx.free(exp_arena_stage); exp_arena_stage = {}; resmod = 0; all_res = false;
                        for (int i = 0; i < pfsets; ++i) {
                            if (std::getenv("Q4PF_DMA2") || (!pack_mode && !std::getenv("Q4PF_MEMCPY"))) { pf_expg[i] = ctx.alloc_device(rnd(mxg)); pf_expu[i] = ctx.alloc_device(rnd(mxu)); pf_expd[i] = ctx.alloc_device(rnd(mxd)); }
                            else if (std::getenv("Q4PF_STAGING")) { pf_expg[i] = ctx.alloc_staging(rnd(mxg)); pf_expu[i] = ctx.alloc_staging(rnd(mxu)); pf_expd[i] = ctx.alloc_staging(rnd(mxd)); }
                            else { pf_expg[i] = ctx.alloc(rnd(mxg)); pf_expu[i] = ctx.alloc(rnd(mxu)); pf_expd[i] = ctx.alloc(rnd(mxd)); }
                        }
                    }
                    if (resmod > 0) {
                    for (int l2 = 0; l2 < nlay; ++l2) for (int k = 0; k < 3; ++k) {  // leg204: per-tensor fill calls (one giant 3GiB staged transfer landed only layer0: stage chunk walk)
                        std::vector<vk::Context::Transfer> ops;
                        const q4gguf::Tensor* t2 = T(blk(l2, tn[k]));
                        const uint64_t eb = t2->nbytes / 256;
                        const uint8_t* src = (const uint8_t*)shard_base[t2->shard] + t2->file_off;
                        const bool hi = l2 >= arena_split;
                        for (uint32_t e = 0; e < 256; e += (uint32_t)resmod)
                            ops.push_back(vk::Context::write(hi ? exp_arena_hi : exp_arena_lo, (size_t)((res_off[l2][k] - (hi ? arena_hi_base : 0)) + (uint64_t)(e / (uint32_t)resmod) * eb), src + (uint64_t)e * eb, (size_t)eb));  // leg204 half buffers
                        ctx.transfer_async_slot(ops, 4);
                    }  // leg204: close resident-fill else block

                    while (!ctx.xfer_event_set(4)) sched_yield();  // one-time ~150ms stall, before any tape submit
                    std::fprintf(stderr, "leg199 arena: resmod=%d resident=%.0fMiB lo=%.0fMiB hi=%.0fMiB stage=%.0fMiB\n", resmod, arena_res_total / 1048576.0, exp_arena_lo.bytes / 1048576.0, exp_arena_hi.bytes / 1048576.0, exp_arena_stage.bytes / 1048576.0);  // leg204 split buffers
                    }  // leg202 resmod>0 guard (fallback path)
                } else resmod = 0;
            }
        }
        pf_M = M;
    }
    pf_argmax.clear();

    // ---- embed all tokens, broadcast to streams ----
    {
        uint32_t* ids = pf_ids.as<uint32_t>();
        for (uint32_t t = 0; t < M; ++t) ids[t] = (uint32_t)toks[t];
        const q4gguf::Tensor* te = T("token_embd.weight");
        const uint32_t emb_rowb = (uint32_t)(te->nbytes / te->dims[1]);
        if (emb_staged) {  // leg204: stage all rows host-side, one dispatch (grid=M)
            if (pf_embrows.bytes < (size_t)M * emb_rowb) pf_embrows = ctx.alloc((size_t)M * emb_rowb);
            uint8_t* dst = pf_embrows.as<uint8_t>();
            for (uint32_t t = 0; t < M; ++t) std::memcpy(dst + (size_t)t * emb_rowb, shard_base[te->shard] + te->file_off + (size_t)toks[t] * emb_rowb, emb_rowb);
            vk::Dispatch d; d.p = &pipe["iq4nl_embed_st"];
            d.args = {vk::Arg::B(pf_embrows), vk::Arg::B(pf_emb), vk::Arg::V(NE), vk::Arg::V(emb_rowb)};
            d.grid[0] = M; d.tg[0] = 256; run1(d);
        } else for (uint32_t t = 0; t < M; ++t) {
            vk::Dispatch d; d.p = &pipe["iq4nl_embed"];
            d.args = {vk::Arg::B(DW("token_embd.weight")), vk::Arg::B(pf_ids, t * 4),
                      vk::Arg::B(pf_emb, (size_t)t * NE * 4),
                      vk::Arg::V(NE), vk::Arg::V(emb_rowb)};
            d.grid[0] = 1; d.tg[0] = 256; run1(d);
        }
        {   // GPU broadcast embed rows to all 4 HC streams (host BAR readback measured ~200ms@512 - never read pf_emb on host)
            vk::Dispatch d; d.p = &pipe["stream_bcast"];
            d.args = {vk::Arg::B(pf_emb), vk::Arg::B(pf_streams), vk::Arg::V(NE)};
            d.grid[0] = M; d.grid[1] = HC; d.tg[0] = 256; run1(d);
        }
        if (std::getenv("PF_TRACE")) {   // (PF_TRACE host readback removed with leg70; streams now GPU-only)
            std::fprintf(stderr, "pftrace embed (gpu)\n");
        }
    }

    double pf_sub[6] = {0,0,0,0,0,0};
    double pf_attn_s = 0, pf_ffn_s = 0, pf_exp_s = 0; auto pf_mark = std::chrono::steady_clock::now();
    auto pf_mark2 = [&](int k){ auto nw = std::chrono::steady_clock::now(); pf_sub[k] += std::chrono::duration<double>(nw - pf_mark).count(); pf_mark = nw; };
    // Double-buffered expert staging (leg51): stage layer il+1 right after
    // layer il's attn segment is submitted (GPU busy), parity sets alternate.
    // Reuse safety: per-layer route flushsync drains GPU before experts of
    // layer il read set[il%2]; staging set[(il+1)%2] touches only the set
    // last read by layer il-1 (already drained).
    const bool pf_dma2 = std::getenv("Q4PF_DMA2") != nullptr || (!pack_mode && !std::getenv("Q4PF_MEMCPY"));  // leg185: DMA2 default-on in GGUF mode (557-559 vs 527 memcpy, x3 correct); pack_mode measured -11% (457 vs 515) -> memcpy default there. Q4PF_DMA2 forces on either mode; Q4PF_MEMCPY forces memcpy in GGUF.
    const bool pf_dma = pf_dma2;  // leg142 DMA1 path (Q4PF_DMA env) retired leg185: measured WRONG last=82 + slower; DMA2 supersedes
    auto pf_wait_dma = [&](int set) {  // leg142: host-join DMA before GEMM submit reads staged set
        if (!pf_dma || pf_dma2) return;  // leg157: dma2 waits via tape-head events instead
        while (!ctx.xfer_event_set(set)) sched_yield();
    };
    auto layer_res = [&](int lay) {  // leg199: compact staging iff GU+DN cm2 both serve this layer (shared GTAB32)
        if (resmod <= 0 || !exp_arena_lo.bytes || !cm2_on || !pf_dma) return false;  // leg204 split arena
        if (std::getenv("Q4CM2GU_OFF") || std::getenv("Q4CM2IQ") || std::getenv("PF_GEMV")) return false;
        const q4gguf::Tensor* tg = T(blk(lay, "ffn_gate_exps.weight"));
        const q4gguf::Tensor* tu = T(blk(lay, "ffn_up_exps.weight"));
        const q4gguf::Tensor* td = T(blk(lay, "ffn_down_exps.weight"));
        if (!tg || !tu || !td) return false;
        const bool gu = tg->type == tu->type && (tg->type == 16 || tg->type == 17 || tg->type == 22);
        const bool dn = td->type == 17 || td->type == 22 || td->type == 18;
        return gu && dn;
    };
    auto stage_gu = [&](int lay, int set) {  // leg197 ceiling probe
        if (std::getenv("Q4PF_SKIPSTAGE")) return;
        auto t0 = std::chrono::steady_clock::now();
        const q4gguf::Tensor* tg = T(blk(lay, "ffn_gate_exps.weight"));
        const q4gguf::Tensor* tu = T(blk(lay, "ffn_up_exps.weight"));
        if (layer_res(lay)) {  // leg199: stage missing experts only, compact ranks (sort32 GTAB encoding matches)
            const uint32_t ebg = (uint32_t)(tg->nbytes / 256), ebu = (uint32_t)(tu->nbytes / 256);
            const uint8_t* sg = (const uint8_t*)shard_base[tg->shard] + tg->file_off;
            const uint8_t* su = (const uint8_t*)shard_base[tu->shard] + tu->file_off;
            std::vector<vk::Context::Transfer> ops;
            uint32_t rank = 0;
            for (uint32_t e = 0; e < 256; ++e) { if (e % (uint32_t)resmod == 0) continue;
                ops.push_back(vk::Context::write(exp_arena_stage, (size_t)(arena_stage_off[set] + arena_soff[0] + (uint64_t)rank * ebg), sg + (uint64_t)e * ebg, ebg));  // leg204 stage buffer
                ops.push_back(vk::Context::write(exp_arena_stage, (size_t)(arena_stage_off[set] + arena_soff[1] + (uint64_t)rank * ebu), su + (uint64_t)e * ebu, ebu));
                ++rank; }
            ctx.transfer_async_slot(ops, set);
        } else if (pf_dma) {
            std::vector<vk::Context::Transfer> ops;
            ops.push_back(vk::Context::write(pf_expg[set], 0, (const uint8_t*)shard_base[tg->shard] + tg->file_off, tg->nbytes));
            ops.push_back(vk::Context::write(pf_expu[set], 0, (const uint8_t*)shard_base[tu->shard] + tu->file_off, tu->nbytes));
            ctx.transfer_async_slot(ops, set);
        } else {
            std::memcpy(pf_expg[set].ptr, (const uint8_t*)shard_base[tg->shard] + tg->file_off, tg->nbytes);
            std::memcpy(pf_expu[set].ptr, (const uint8_t*)shard_base[tu->shard] + tu->file_off, tu->nbytes);
        }
        if (std::getenv("Q4RUN_PROFILE")) prof_stage_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    auto stage_dn = [&](int lay, int set) {  // leg197 ceiling probe; leg204 split stage buffer
        if (std::getenv("Q4PF_SKIPSTAGE")) return;
        auto t0 = std::chrono::steady_clock::now();
        const q4gguf::Tensor* td = T(blk(lay, "ffn_down_exps.weight"));
        if (layer_res(lay)) {  // leg199: DN missing experts only
            const uint32_t ebd = (uint32_t)(td->nbytes / 256);
            const uint8_t* sd = (const uint8_t*)shard_base[td->shard] + td->file_off;
            std::vector<vk::Context::Transfer> ops;
            uint32_t rank = 0;
            for (uint32_t e = 0; e < 256; ++e) { if (e % (uint32_t)resmod == 0) continue;
                ops.push_back(vk::Context::write(exp_arena_stage, (size_t)(arena_stage_off[set] + arena_soff[2] + (uint64_t)rank * ebd), sd + (uint64_t)e * ebd, ebd));  // leg204 stage buffer
                ++rank; }
            ctx.transfer_async_slot(ops, pf_dma2 ? pfsets + set : set);
        } else if (pf_dma) {
            std::vector<vk::Context::Transfer> ops;
            ops.push_back(vk::Context::write(pf_expd[set], 0, (const uint8_t*)shard_base[td->shard] + td->file_off, td->nbytes));
            ctx.transfer_async_slot(ops, pf_dma2 ? pfsets + set : set);  // leg157: DN on own xslot/event
        } else std::memcpy(pf_expd[set].ptr, (const uint8_t*)shard_base[td->shard] + td->file_off, td->nbytes);
        if (std::getenv("Q4RUN_PROFILE")) prof_stage_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    if (pf_dma) {  // leg142: pre-size xslot stages NOW (realloc free() aborts while tapes in flight)
        flushsync();
        size_t mx = 0;
        for (int l2 = 0; l2 < nlay; ++l2) {
            const q4gguf::Tensor* tg2 = T(blk(l2, "ffn_gate_exps.weight"));
            const q4gguf::Tensor* tu2 = T(blk(l2, "ffn_up_exps.weight"));
            if (tg2 && tu2) mx = std::max(mx, tg2->nbytes + tu2->nbytes);
        }
        vk::Buffer scratch = ctx.alloc_device(mx);
        for (int set = 0; set < (pf_dma2 ? 2 * pfsets : pfsets); ++set) {  // leg155/157
            std::vector<vk::Context::Transfer> ops;
            ops.push_back(vk::Context::write(scratch, 0, shard_base[0], mx));
            ctx.transfer_async_slot(ops, set);
            while (!ctx.xfer_event_set(set)) sched_yield();
        }
        ctx.free(scratch);
    }
    // leg155: per-set segment tracking - wait only the segment that last consumed a pf set
    // (seq lookup in pending; absent = already drained/freed = complete). wait_keep never frees.
    int64_t set_seg_seq[3] = {-1, -1, -1};
    auto wait_set = [&](int set) {
        if (set_seg_seq[set] < 0) return;
        for (auto& pe : pending) if (pe.seq == (uint64_t)set_seg_seq[set]) { ctx.fence_wait(pe.r); break; }  // leg155: non-consuming (wait_keep recycles fence -> later wait() would null-deref)
    };
    const bool pf_nodrain = std::getenv("Q4PF_NODRAIN") != nullptr;  // leg155 probe (races by design)
    if (nlay > 0) { stage_gu(0, 0); stage_dn(0, 0); }
    for (int il = 0; il < nlay; ++il) {
        if (std::getenv("PF_PHASE") && il % 10 == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - pf_t0).count();
            std::fprintf(stderr, "pfphase il=%d wall=%.2f stage=%.2f rec=%.2f sub=%.2f wait=%.2f attn=%.2f exp=%.2f\n",
                         il, el, prof_stage_s, prof_rec_s, prof_sub_s, prof_wait_s, pf_attn_s, pf_exp_s);
        }
        const bool is_attn = (il % 4 == 3);
        if (il == 1 && !std::getenv("Q4RUN_NOPLE")) {
            static const uint64_t MULT[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
            static const int64_t VOC[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                                            10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                                            10000261, 10000271, 10000303, 10000339};
            static const int64_t OFF[16] = {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602,
                                            70000771, 80000960, 90001183, 100001412, 110001659, 120001912,
                                            130002173, 140002444, 150002747};
            const int32_t EOS = 248044;
            const q4gguf::Tensor* tt = T("per_layer_token_embd.weight");
            const uint8_t* tbl = (const uint8_t*)shard_base[tt->shard] + tt->file_off;
            const size_t rowb = (size_t)(tt->dims[0] / 32) * 18;
            // Batched PLE (leg52): host hash+embed rows, then GPU batched chain.
            float* pemb = pf_ple_emb.as<float>();
            for (uint32_t t = 0; t < M; ++t) {
                const int32_t tok = toks[t];
                int32_t ctxv[3] = {tok, EOS, EOS};
                int64_t rows16[16];
                for (int n = 2; n <= 3; ++n) {
                    uint64_t mixedh = (uint64_t)(int64_t)ctxv[0] * MULT[0];
                    for (int j = 1; j < n; ++j) mixedh ^= (uint64_t)(int64_t)ctxv[j] * MULT[j];
                    for (int g = 0; g < 8; ++g) {
                        const int h = (n - 2) * 8 + g;
                        rows16[h] = (int64_t)(mixedh % (uint64_t)VOC[h]) + OFF[h];
                    }
                }
                for (int h = 0; h < 16; ++h) iq4nl_row(tbl + (size_t)rows16[h] * rowb, pemb + (size_t)t * 2048 + h * 128, 128);
            }
            gemm_b(DW("blk.1.ple_key.weight"), 30, pf_ple_emb, pf_ple_key, 2048, HID, 1.0f, 0, 0, 0, M);
            gemm_b(DW("blk.1.ple_value.weight"), 30, pf_ple_emb, pf_ple_val, 2048, NE, 1.0f, 0, 0, 0, M);
            auto gnb = [&](const vk::Buffer& X, uint32_t ts, const char* wname, const vk::Buffer& Y) {
                vk::Dispatch d; d.p = &pipe["hc_norm_gamma"];
                d.args = {vk::Arg::B(X), vk::Arg::B(DW(wname)), vk::Arg::B(Y),
                          vk::Arg::V(NE), vk::Arg::V(EPS), vk::Arg::V(ts)};
                d.grid[0] = HC; d.grid[2] = M; d.tg[0] = 256; run1(d);
            };
            gnb(pf_ple_key, HID, "blk.1.ple_norm_key.weight", pf_ple_kn);
            gnb(pf_streams, HID, "blk.1.ple_norm_query.weight", pf_ple_qn);
            {   vk::Dispatch d; d.p = &pipe["ple_gate"];
                d.args = {vk::Arg::B(pf_ple_kn), vk::Arg::B(pf_ple_qn), vk::Arg::B(pf_ple_gate), vk::Arg::V(NE), vk::Arg::V(HC)};
                d.grid[0] = HC; d.grid[2] = M; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["ple_bcast"];
                d.args = {vk::Arg::B(pf_ple_val), vk::Arg::B(pf_ple_gate), vk::Arg::B(pf_ple_gated), vk::Arg::V(NE), vk::Arg::V(HC)};
                d.grid[0] = (HID + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
            gnb(pf_ple_gated, HID, "blk.1.ple_norm_conv.weight", pf_ple_nrm);
            {   vk::Dispatch d; d.p = &pipe["ple_conv"];
                d.args = {vk::Arg::B(pf_ple_nrm), vk::Arg::B(ple_hist), vk::Arg::B(DW("blk.1.ple_conv1d.weight")),
                          vk::Arg::B(pf_ple_gated), vk::Arg::B(pf_streams),
                          vk::Arg::V(HID), vk::Arg::V(4u), vk::Arg::V(3u), vk::Arg::V(9u)};
                d.grid[0] = (HID + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
            flushsync();
            {   // rebuild ple_hist = last 9 normalised rows (old tail + this chunk)
                float* hist = ple_hist.as<float>();
                const float* nrm = pf_ple_nrm.as<float>();
                std::vector<float> nh((size_t)9 * HID);
                for (int s2 = 0; s2 < 9; ++s2) {
                    int src = (int)M - 9 + s2;
                    const float* row = (src >= 0) ? nrm + (size_t)src * HID : hist + (size_t)(s2 + (int)M) * HID;
                    std::memcpy(nh.data() + (size_t)s2 * HID, row, HID * 4);
                }
                std::memcpy(hist, nh.data(), (size_t)9 * HID * 4);
            }
        }

        // ---- attn half ----
        hc_mix_b(blk(il, "hc_attn_norm.weight"), blk(il, "hc_attn_down_inject.weight"),
                 blk(il, "hc_attn_up.weight"), false, M);
        if (il == 0 && std::getenv("PF_TRACE")) {
            flushsync();
            const float* mx = pf_mixed.as<float>(); const float* li = pf_loinj.as<float>();
            const float* xn = pf_xn.as<float>(); const float* gt = pf_gate.as<float>();
            std::fprintf(stderr, "pftrace L0 attn-mix xn0=%g li0=%g li256=%g gate0=%g mixed0=%g mixed1=%g\n",
                         xn[0], li[0], li[256], gt[0], mx[0], mx[1]);
            if (M > 1) {
                double em = 0.0;
                for (uint32_t s = 0; s < HC; ++s) {
                    double gv = 1.0 / (1.0 + std::exp(-(double)gt[(size_t)HC * NE + s * NE]));
                    em += xn[HID + s * NE] * gv / HC;
                }
                std::fprintf(stderr, "pftrace L0 attn-mix tok1 xn=%g mixed=%g %g li=%g li260=%g gate=%g hostmix0=%g\n",
                             xn[HID], mx[NE], mx[NE + 1], li[260], li[520], gt[HID], em);
            }
        }
        if (!is_attn) {
            const q4gguf::Tensor* tq = T(blk(il, "attn_qkv_gate.weight"));
            gemm_b(DW(blk(il, "attn_qkv_gate.weight")), tq->type, pf_mixed, pf_qkvz, NE, CONVD + VD, 1.0f, 0, 0, 0, M);
            const q4gguf::Tensor* tb = T(blk(il, "ssm_beta_alpha.weight"));
            gemm_b(DW(blk(il, "ssm_beta_alpha.weight")), tb->type, pf_mixed, pf_ba, NE, 2 * NVH, 1.0f, 0, 0, 0, M, 0, 0, true);
            {   vk::Dispatch d; d.p = &pipe["gdn_prep_conv"];
                d.args = {vk::Arg::B(pf_qkvz), vk::Arg::B(DW(blk(il, "ssm_conv1d.weight"))), vk::Arg::B(conv_state[il]),
                          vk::Arg::B(pf_qkv), vk::Arg::B(pf_z), vk::Arg::V(CONVD), vk::Arg::V(VD), vk::Arg::V(4u)};
                d.grid[0] = (CONVD + VD + 255) / 256; d.grid[1] = M; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["gdn_prep_shift"];
                d.args = {vk::Arg::B(pf_qkvz), vk::Arg::B(conv_state[il]), vk::Arg::V(CONVD), vk::Arg::V(4u), vk::Arg::V(M), vk::Arg::V(CONVD + VD)};
                d.grid[0] = (CONVD + 255) / 256; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["gdn_prep_l2"];
                d.args = {vk::Arg::B(pf_qkv), vk::Arg::V(KEYD), vk::Arg::V(DK), vk::Arg::V(EPS), vk::Arg::V(CONVD)};
                d.grid[0] = NKH; d.grid[1] = 2; d.grid[2] = M; d.tg[0] = DK; run1(d); }
            if (!std::getenv("Q4GDNCM2_OFF")) {  // leg200: ggml PR#30207 WY-cm2 port default-on (probe 3.9x, relRMS 7e-6 bf16 split; fp16 split measured wrong last=82 in-situ)
                if (!pf_gbeta.bytes) { pf_gbeta = A((size_t)M * NVH); pf_gg = A((size_t)M * NVH); }
                {   vk::Dispatch d; d.p = &pipe["gdn_prepb"];
                    d.args = {vk::Arg::B(pf_ba), vk::Arg::B(DW(blk(il, "ssm_a"))), vk::Arg::B(DW(blk(il, "ssm_dt.bias"))), vk::Arg::B(pf_gbeta), vk::Arg::B(pf_gg), vk::Arg::V(NVH), vk::Arg::V(2 * NVH)};
                    d.grid[0] = (M * NVH + 255) / 256; d.tg[0] = 256; run1(d); }
                {   vk::Dispatch d; d.p = &pipe["gdn_cm2"];
                    d.args = {vk::Arg::B(pf_qkv), vk::Arg::B(pf_qkv, NKH * DK * 4), vk::Arg::B(pf_qkv, 2 * NKH * DK * 4),
                              vk::Arg::B(pf_gg), vk::Arg::B(pf_gbeta), vk::Arg::B(delta_state[il]), vk::Arg::B(pf_y),
                              vk::Arg::V(NVH), vk::Arg::V((uint32_t)M), vk::Arg::V(1u), vk::Arg::V(0u),
                              vk::Arg::V(DK), vk::Arg::V(CONVD), vk::Arg::V(0u), vk::Arg::V(DK), vk::Arg::V(CONVD), vk::Arg::V(0u),
                              vk::Arg::V(DV), vk::Arg::V(CONVD), vk::Arg::V(0u), vk::Arg::V(1u), vk::Arg::V(NVH), vk::Arg::V(0u),
                              vk::Arg::V(NKH), vk::Arg::V(1u), vk::Arg::V(QSCALE), vk::Arg::V(1u)};
                    d.grid[0] = DV / 32; d.grid[1] = 1; d.grid[2] = NVH; d.tg[0] = 128; d.tg[1] = 1; d.tg[2] = 1; run1(d); }
            } else {   vk::Dispatch d; d.p = &pipe["gdn_step"];
                d.args = {vk::Arg::B(pf_qkv), vk::Arg::B(pf_qkv), vk::Arg::B(pf_qkv),
                          vk::Arg::B(pf_z), vk::Arg::B(pf_ba), vk::Arg::B(pf_ba),
                          vk::Arg::B(DW(blk(il, "ssm_a"))), vk::Arg::B(DW(blk(il, "ssm_dt.bias"))),
                          vk::Arg::B(delta_state[il]), vk::Arg::B(pf_y), vk::Arg::B(pf_yo),
                          vk::Arg::V(NVH), vk::Arg::V(NKH), vk::Arg::V(DK), vk::Arg::V(DV), vk::Arg::V(QSCALE),
                          vk::Arg::V(M), vk::Arg::V(CONVD), vk::Arg::V(2 * NVH)};
                d.grid[0] = NVH; d.tg[0] = DV; run1(d); }  // leg200 else-branch
            {   vk::Dispatch d; d.p = &pipe["gdn_norm_gate"];
                d.args = {vk::Arg::B(pf_y), vk::Arg::B(pf_z), vk::Arg::B(DW(blk(il, "ssm_norm.weight"))),
                          vk::Arg::V(NVH), vk::Arg::V(DV), vk::Arg::V(EPS)};
                d.grid[0] = NVH; d.grid[2] = M; d.tg[0] = DV; run1(d); }
            const q4gguf::Tensor* to = T(blk(il, "ssm_out.weight"));
            gemm_b(DW(blk(il, "ssm_out.weight")), to->type, pf_y, pf_block, VD, NE, 1.0f, 0, 0, 0, M);
            if (il == 0 && std::getenv("PF_TRACE")) {
                flushsync();
                const float* bl = pf_block.as<float>(); const float* yy = pf_y.as<float>();
                const float* qz = pf_qkvz.as<float>();
                std::fprintf(stderr, "pftrace L0 gdn qkvz0=%g y0=%g block0=%g %g %g %g\n", qz[0], yy[0], bl[0], bl[1], bl[2], bl[3]);
            }
        } else {
            const q4gguf::Tensor* tq = T(blk(il, "attn_q.weight"));
            gemm_b(DW(blk(il, "attn_q.weight")), tq->type, pf_mixed, pf_qg, NE, NH * 2 * HD, 1.0f, 0, 0, 0, M);
            const q4gguf::Tensor* tk = T(blk(il, "attn_k.weight"));
            gemm_b(DW(blk(il, "attn_k.weight")), tk->type, pf_mixed, pf_k, NE, NKV * HD, 1.0f, 0, 0, 0, M, 0, 0, true);
            const q4gguf::Tensor* tv = T(blk(il, "attn_v.weight"));
            gemm_b(DW(blk(il, "attn_v.weight")), tv->type, pf_mixed, pf_v, NE, NKV * HD, 1.0f, 0, 0, 0, M, 0, 0, true);
            auto rope = [&](const char* wname, const vk::Buffer& V, size_t voff, uint32_t heads, uint32_t p) {
                vk::Dispatch d; d.p = &pipe["qsa_rope_norm"];
                d.args = {vk::Arg::B(V, voff), vk::Arg::B(DW(blk(il, wname))), vk::Arg::V(heads), vk::Arg::V(HD),
                          vk::Arg::V(ROPE_DIM), vk::Arg::V(p), vk::Arg::V(ROPE_BASE), vk::Arg::V(EPS)};
                d.grid[0] = heads; d.tg[0] = 256; run1(d);
            };
            {   vk::Dispatch d; d.p = &pipe["qsa_split"];
                d.args = {vk::Arg::B(pf_qg), vk::Arg::B(pf_qq), vk::Arg::B(pf_gt),
                          vk::Arg::V(NH), vk::Arg::V(HD)};
                d.grid[0] = (NH * HD + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["qsa_rope_norm"];
                d.args = {vk::Arg::B(pf_qq), vk::Arg::B(DW(blk(il, "attn_q_norm.weight"))),
                          vk::Arg::V(NH), vk::Arg::V(HD), vk::Arg::V(ROPE_DIM), vk::Arg::V(pos0),
                          vk::Arg::V(ROPE_BASE), vk::Arg::V(EPS)};
                d.grid[0] = NH; d.grid[2] = M; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["qsa_rope_norm"];
                d.args = {vk::Arg::B(pf_k), vk::Arg::B(DW(blk(il, "attn_k_norm.weight"))),
                          vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(ROPE_DIM), vk::Arg::V(pos0),
                          vk::Arg::V(ROPE_BASE), vk::Arg::V(EPS)};
                d.grid[0] = NKV; d.grid[2] = M; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["kv_store"];
                d.args = {vk::Arg::B(pf_k), vk::Arg::B(pf_v), vk::Arg::B(kcache[il]), vk::Arg::B(vcache[il]),
                          vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(pos0)};
                d.grid[0] = (NKV * HD + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
            {   const uint32_t fa_kv = pos0 + M;  // leg203 fa_cm2 (default on; Q4FA_OFF opts out). Guards: tile-aligned shapes only.
                const bool fa_ok = !std::getenv("Q4FA_OFF") && (M % 64u) == 0 && (fa_kv % 32u) == 0;
                if (!fa_ok) {
                    vk::Dispatch d; d.p = &pipe["qsa_attn"];
                    d.args = {vk::Arg::B(pf_qq), vk::Arg::B(pf_gt), vk::Arg::B(kcache[il]), vk::Arg::B(vcache[il]),
                              vk::Arg::B(pf_attnout), vk::Arg::V(NH), vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(pos0),
                              vk::Arg::V(1.0f / 16.0f)};
                    d.grid[0] = NH; d.grid[1] = M; d.tg[0] = 256; run1(d);
                } else {
                    if ((int)fa_kv != pf_famask_kv) {  // causal mask [M][KV] f16: 0 if kv <= pos0+tok else -inf
                        if (!pf_famask.bytes || pf_famask.bytes < (size_t)M * fa_kv * 2) pf_famask = ctx.alloc((size_t)M * fa_kv * 2);
                        uint16_t* mp = pf_famask.as<uint16_t>();
                        for (uint32_t t = 0; t < M; ++t) for (uint32_t j = 0; j < fa_kv; ++j) mp[(size_t)t * fa_kv + j] = (j <= pos0 + t) ? (uint16_t)0 : (uint16_t)0xfc00;
                        pf_famask_kv = (int)fa_kv;
                    }
                    // ---- leg212 PORT TEMPLATE: fa_up (upstream flash_attn_cm2) ----
                    // Built by tools/build_fa_upstream.sh into shaders/q4/upstream/fa_up.spv
                    // (656 lines, 58600 B, from pinned ggml c17655bce). NOT wired yet;
                    // Q4FA_UPSTREAM=1 is reserved for it. Spec + push contract taken off
                    // the shader itself, not the C++ struct:
                    //
                    // Spec constants (18; eleven do not exist in the fa_cm2 pipeline):
                    //   0 WorkGroupSize=128  1 Br=64  2 Bc=(HD>=256?32:64)  3 HSK=HD
                    //   4 HSV=HD  5 Clamp=0  6 D_split=16  7 row_split=1
                    //   8 SubGroupSize=<device subgroup, 32 here>  9 SHMEM_STAGING=0
                    //  10 Flags=0  11 LIMIT_OCCUPANCY_SHMEM=0
                    //  12 FaTypeK=0 (F32)  13 FaTypeV=0 (F32)
                    //  14 FaBlockBytesK=4  15 FaBlockBytesV=4   <-- shader default is 2
                    //      (f16 KV); ours is f32 KV, so 2 would mis-decode every element
                    //  16 BiasBins=0  17 GQA_TOK=1
                    //
                    // Push: 33 uint32/float in THIS order (flash_attn_base.glsl:47-78).
                    // Names differ from the host struct on purpose - do not "align" them:
                    //   N, KV,
                    //   ne1, ne2, ne3,            // heads, tokens, batch  (our: NH, M, 1)
                    //   neq2, n_kv_cache,         // q-heads-token count, K head count
                    //   nek2, nek3, nev2, nev3,   // K/V dims
                    //   nem1, nem2, nem3,         // mask dims (our: M, 1, 1)
                    //   nb01, nb02, nb03,         // Q strides  (our: NH*HD, HD*4, 0)
                    //   nb11, nb12, nb13,         // K strides  (our: NKV*HD/4, HD*4, 0)
                    //   nb21, nb22, nb23,         // V strides  (same as K)
                    //   scale, max_bias, logit_softcap,
                    //   mask_n_head_log2, m0, m1,
                    //   gqa_ratio, split_kv, k_num
                    //
                    // Bindings: 8 (Q, K, V, mask, S, O=OV4, MO, KI) - ours passes 6, so a
                    // mismatch here fails at pipeline creation (loud, not silent).
                    // Gate before default: Q4FA_UPSTREAM=1 with {63,64,65,128,1024} all at
                    // 6.7e-06. Until then Q4FA_OFF=1 (780.6 tok/s) is the correct path.
                    // -------------------------------------------------------------------
                    const uint32_t fa_br = 64;
                    const uint32_t nh_pow2 = 1u << (31u - (uint32_t)__builtin_clz(NH));
                    vk::Dispatch d; d.p = &pipe["fa_cm2"];
                    d.args = {vk::Arg::B(pf_qq), vk::Arg::B(kcache[il]), vk::Arg::B(vcache[il]), vk::Arg::B(pf_famask), vk::Arg::B(pf_qq), vk::Arg::B(pf_attnout),
                              vk::Arg::V(M), vk::Arg::V(fa_kv),
                              vk::Arg::V(NH), vk::Arg::V(M), vk::Arg::V(1u),
                              vk::Arg::V(NH), vk::Arg::V(1u),
                              vk::Arg::V(NKV), vk::Arg::V(1u),
                              vk::Arg::V(NKV), vk::Arg::V(1u),
                              vk::Arg::V(M), vk::Arg::V(1u), vk::Arg::V(1u),
                              vk::Arg::V(NH * HD), vk::Arg::V(HD * 4), vk::Arg::V(0u),
                              vk::Arg::V(NKV * HD / 4), vk::Arg::V(HD * 4), vk::Arg::V(0u),
                              vk::Arg::V(NKV * HD / 4), vk::Arg::V(HD * 4), vk::Arg::V(0u),
                              vk::Arg::V(1.0f / 16.0f), vk::Arg::V(0.0f), vk::Arg::V(0.0f),
                              vk::Arg::V((1u << 16) | nh_pow2), vk::Arg::V(1.0f), vk::Arg::V(1.0f),
                              vk::Arg::V(1u), vk::Arg::V(fa_kv), vk::Arg::V(1u)};
                    d.grid[0] = (M + fa_br - 1) / fa_br; d.grid[1] = NH; d.tg[0] = 128; run1(d);
                    if (std::getenv("Q4FA_UPSTREAM")) {  // leg212: ported upstream FA, 33-field push
                        static vk::Buffer faki{};
                        if (!faki.bytes) {  // leg212 DIAG: zeroed KV-index buffer (rows -> 0).
                            // We were aliasing pf_attnout here = arbitrary floats read as indices.
                            faki = ctx.alloc((size_t)M * 4 + 65536); memset(faki.as<void>(), 0, faki.bytes); }
                        fprintf(stderr, "fa_up: M=%u o=%zu bytes need=%zu nn=%zu q=%zu k=%zu m=%zu\n",
                                M, (size_t)pf_attnout.bytes, (size_t)M*NH*HD*4, (size_t)NH*HD*4,
                                (size_t)pf_qq.bytes, (size_t)kcache[il].bytes, (size_t)pf_famask.bytes);
                        vk::Dispatch u; u.p = &pipe["fa_up"];
                        u.args = {vk::Arg::B(pf_qq), vk::Arg::B(kcache[il]), vk::Arg::B(vcache[il]), vk::Arg::B(pf_famask),
                                  vk::Arg::B(pf_qq), vk::Arg::B(pf_attnout), vk::Arg::B(pf_famask), vk::Arg::B(faki),
                                  vk::Arg::B(faki), vk::Arg::B(faki),  // 8,9 BT/BI: zeroed too
                                  vk::Arg::V(M), vk::Arg::V(fa_kv),
                                  vk::Arg::V(M), vk::Arg::V(NH), vk::Arg::V(1u),
                                  vk::Arg::V(NH), vk::Arg::V(fa_kv), vk::Arg::V(NKV), vk::Arg::V(1u), vk::Arg::V(NKV), vk::Arg::V(1u),
                                  vk::Arg::V(M), vk::Arg::V(1u), vk::Arg::V(1u),
                                  vk::Arg::V(NH * HD), vk::Arg::V(HD * 4), vk::Arg::V(0u),
                                  vk::Arg::V(NKV * HD / 4), vk::Arg::V(HD * 4), vk::Arg::V(0u),
                                  vk::Arg::V(NKV * HD / 4), vk::Arg::V(HD * 4), vk::Arg::V(0u),
                                  vk::Arg::V(0.08838834764831845f), vk::Arg::V(0.0f), vk::Arg::V(0.0f),
                                  vk::Arg::V(0u), vk::Arg::V(1.0f), vk::Arg::V(1.0f),
                                  vk::Arg::V(NH / NKV), vk::Arg::V(1u), vk::Arg::V(1u)};
                        u.grid[0] = (M + fa_br - 1) / fa_br; u.grid[1] = NH; u.tg[0] = 128; run1(u); }


                    vk::Dispatch dg; dg.p = &pipe["qsa_gate"];  // sigmoid gate (was qsa_attn epilogue)
                    dg.args = {vk::Arg::B(pf_gt), vk::Arg::B(pf_attnout), vk::Arg::V(M * NH * HD)};
                    dg.grid[0] = (M * NH * HD + 255) / 256; dg.tg[0] = 256; run1(dg);
                } }
            const q4gguf::Tensor* to = T(blk(il, "attn_output.weight"));
            gemm_b(DW(blk(il, "attn_output.weight")), to->type, pf_attnout, pf_block, NH * HD, NE, 1.0f, 0, 0, 0, M);
        }
        {   vk::Dispatch d; d.p = &pipe["hc_combine"];
            d.args = {vk::Arg::B(pf_streams), vk::Arg::B(pf_block), vk::Arg::B(pf_inject),
                      vk::Arg::V(NE), vk::Arg::V(HC), vk::Arg::V(HC * NE)};
            d.grid[0] = (HID + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
        flush();
        if (pending.size() > 8) drain_except_last();  // leg155: throttle only; per-set waits at staging sites

        if (std::getenv("PF_PHASE")) { auto nw = std::chrono::steady_clock::now(); pf_attn_s += std::chrono::duration<double>(nw - pf_mark).count(); pf_mark = nw; }
        // ---- ffn half ----
        hc_mix_b(blk(il, "hc_ffn_norm.weight"), blk(il, "hc_ffn_down_inject.weight"),
                 blk(il, "hc_ffn_up.weight"), false, M);
        const q4gguf::Tensor* tr = T(blk(il, "ffn_gate_inp.weight"));
        uint32_t gty; const vk::Buffer& gw = W8(blk(il, "ffn_gate_inp.weight"), gty, tr->type);
        gemm_b(gw, gty, pf_mixed, pf_logits, NE, NEXP, 1.0f, 0, 0, 0, M);
        if (std::getenv("PF_PHASE")) pf_mark2(1);
        {   vk::Dispatch d; d.p = &pipe["moe_route"];
            d.args = {vk::Arg::B(pf_logits), vk::Arg::B(pf_idx), vk::Arg::B(pf_wsel), vk::Arg::V(NEXP), vk::Arg::V(KUSE)};
            d.grid[0] = 1; d.grid[2] = M; d.tg[0] = 256; run1(d); }
        {   vk::Dispatch d; d.p = &pipe["fill_zero"];  // pf_block wacc accumulator zero (leg59: GPU, no sync)
            d.args = {vk::Arg::B(pf_block), vk::Arg::V(M * NE / 4)};
            d.grid[0] = (M * NE / 4 + 255) / 256; d.tg[0] = 256; run1(d); }
        if (std::getenv("PF_PHASE")) pf_mark2(2);
        {
            const q4gguf::Tensor* tg_all = T(blk(il, "ffn_gate_exps.weight"));
            const q4gguf::Tensor* tu_all = T(blk(il, "ffn_up_exps.weight"));
            const q4gguf::Tensor* td_all = T(blk(il, "ffn_down_exps.weight"));
            const size_t ebg = (size_t)tg_all->nbytes / NEXP, ebu = (size_t)tu_all->nbytes / NEXP,
                         ebd = (size_t)td_all->nbytes / NEXP;
            auto stage = [&](vk::Buffer& dst, const q4gguf::Tensor* t, size_t rowb, uint32_t e) {
                std::memcpy(dst.ptr, (const uint8_t*)shard_base[t->shard] + t->file_off + (size_t)e * rowb, rowb);
            };
            // Grouped experts (leg45): one batched MMV per expert over its
            // gathered token rows; dn scattered into pf_ednall for batched wacc.
            // Expert-sorted segmented experts (leg55): counting-sort picks by
            // expert (groups padded to 16 rows), ONE batched MMV per matmul
            // over expert-major rows -> same-expert weights stay L2-hot.
            const uint32_t NP = M * KUSE;
            const uint32_t NPpad = NP + 3840;  // row bound: real padded total <= NP + 15*256
            const uint32_t nent_b = NP / 16 + 256;  // slice-entry bound
            {   vk::Dispatch d; d.p = &pipe["fill_zero"];
                d.args = {vk::Arg::B(pf_cnt), vk::Arg::V(64u)};
                d.grid[0] = 1; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["fill_zero"];
                d.args = {vk::Arg::B(pf_gtab), vk::Arg::V(nent_b)};
                d.grid[0] = (nent_b + 255) / 256; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["sort_hist"];
                d.args = {vk::Arg::B(pf_idx), vk::Arg::B(pf_cnt), vk::Arg::V(NP)};
                d.grid[0] = (NP + 255) / 256; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["sort_scan"];
                d.args = {vk::Arg::B(pf_cnt), vk::Arg::B(pf_cur), vk::Arg::B(pf_pst), vk::Arg::B(pf_gtab), vk::Arg::B(pf_nmeta)};
                d.grid[0] = 1; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["sort_scatter"];
                d.args = {vk::Arg::B(pf_idx), vk::Arg::B(pf_cur), vk::Arg::B(pf_eorder), vk::Arg::B(pf_osc), vk::Arg::B(pf_tokof), vk::Arg::V(NP), vk::Arg::V(KUSE)};
                d.grid[0] = (NP + 255) / 256; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["sort_pad"];
                d.args = {vk::Arg::B(pf_cnt), vk::Arg::B(pf_pst), vk::Arg::B(pf_tokof), vk::Arg::B(pf_osc), vk::Arg::B(pf_eorder), vk::Arg::B(pf_nmeta), vk::Arg::V(NPpad)};
                d.grid[0] = 1; d.tg[0] = 256; run1(d); }
            const bool cm2dn = cm2_on && !std::getenv("Q4CM2IQ") && !std::getenv("PF_GEMV") && td_all->type == 17;
            const bool cm2gu16 = cm2dn && !std::getenv("Q4CM2GU_OFF") && tg_all->type == 16 && tu_all->type == 16;  // leg188/190: GU16 cm2 default-on (leg190 A/B); Q4CM2GU_OFF=1 disables GU cm2
            const bool cm2dn2 = cm2_on && !std::getenv("Q4CM2IQ") && !std::getenv("PF_GEMV") && td_all->type == 22;
            const bool cm2gu17 = cm2dn2 && !std::getenv("Q4CM2GU_OFF") && tg_all->type == 17 && tu_all->type == 17;  // leg190: GU17 cm2 (il24-31) default-on
            const bool cm2dn3 = cm2_on && !std::getenv("Q4CM2IQ") && !std::getenv("PF_GEMV") && td_all->type == 18;  // leg191: DN18 cm2 (il32-39)
            const bool cm2gu22 = cm2dn3 && !std::getenv("Q4CM2GU_OFF") && tg_all->type == 22 && tu_all->type == 22;  // leg191: GU22 cm2 (il32-39)
            const bool cm2gu = cm2gu16 || cm2gu17 || cm2gu22;
            const bool res_layer = layer_res(il);  // leg199 (false when arena empty)
            const int gu_slot = cm2gu16 ? 16 : cm2gu22 ? 22 : 17;  // leg191: 16=iq2xxs_b 17=iq2b 22=iq2s_b  // leg189: DN22 cm2 (il24-31)  // leg188: GU16 cm2 (24 layers) DEFAULT-OFF (TG saves 46ms/2pass GPU but wall wash: host-staging-bound regime; Q4CM2GU_ON=1 enables)  // leg187: cm2_iq2b DN-only grouped IQ2_XS (24 layers il0-23; GU/DN types always differ in this GGUF so all-17 never fires — measured). GU stays incumbent 16-layout; DN reads 16-layout X via xstart16, writes 32-layout via ystart32.
            const uint32_t NP32B = NP + 7936;  // leg187: 32-layout row bound (pad <=31/expert)
            static const uint32_t CM2TN = std::getenv("Q4CM2TN") ? (uint32_t)atoi(std::getenv("Q4CM2TN")) : 64;  // leg192 sweep
            static const uint32_t CM2TK = std::getenv("Q4CM2TK") ? (uint32_t)atoi(std::getenv("Q4CM2TK")) : 128;  // leg192 sweep; leg201 default 128 (interleaved 713.5 vs 699.3)
            static const uint32_t CM2TN_GU = std::getenv("Q4CM2TN_GU") ? (uint32_t)atoi(std::getenv("Q4CM2TN_GU")) : CM2TN;  // leg200 per-side sweep
            static const uint32_t CM2TK_GU = std::getenv("Q4CM2TK_GU") ? (uint32_t)atoi(std::getenv("Q4CM2TK_GU")) : CM2TK;
            static const uint32_t CM2TN_DN = std::getenv("Q4CM2TN_DN") ? (uint32_t)atoi(std::getenv("Q4CM2TN_DN")) : CM2TN;
            static const uint32_t CM2TK_DN = std::getenv("Q4CM2TK_DN") ? (uint32_t)atoi(std::getenv("Q4CM2TK_DN")) : CM2TK;
            auto bb_of = [](int s2) { return s2 == 16 ? 66u : s2 == 22 ? 82u : s2 == 18 ? 98u : 74u; };  // leg199 block bytes by slot
            auto cm2iq_gemm = [&](vk::Buffer& Ws, vk::Buffer& Yb, uint32_t N, uint32_t K, uint32_t MX, uint32_t tag, int lib_slot, uint32_t rb, uint32_t sb, uint32_t tn, uint32_t tk, int mr_kind = -1, int mr_il = -1, int mr_set = 0) {  // leg199 rb/sb + leg200 tiles; leg204 mr_kind>=0: arena split dispatch (mode1 resident half + mode2 stage)
                const std::array<uint32_t, 8> key{NP32B, N, K, 32u, tn, MX, tag, N + tk * 1048576u};  // leg200: key[4]=tn, key[7]=N+tk<<20 (tk distinguishes pipelines)  // leg188: key[5]=MX, key[6]=type tag (16 GU-xxs, 17 DN-xs16, 117 DN-xs32)
                auto pit = cm2_pipes.find(key);
                if (pit == cm2_pipes.end()) {
                    int& libref = (lib_slot == 16) ? cm2_lib_iq2xxs : (lib_slot == 22) ? cm2_lib_iq2s : (lib_slot == 18) ? cm2_lib_iq3xxs : cm2_lib_iq2b;  // leg188/189
                    const char* kname = (lib_slot == 16) ? "cm2_iq2xxs_b" : (lib_slot == 22) ? "cm2_iq2s_b" : (lib_slot == 18) ? "cm2_iq3xxs_b" : "cm2_iq2b";
                    if (libref < 0) libref = ctx.compile({(lib_slot == 16) ? "cm2_iq2xxs_b.comp" : (lib_slot == 22) ? "cm2_iq2s_b.comp" : (lib_slot == 18) ? "cm2_iq3xxs_b.comp" : "cm2_iq2b.comp"});
                    vk::Constants cst; cst.u(0, NP32B).u(1, N).u(2, K).u(3, 32).u(4, tn).u(5, tk).u(7, N).u(9, MX).u(10, (tag == 117u || tag == 122u || tag == 118u) ? 0u : 1u);  // leg191 tag118 too  // leg190: DN117/DN122 read .z (32-layout in)  // leg188: spec10 XSEL — DN117 reads .z(32-layout in), GU16/DN17/DN22 read .w(16-layout in)
                    pit = cm2_pipes.emplace(key, ctx.pipeline(libref, kname, cst)).first;
                }
                if (mr_kind >= 0 && res_layer) {  // leg204: two dispatches, disjoint slice sets (mode filter in kernel)
                    const bool hi = mr_il >= arena_split;
                    const uint32_t rbb = (uint32_t)((res_off[mr_il][mr_kind] - (hi ? arena_hi_base : 0)) / bb_of(lib_slot));
                    vk::Dispatch d1; d1.p = &pit->second;
                    d1.args = {vk::Arg::B(hi ? exp_arena_hi : exp_arena_lo), vk::Arg::B(pf_xt32), vk::Arg::B(Yb), vk::Arg::B(pf_gtab32), vk::Arg::B(pf_nmeta32), vk::Arg::V(rbb), vk::Arg::V(0u), vk::Arg::V(1u)};  // leg204: resident-only (mode1)
                    d1.grid[0] = N / tn; d1.grid[1] = 256 + NP / 32; d1.tg[0] = 256; run1(d1);
                    vk::Dispatch d2; d2.p = &pit->second;
                    d2.args = {vk::Arg::B(exp_arena_stage), vk::Arg::B(pf_xt32), vk::Arg::B(Yb), vk::Arg::B(pf_gtab32), vk::Arg::B(pf_nmeta32), vk::Arg::V(0u), vk::Arg::V((uint32_t)((arena_stage_off[mr_set] + arena_soff[mr_kind]) / bb_of(lib_slot))), vk::Arg::V(2u)};  // leg204: stage-only (mode2)
                    d2.grid[0] = N / tn; d2.grid[1] = 256 + NP / 32; d2.tg[0] = 256; run1(d2);
                    return;
                }
                vk::Dispatch d; d.p = &pit->second;
                d.args = {vk::Arg::B(Ws), vk::Arg::B(pf_xt32), vk::Arg::B(Yb), vk::Arg::B(pf_gtab32), vk::Arg::B(pf_nmeta32), vk::Arg::V(rb), vk::Arg::V(sb), vk::Arg::V(0u)};  // leg199 PC bases; leg204 mode=0
                d.grid[0] = N / tn; d.grid[1] = 256 + NP / 32; d.tg[0] = 256; run1(d);  // leg188: grid.y = slices32 bound (256 + NP/32); nmeta32 guard inside exits empties
            };
            if (cm2dn || cm2dn2 || cm2dn3) {  // leg187/189/191: sort32 tables now (segment A tape); DN consumes in segment B
                vk::Dispatch d; d.p = &pipe["sort32"];
                d.args = {vk::Arg::B(pf_cnt), vk::Arg::B(pf_pst), vk::Arg::B(pf_osc), vk::Arg::B(pf_tokof), vk::Arg::B(pf_gtab32), vk::Arg::B(pf_osc32), vk::Arg::B(pf_tok32), vk::Arg::B(pf_nmeta32), vk::Arg::V(NP32B), vk::Arg::V((uint32_t)(FF * NE / 256)), vk::Arg::V(cm2gu ? 1u : 0u), vk::Arg::V(res_layer ? (uint32_t)resmod : 0u)};  // leg188 x32 + leg199 resmod
                d.grid[0] = 1; d.tg[0] = 256; run1(d); }
            if (true) { vk::Dispatch d; d.p = &pipe["gather_idx_rows"];  // leg187: GU always incumbent 16-layout gather
                d.args = {vk::Arg::B(pf_mixed), vk::Arg::B(pf_tokof), vk::Arg::B(pf_gx), vk::Arg::V(NE)};
                d.grid[0] = (NE / 4 + 255) / 256; d.grid[1] = NPpad; d.tg[0] = 256; run1(d); }
            if (std::getenv("PF_PHASE")) pf_mark2(3);
            const bool pf_exact = std::getenv("PF_GEMV") != nullptr;
            auto q8act_x = [&](vk::Buffer& Xb, uint32_t K, uint32_t xs) {
                vk::Dispatch d; d.p = &pipe["q8_act"];
                d.args = {vk::Arg::B(Xb), vk::Arg::B(pf_Ae), vk::Arg::B(pf_SXe), vk::Arg::B(pf_SUM), vk::Arg::V(K), vk::Arg::V(xs)};
                d.grid[0] = NPpad; d.tg[0] = 64; run1(d);
            };
            const char* gu_kern = tg_all->type == 16 ? "iq2xxs_gemm" : tg_all->type == 17 ? "iq2xs_gemm" : "iq2s_gemm";
            const char* dn_kern = td_all->type == 17 ? "iq2xs_gemm" : td_all->type == 22 ? "iq2s_gemm" : "iq3xxs_gemm";
            auto gemm_all = [&](const char* kern, vk::Buffer& Ws, vk::Buffer& Yb,
                                uint32_t N, uint32_t K) {
                const uint32_t gx = (N + 127) / 128;
                vk::Dispatch d; d.p = &pipe[kern];
                d.args = {vk::Arg::B(Ws), vk::Arg::B(pf_Ae), vk::Arg::B(pf_SXe), vk::Arg::B(Yb), vk::Arg::B(pf_gtab),
                          vk::Arg::V(N), vk::Arg::V(K)};
                d.grid[0] = gx; d.grid[1] = 1; d.grid[2] = nent_b; d.tg[0] = 256; run1(d);
            };
            pf_wait_dma(il % pfsets);  // leg142
            if (cm2gu) {  // leg188: act_f16t2(pf_gx 16-layout) + cm2_iq2xxs_b GU x2 into 32-layout outs (MX=NPpad in, NP32B out)
                if (!pf_egu32.bytes) { pf_egu32 = A((size_t)(M * KUSE + 7936) * FF); pf_euu32 = A((size_t)(M * KUSE + 7936) * FF); }  // leg188 lazy (see alloc note)
                vk::Dispatch dq; dq.p = &pipe["act_f16t2"];
                dq.args = {vk::Arg::B(pf_gx), vk::Arg::B(pf_xt32), vk::Arg::V(NPpad), vk::Arg::V(NE), vk::Arg::V(NE)};
                dq.grid[0] = (NE + 31) / 32; dq.grid[1] = (NPpad + 31) / 32; dq.tg[0] = 256; run1(dq);
                cm2iq_gemm(res_layer ? exp_arena_lo : pf_expg[il % pfsets], pf_egu32, FF, NE, NPpad, (uint32_t)gu_slot, gu_slot, 0u, 0u, CM2TN_GU, CM2TK_GU, 0, il, il % pfsets);  // leg190+199+200; leg204 split via mr params
                cm2iq_gemm(res_layer ? exp_arena_lo : pf_expu[il % pfsets], pf_euu32, FF, NE, NPpad, (uint32_t)gu_slot, gu_slot, 0u, 0u, CM2TN_GU, CM2TK_GU, 1, il, il % pfsets);  // leg199+200+204
            } else if (pf_exact) {
            if (!pf_egu.bytes) pf_egu = A((size_t)(M * KUSE + 4096) * FF);  // leg204 lazy
            if (!pf_euu.bytes) pf_euu = A((size_t)(M * KUSE + 4096) * FF);  // leg204 lazy (full-size for incumbent GU)
            gemv_x(pf_expg[il % pfsets], pf_gx, pf_egu, tg_all->type, NE, FF, NPpad, (uint32_t)ebg, NE, 0, 0, &pf_eorder);
            gemv_x(pf_expu[il % pfsets], pf_gx, pf_euu, tu_all->type, NE, FF, NPpad, (uint32_t)ebu, NE, 0, 0, &pf_eorder);
            } else {
                if (!pf_egu.bytes) pf_egu = A((size_t)(M * KUSE + 4096) * FF);  // leg204 lazy
                if (!pf_euu.bytes) pf_euu = A((size_t)(M * KUSE + 4096) * FF);  // leg204 lazy
                q8act_x(pf_gx, NE, NE);
                gemm_all(gu_kern, pf_expg[il % pfsets], pf_egu, FF, NE);
                gemm_all(gu_kern, pf_expu[il % pfsets], pf_euu, FF, NE);
            }
            const bool silu_fused = cm2gu && (cm2dn || cm2dn2 || cm2dn3) && std::getenv("Q4SILU_TPOSE");  // leg194: silu_tpose replaces silu_mul+DN act -- probe 1.22x but in-situ wash/slightly worse (635-638 vs 641.9) -> OPT-IN only
            if (!silu_fused) {   vk::Dispatch d; d.p = &pipe["silu_mul"];  // leg188: cm2gu silus 32-layout outs
                d.args = {vk::Arg::B(cm2gu ? pf_egu32 : pf_egu), vk::Arg::B(cm2gu ? pf_euu32 : pf_euu), vk::Arg::V(FF * (cm2gu ? NP32B : NPpad))};
                d.grid[0] = (FF * (cm2gu ? NP32B : NPpad) + 255) / 256; d.tg[0] = 256; run1(d); }
            if (pf_dma2) { ctx.set_pre_wait(ctx.xfer_event(il % pfsets)); flush(); }  // leg157: segment A (GU+silu) waits GU DMA at tape head
            if (il + 1 < nlay) { if (!pf_nodrain) wait_set((il + 1) % pfsets); stage_dn(il + 1, (il + 1) % pfsets); }  // leg79: overlaps attn/mix/gu GPU work; leg155 per-set wait
            pf_wait_dma(il % pfsets);  // leg142
            if (cm2dn || cm2dn2 || cm2dn3) {  // leg187/188/189/191: act_f16t2(pf_egu[32] per cm2gu) + cm2_iq2{b,s} DN into pf_gx32; MX follows input layout
                const uint32_t dnrows = cm2gu ? NP32B : NPpad;
                if (silu_fused) { vk::Dispatch dq; dq.p = &pipe["silu_tpose"];  // leg194
                    dq.args = {vk::Arg::B(pf_egu32), vk::Arg::B(pf_euu32), vk::Arg::B(pf_xt32), vk::Arg::V(dnrows), vk::Arg::V(FF)};
                    dq.grid[0] = (FF + 31) / 32; dq.grid[1] = (dnrows + 31) / 32; dq.tg[0] = 256; run1(dq);
                } else { vk::Dispatch dq; dq.p = &pipe["act_f16t2"];
                dq.args = {vk::Arg::B(cm2gu ? pf_egu32 : pf_egu), vk::Arg::B(pf_xt32), vk::Arg::V(dnrows), vk::Arg::V(FF), vk::Arg::V(FF)};
                dq.grid[0] = (FF + 31) / 32; dq.grid[1] = (dnrows + 31) / 32; dq.tg[0] = 256; run1(dq); }
                cm2iq_gemm(res_layer ? exp_arena_lo : pf_expd[il % pfsets], pf_gx32, NE, FF, dnrows, cm2dn ? (cm2gu16 ? 117u : 17u) : cm2dn2 ? (cm2gu17 ? 122u : 22u) : (cm2gu22 ? 118u : 18u), cm2dn ? 17 : cm2dn2 ? 22 : 18, 0u, 0u, CM2TN_DN, CM2TK_DN, 2, il, il % pfsets);  // leg189-191+199+200+204 split
            } else if (pf_exact) {
            if (!pf_egu.bytes) pf_egu = A((size_t)(M * KUSE + 4096) * FF);  // leg204 lazy (mixed cm2gu/cm2dn-off)
            if (!pf_edn2.bytes) pf_edn2 = A((size_t)(M * KUSE + 4096) * NE * 4);  // leg202 lazy
            gemv_x(pf_expd[il % pfsets], pf_egu, pf_edn2, td_all->type, FF, NE, NPpad, (uint32_t)ebd, FF, 0, 0, &pf_eorder);
            } else {
                if (!pf_egu.bytes) pf_egu = A((size_t)(M * KUSE + 4096) * FF);  // leg204 lazy (mixed)
                if (!pf_edn2.bytes) pf_edn2 = A((size_t)(M * KUSE + 4096) * NE * 4);  // leg202 lazy
                q8act_x(pf_egu, FF, FF);
                gemm_all(dn_kern, pf_expd[il % pfsets], pf_edn2, NE, FF);
            }
            {   vk::Dispatch d; d.p = &pipe["scatter_rows"];  // leg187: cm2iq scatters 32-layout DN out via osc32
                d.args = {vk::Arg::B((cm2dn || cm2dn2 || cm2dn3) ? pf_gx32 : pf_edn2), vk::Arg::B((cm2dn || cm2dn2 || cm2dn3) ? pf_osc32 : pf_osc), vk::Arg::B(pf_ednall), vk::Arg::V(NE)};
                d.grid[0] = (NE / 4 + 255) / 256; d.grid[1] = (cm2dn || cm2dn2 || cm2dn3) ? NP32B : NPpad; d.tg[0] = 256; run1(d); }  // leg189: NP32B rows for cm2dn2 too
            {   vk::Dispatch d; d.p = &pipe["wacc"];
                d.args = {vk::Arg::B(pf_block), vk::Arg::B(pf_ednall), vk::Arg::B(pf_wsel), vk::Arg::V(NE), vk::Arg::V(KUSE)};
                d.grid[0] = (NE + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
        }
                if (std::getenv("PF_PHASE")) pf_mark2(4);
        {   // shared expert
            {   vk::Dispatch d; d.p = &pipe["dot1_sig"];
                d.args = {vk::Arg::B(DW(blk(il, "ffn_gate_inp_shexp.weight"))), vk::Arg::B(pf_mixed),
                          vk::Arg::B(pf_sg), vk::Arg::V(NE), vk::Arg::V(NE)};
                d.grid[0] = 1; d.grid[2] = M; d.tg[0] = 256; run1(d); }
            const q4gguf::Tensor* tg = T(blk(il, "ffn_gate_shexp.weight"));
            gemm_b(DW(blk(il, "ffn_gate_shexp.weight")), tg->type, pf_mixed, pf_egs, NE, FF, 1.0f, 0, 0, 0, M);
            const q4gguf::Tensor* tu = T(blk(il, "ffn_up_shexp.weight"));
            if (!pf_euu.bytes) pf_euu = A((size_t)M * FF);  // leg204 lazy small (shexp slice only; incumbent GU allocs full above)
            gemm_b(DW(blk(il, "ffn_up_shexp.weight")), tu->type, pf_mixed, pf_euu, NE, FF, 1.0f, 0, 0, 0, M);
            // NOTE: pf_euu reused as shexp-up scratch [M][FF] slice 0 (experts done)
            {   vk::Dispatch d; d.p = &pipe["silu_mul"];
                d.args = {vk::Arg::B(pf_egs), vk::Arg::B(pf_euu), vk::Arg::V(FF)};
                d.grid[0] = (FF + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
            const q4gguf::Tensor* td = T(blk(il, "ffn_down_shexp.weight"));
            gemm_b(DW(blk(il, "ffn_down_shexp.weight")), td->type, pf_egs, pf_edns, FF, NE, 1.0f, 0, 0, 0, M);
            {   vk::Dispatch d; d.p = &pipe["wacc"];
                d.args = {vk::Arg::B(pf_block), vk::Arg::B(pf_edns), vk::Arg::B(pf_sg), vk::Arg::V(NE), vk::Arg::V(1u)};
                d.grid[0] = (NE + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
        }
        {   vk::Dispatch d; d.p = &pipe["hc_combine"];
            d.args = {vk::Arg::B(pf_streams), vk::Arg::B(pf_block), vk::Arg::B(pf_inject),
                      vk::Arg::V(NE), vk::Arg::V(HC), vk::Arg::V(HC * NE)};
            d.grid[0] = (HID + 255) / 256; d.grid[2] = M; d.tg[0] = 256; run1(d); }
        if (std::getenv("PF_PHASE")) { auto nw = std::chrono::steady_clock::now(); pf_exp_s += std::chrono::duration<double>(nw - pf_mark).count(); pf_mark = nw; }
        if (pf_dma2) ctx.set_pre_wait(ctx.xfer_event(pfsets + (il % pfsets)));  // leg157: segment B (DN...) waits DN DMA
        flush();
        if (!pending.empty()) set_seg_seq[il % pfsets] = (int64_t)pending.back().seq;  // leg155: this segment consumed set[il]
        // Leg77c: stage next layer NOW. ffn(il) tape is newest pending and
        // keeps running (~19ms) during the 21ms memcpy; drain_except_last
        // waits attn(il) (set[(il+1)%2] last read by ffn(il-1), drained at
        // the mid-layer drain). Safe: ffn(il) reads set[il%2], not the target.
        if (il + 1 < nlay) { if (!pf_nodrain) wait_set((il + 1) % pfsets); stage_gu(il + 1, (il + 1) % pfsets); }  // leg79: dn staged mid-next-layer; leg155 per-set wait (was drain_except_last)
    }

    pos += M;
    if (nlay != 40) { flushsync(); return -1; }
    // head: hc_mix(head) batched -> pf_mixed; logits+argmax per token
    hc_mix_b("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", true, M);
    if (std::getenv("PF_TRACE")) {
        flushsync();
        const float* mx = pf_mixed.as<float>();
        for (uint32_t t = 0; t < M; ++t)
            std::fprintf(stderr, "pftrace head tok%u mixed0=%g mixed1=%g\n", t, mx[(size_t)t * NE], mx[(size_t)t * NE + 1]);
    }
    const uint32_t ROWS = 248320;
    const uint32_t tiles = q5k_pk ? (ROWS + 15) / 16 : (ROWS + 7) / 8;  // leg151
    if (std::getenv("PF_GEMV")) {  // exact head for the bit-exact gate pass (leg54)
        for (uint32_t t = 0; t < M; ++t) {
            {   vk::Dispatch d; d.p = &pipe[q5k_pk ? "q5k_logits_pk" : "q5k_logits"];
                d.args = {vk::Arg::B(DWd("output.weight", 13)), vk::Arg::B(pf_mixed, (size_t)t * NE * 4),
                          vk::Arg::B(pval), vk::Arg::B(pidx), vk::Arg::V(NE), vk::Arg::V(ROWS)};
                d.grid[0] = tiles; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["argmax_reduce"];
                d.args = {vk::Arg::B(pval), vk::Arg::B(pidx), vk::Arg::B(outidx), vk::Arg::B(outval), vk::Arg::V(tiles)};
                d.grid[0] = 1; d.tg[0] = 256; run1(d); }
            flushsync();
            pf_argmax.push_back((int)outidx.as<uint32_t>()[0]);
        }
    } else if (cm2_on && !std::getenv("Q4CM2Q5") && M % 128 == 0 && ROWS % 64 == 0 && NE % 256 == 0) {  // leg179: cm2 Q5_K lm_head (probe 12.35 TFLOPS vs q5_gemm 5.6)
        const uint32_t DTK5 = std::getenv("Q4DENSE_TK") ? (uint32_t)atoi(std::getenv("Q4DENSE_TK")) : 64;  // leg201 default (interleaved 703 vs TK256 677; 32/64/128 wash)
        const uint32_t HEADCHUNK = 128;  // leg205: 128-row lm_head chunks (TILE_M=128; frees 127MiB heap0 vs 256, RES3 +~5 tok/s interleaved, RES2 662->736)
        const std::array<uint32_t, 8> key = {M, ROWS, NE, HEADCHUNK, 64, DTK5, 0, ROWS};
        auto itp = cm2_pipes.find(key);
        if (itp == cm2_pipes.end()) {
            if (cm2_lib < 0) cm2_lib = ctx.compile({"cm2_q5k.comp"});
            vk::Constants cst; cst.u(0, M).u(1, ROWS).u(2, NE).u(3, HEADCHUNK).u(4, 64).u(5, DTK5).u(7, ROWS);  // leg201
            itp = cm2_pipes.emplace(key, ctx.pipeline(cm2_lib, "cm2_q5k", cst)).first;
        }
        if (!act16t.bytes) act16t = ctx.alloc((size_t)8 << 20);  // leg182: fixed-size, never realloc (see gemm_b)
        if (!pf_headlog.bytes) pf_headlog = ctx.alloc_device((size_t)HEADCHUNK * ROWS * 4);  // leg204: fixed chunk buffer, never realloc (leg182 rule)
        for (uint32_t c0 = 0; c0 < M; c0 += HEADCHUNK) {  // leg204: chunked lm_head (full-M logits freed 254MiB heap0 for arena); per-chunk act transpose into act16t base (B-offset into cm2 kernel measured wrong)
            {   vk::Dispatch dq; dq.p = &pipe["act_f16t2"];
                dq.args = {vk::Arg::B(pf_mixed, (size_t)c0 * NE * 4), vk::Arg::B(act16t), vk::Arg::V(M), vk::Arg::V(NE), vk::Arg::V(NE)};  // leg204: act stride=full M (kernel spec M)
                dq.grid[0] = (NE + 31) / 32; dq.grid[1] = (HEADCHUNK + 31) / 32; dq.tg[0] = 256; run1(dq); }
            vk::Dispatch d; d.p = &itp->second;
            d.args = {vk::Arg::B(DW("output.weight")), vk::Arg::B(act16t), vk::Arg::B(pf_headlog)};
            d.grid[0] = (ROWS + 63) / 64; d.grid[1] = 1; d.tg[0] = 256; run1(d);
            vk::Dispatch da; da.p = &pipe["argmax_rows"];
            da.args = {vk::Arg::B(pf_headlog), vk::Arg::B(pf_outidx, (size_t)c0 * 4), vk::Arg::V(ROWS)};
            da.grid[0] = HEADCHUNK; da.tg[0] = 256; run1(da);
        }
        flushsync();
        for (uint32_t t = 0; t < M; ++t) pf_argmax.push_back((int)pf_outidx.as<uint32_t>()[t]);
    } else {  // GEMM head (leg54): q8_act + q5_gemm + argmax_rows, 3 dispatches
        const uint32_t Mp = (M + 63) / 64 * 64;
        const uint32_t gx = (ROWS + 31) / 32, gy = (Mp + 63) / 64;
        {   vk::Dispatch d; d.p = &pipe["q8_act"];
            d.args = {vk::Arg::B(pf_mixed), vk::Arg::B(pf_A), vk::Arg::B(pf_SX), vk::Arg::B(pf_SUM), vk::Arg::V(NE), vk::Arg::V(NE)};
            d.grid[0] = M; d.tg[0] = 64; run1(d); }
        if (!pf_headlog_full.bytes) pf_headlog_full = ctx.alloc_device((size_t)512 * ROWS * 4);  // leg204 lazy (GEMM-head fallback only; never taken under cm2 default)
        {   vk::Dispatch d; d.p = &pipe["q5_gemm"];
            d.args = {vk::Arg::B(DW("output.weight")), vk::Arg::B(pf_A), vk::Arg::B(pf_SX), vk::Arg::B(pf_headlog_full),
                      vk::Arg::B(pf_SUM),
                      vk::Arg::V(M), vk::Arg::V(Mp), vk::Arg::V(ROWS), vk::Arg::V(NE), vk::Arg::V(gx), vk::Arg::V(ROWS)};
            d.grid[0] = gx; d.grid[1] = gy; d.tg[0] = 256; run1(d); }
        {   vk::Dispatch d; d.p = &pipe["argmax_rows"];
            d.args = {vk::Arg::B(pf_headlog_full), vk::Arg::B(pf_outidx), vk::Arg::V(ROWS)};
            d.grid[0] = M; d.tg[0] = 256; run1(d); }
        flushsync();
        for (uint32_t t = 0; t < M; ++t) pf_argmax.push_back((int)pf_outidx.as<uint32_t>()[t]);
    }
    if (std::getenv("PF_PHASE"))
        std::fprintf(stderr, "pfsub: ffnmix+router=%.2f routeSync+memset=%.2f gather=%.2f experts=%.2f shared+flush=%.2f\n",
                     pf_sub[1], pf_sub[2], pf_sub[3], pf_sub[4], pf_exp_s);
    if (std::getenv("Q4RUN_PROFILE"))
        std::fprintf(stderr, "pfprofile: stage=%.2fs rec=%.2fs sub=%.2fs wait=%.2fs\n",
                     prof_stage_s, prof_rec_s, prof_sub_s, prof_wait_s);
    return pf_argmax.empty() ? -1 : pf_argmax.back();
}

}  // namespace q4run
