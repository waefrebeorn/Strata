// q4_runner.cpp - tape order per wubu_qwen4_layer.c:
//   embed broadcast -> [PLE if L1] -> per layer:
//     hc_mix(attn) -> GDN block | QSA block -> hc_combine(attn inject)
//     -> hc_mix(ffn) -> routed experts + shared expert -> hc_combine
//   head hc_mix -> Q5_K argmax (nlay==40 only)
// Weights: dense tensors uploaded once; 3D expert tensors staged per
// selected expert from the mmap (memcpy into host-visible staging).
#include "q4_runner.h"

#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
    if (exp == 0) b = sign | (frac << 13);
    else if (exp == 31) b = sign | (0xFFu << 23) | (frac << 13);
    else b = sign | ((exp + 112) << 23) | (frac << 13);
    float f; std::memcpy(&f, &b, 4); return f;
}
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

void Runner::gemv(const vk::Buffer& W, const vk::Buffer& X, const vk::Buffer& Y,
                  uint32_t type, uint32_t n_in, uint32_t rows, float scale, size_t woff,
                  size_t xoff, size_t yoff) {
    const char* nm = nullptr;
    switch (type) {
        case 12: nm = "q4k_mv"; break;
        case 16: nm = "iq2xxs_mv"; break;
        case 17: nm = "iq2xs_mv"; break;
        case 22: nm = "iq2s_mv"; break;
        case 18: nm = "iq3xxs_mv"; break;
        case 14: nm = "q6k_mv"; break;
        case 8: nm = "q8_0_mv"; break;
        case 30: nm = "bf16_mv"; break;
        case 0: nm = "f32_mv"; break;
        default: std::fprintf(stderr, "runner: no GEMV for type %u\n", type); return;
    }
    vk::Dispatch d; d.p = &pipe[nm];
    d.args = {vk::Arg::B(W, woff), vk::Arg::B(X, xoff), vk::Arg::B(Y, yoff), vk::Arg::V(n_in), vk::Arg::V(rows)};
    if (type == 8) d.args.push_back(vk::Arg::V(scale));
    if (type == 16 || type == 17 || type == 22 || type == 18) {
        const uint32_t iqbs = type == 16 ? 66 : type == 17 ? 74 : type == 22 ? 82 : 98;
        d.args.push_back(vk::Arg::V(rows * (n_in / 256) * iqbs));  // estr (single expert)
        d.args.push_back(vk::Arg::V(0u));                                // xstride
        d.args.push_back(vk::Arg::V(rows));                              // rows_per
    }
    d.grid[0] = (type == 16 || type == 17 || type == 22 || type == 18) ? (rows + 15) / 16
                    : (type == 12 || type == 14 || type == 8 || type == 0)
                        ? (rows + 7) / 8 : (rows + 255) / 256; d.tg[0] = 256;
    run1(d);
}

void Runner::gemv_b(const vk::Buffer& W, const vk::Buffer& X, const vk::Buffer& Y, uint32_t type,
                    uint32_t n_in, uint32_t rows_per, uint32_t estr, uint32_t xstride) {
    const char* nm = nullptr;
    switch (type) {
        case 16: nm = "iq2xxs_mv"; break;
        case 17: nm = "iq2xs_mv"; break;
        case 22: nm = "iq2s_mv"; break;
        case 18: nm = "iq3xxs_mv"; break;
        default: std::fprintf(stderr, "runner: no batched GEMV for type %u\n", type); return;
    }
    vk::Dispatch d; d.p = &pipe[nm];
    const uint32_t rows = rows_per * KUSE;
    d.args = {vk::Arg::B(W), vk::Arg::B(X), vk::Arg::B(Y), vk::Arg::V(n_in), vk::Arg::V(rows),
              vk::Arg::V(estr), vk::Arg::V(xstride), vk::Arg::V(rows_per)};
    d.grid[0] = (type == 16 || type == 17 || type == 22 || type == 18) ? (rows + 15) / 16 : (rows + 7) / 8; d.tg[0] = 256;
    run1(d);
}

void Runner::hc_mix(const std::string& norm, const std::string& down, const std::string& up, bool head) {
    {   // xn = rmsnorm(streams) * gamma
        if (std::getenv("Q4RUN_TRACE")) {
            const float* gm = DW(norm).as<float>(); const float* st = streams.as<float>();
            std::fprintf(stderr, "trace norm(%s): gamma0=%g gamma1=%g streams0=%g streams2048=%g wbytes=%zu\n",
                         norm.c_str(), gm[0], gm[1], st[0], st[NE], DW(norm).bytes);
        }
        vk::Dispatch d; d.p = &pipe["hc_norm_gamma"];
        d.args = {vk::Arg::B(streams), vk::Arg::B(DW(norm)), vk::Arg::B(xn), vk::Arg::V(NE), vk::Arg::V(EPS)};
        d.grid[0] = HC; d.tg[0] = 256; run1(d);
    }
    const uint32_t drows = head ? LR : LR + HC;
    const q4gguf::Tensor* td = T(down);
    gemv(DW(down), xn, loinj, td->type, HID, drows, 1.0f / (float)HC);
    {   // silu lo in place; inject = tail rows (skipped for head: hc=0)
        vk::Dispatch d; d.p = &pipe["hc_silu_split"];
        d.args = {vk::Arg::B(loinj), vk::Arg::B(inject), vk::Arg::V(LR), vk::Arg::V(head ? 0u : HC)};
        d.grid[0] = (drows + 255) / 256; d.tg[0] = 256; run1(d);
    }
    const q4gguf::Tensor* tu = T(up);
    gemv(DW(up), loinj, gatebuf, tu->type, LR, HID);
    {   // mixed = mean_s xn[s] * sigmoid(gate[s])
        vk::Dispatch d; d.p = &pipe["hc_mix_collapse"];
        d.args = {vk::Arg::B(xn), vk::Arg::B(gatebuf), vk::Arg::B(mixed), vk::Arg::V(NE), vk::Arg::V(HC)};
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
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"q4k_mv.comp", "q6k_mv.comp", "q8_0_mv.comp", "iq2xxs_mv.comp", "iq2xs_mv.comp",
                           "iq2s_mv.comp", "iq3xxs_mv.comp", "bf16_mv.comp", "iq4nl_embed.comp",
                           "q5k_logits.comp", "argmax_reduce.comp", "hc_norm_gamma.comp", "hc_silu_split.comp",
                           "hc_mix_collapse.comp", "hc_combine.comp", "gdn_prep_conv.comp", "gdn_prep_shift.comp",
                           "gdn_prep_l2.comp", "gdn_step.comp", "gdn_norm_gate.comp", "qsa_rope_norm.comp",
                           "qsa_split.comp", "qsa_attn.comp", "kv_store.comp", "moe_route.comp", "silu_mul.comp",
                           "wacc.comp", "dot1_sig.comp", "ple_gate.comp", "ple_bcast.comp", "ple_conv.comp", "f32_mv.comp"});
    const char* names[] = {"q4k_mv", "q6k_mv", "q8_0_mv", "iq2xxs_mv", "iq2xs_mv", "iq2s_mv", "iq3xxs_mv",
                           "bf16_mv", "iq4nl_embed", "q5k_logits", "argmax_reduce", "hc_norm_gamma",
                           "hc_silu_split", "hc_mix_collapse", "hc_combine", "gdn_prep_conv", "gdn_prep_shift",
                           "gdn_prep_l2", "gdn_step", "gdn_norm_gate", "qsa_rope_norm", "qsa_split", "qsa_attn",
                           "kv_store", "moe_route", "silu_mul", "wacc", "dot1_sig", "ple_gate", "ple_bcast", "ple_conv", "f32_mv"};
    for (auto* n : names) pipe[n] = ctx.pipeline(lib, n);

    auto A = [&](size_t floats) { return ctx.alloc(floats * 4); };
    streams = A(HID); xn = A(HID); loinj = A(LR + HC); gatebuf = A(HID);
    mixed = A(NE); inject = A(HC); block = A(NE);
    qkvz = A(CONVD + VD); qkv = A(CONVD); zbuf = A(VD); ba = A(2 * NVH);
    ybuf = A(VD); yout = A(VD);
    qg = A(NH * 2 * HD); qq = A(NH * HD); gtbuf = A(NH * HD);
    kbuf = A(NKV * HD); vbuf = A(NKV * HD); attnout = A(NH * HD);
    logits = A(NEXP); idxbuf = A(KUSE); wselbuf = A(KUSE);
    eg = A(FF * KUSE); eu = A(FF * KUSE); edn = A(NE * KUSE); sgbuf = A(1); idbuf = A(1); emb1 = A(NE);
    ple_emb = A(NE); ple_key = A(HID); ple_val = A(NE); ple_kn = A(HID); ple_qn = A(HID);
    ple_gated = A(HID); ple_nrm = A(HID); ple_gate4 = A(HC); ple_hist = A(9 * HID);
    pval = A(1024); pidx = A(1024); outidx = A(1); outval = A(1);
    conv_state.assign(nlay, {}); delta_state.assign(nlay, {}); kcache.assign(nlay, {}); vcache.assign(nlay, {});
    size_t maxexp = 0;
    for (int il = 0; il < nlay; ++il) {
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
    for (auto& t : model.tensors) if (is_expert3d(t.name)) maxexp = std::max(maxexp, (size_t)t.nbytes);
    {   // batched staging buffers: KUSE expert slices per kind, sized to worst layer
        size_t need_g = 0, need_u = 0, need_d = 0;
        for (int il = 0; il < nlay; ++il) {
            const q4gguf::Tensor* tg = T(blk(il, "ffn_gate_exps.weight"));
            const q4gguf::Tensor* tu = T(blk(il, "ffn_up_exps.weight"));
            const q4gguf::Tensor* td = T(blk(il, "ffn_down_exps.weight"));
            if (tg) need_g = std::max(need_g, (size_t)KUSE * tg->nbytes / NEXP);
            if (tu) need_u = std::max(need_u, (size_t)KUSE * tu->nbytes / NEXP);
            if (td) need_d = std::max(need_d, (size_t)KUSE * td->nbytes / NEXP);
        }
        exp_g = ctx.alloc(need_g); exp_u = ctx.alloc(need_u); exp_dnb = ctx.alloc(need_d);
    }
    {   // resident expert pool: default 2048 MiB, Q4RUN_POOL_MIB=0 disables
        const char* pm = std::getenv("Q4RUN_POOL_MIB");
        size_t budget = pm ? ((size_t)std::atoll(pm) << 20) : ((size_t)2048 << 20);
        if (budget) {
            size_t mg = 0, mu = 0, md = 0;
            for (int il = 0; il < nlay; ++il) {
                const q4gguf::Tensor* tg = T(blk(il, "ffn_gate_exps.weight"));
                const q4gguf::Tensor* tu = T(blk(il, "ffn_up_exps.weight"));
                const q4gguf::Tensor* td = T(blk(il, "ffn_down_exps.weight"));
                if (tg) mg = std::max(mg, (size_t)tg->nbytes / NEXP);
                if (tu) mu = std::max(mu, (size_t)tu->nbytes / NEXP);
                if (td) md = std::max(md, (size_t)td->nbytes / NEXP);
            }
            pool_ebg = mg; pool_ebu = mu; pool_ebd = md;
            pool_cap = budget / (mg + mu + md);
            pool_g = ctx.alloc(pool_cap * mg);
            pool_u = ctx.alloc(pool_cap * mu);
            pool_dn = ctx.alloc(pool_cap * md);
            std::fprintf(stderr, "runner: expert pool cap=%zu slots (%.2f GiB budget)\n",
                         pool_cap, budget / 1073741824.0);
        }
    }

    // dense uploads (skip experts + PLE table tensor)
    size_t up_bytes = 0;
    for (auto& t : model.tensors) {
        if (is_expert3d(t.name)) continue;
        if (t.name == "per_layer_token_embd.weight") continue;
        const int ilayer = t.name.rfind("blk.", 0) == 0 ? std::atoi(t.name.c_str() + 4) : -1;
        if (ilayer >= nlay) continue;
        vk::Buffer b = ctx.alloc((size_t)t.nbytes);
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
        } else {
            std::memcpy(b.ptr, src, (size_t)t.nbytes);
            dev[t.name] = b;
            up_bytes += (size_t)t.nbytes;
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

int Runner::step(int32_t tok) {
    cur_seg = "embed";
    // embed broadcast
    {
        uint32_t* id = idbuf.as<uint32_t>(); *id = (uint32_t)tok;
        const q4gguf::Tensor* te = T("token_embd.weight");
        vk::Dispatch d; d.p = &pipe["iq4nl_embed"];
        d.args = {vk::Arg::B(DW("token_embd.weight")), vk::Arg::B(idbuf), vk::Arg::B(emb1),
                  vk::Arg::V(NE), vk::Arg::V((uint32_t)(te->nbytes / te->dims[1]))};
        d.grid[0] = 1; d.tg[0] = 256; run1(d);
        flushsync();  // host reads emb1 below
        float* st = streams.as<float>(); const float* e = emb1.as<float>();
        for (uint32_t s = 0; s < HC; ++s) std::memcpy(st + (size_t)s * NE, e, NE * 4);
        if (std::getenv("Q4RUN_TRACE"))
            std::fprintf(stderr, "trace embed: emb[0..3]=%g %g %g %g streams[0]=%g\n", e[0], e[1], e[2], e[3], st[0]);
    }

    for (int il = 0; il < nlay; ++il) {
        cur_seg = "dense";
        const bool is_attn = (il % 4 == 3);
        if (il == 1 && !std::getenv("Q4RUN_NOPLE")) {
            // PLE (CPU-tool semantics: empty predecessor history)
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
            gemv(DW("blk.1.ple_key.weight"), ple_emb, ple_key, 30, 2048, HID);
            gemv(DW("blk.1.ple_value.weight"), ple_emb, ple_val, 30, 2048, NE);
            auto gn = [&](const vk::Buffer& X, const std::string& wname, const vk::Buffer& Y) {
                vk::Dispatch d; d.p = &pipe["hc_norm_gamma"];
                d.args = {vk::Arg::B(X), vk::Arg::B(DW(wname)), vk::Arg::B(Y), vk::Arg::V(NE), vk::Arg::V(EPS)};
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
            flushsync();  // ple_conv (in tape) reads ple_hist; host shifts it below
            float* hist = ple_hist.as<float>();
            std::memmove(hist, hist + HID, 8 * HID * 4);
            std::memcpy(hist + 8 * HID, ple_nrm.as<float>(), HID * 4);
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
            gemv(DW(blk(il, "attn_qkv_gate.weight")), mixed, qkvz, tq->type, NE, CONVD + VD);
            {   vk::Dispatch d; d.p = &pipe["gdn_prep_conv"];
                d.args = {vk::Arg::B(qkvz), vk::Arg::B(DW(blk(il, "ssm_conv1d.weight"))), vk::Arg::B(conv_state[il]),
                          vk::Arg::B(qkv), vk::Arg::B(zbuf), vk::Arg::V(CONVD), vk::Arg::V(VD), vk::Arg::V(4u)};
                d.grid[0] = (CONVD + VD + 255) / 256; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["gdn_prep_shift"];
                d.args = {vk::Arg::B(qkvz), vk::Arg::B(conv_state[il]), vk::Arg::V(CONVD), vk::Arg::V(4u)};
                d.grid[0] = (CONVD + 255) / 256; d.tg[0] = 256; run1(d); }
            const q4gguf::Tensor* tb = T(blk(il, "ssm_beta_alpha.weight"));
            gemv(DW(blk(il, "ssm_beta_alpha.weight")), mixed, ba, tb->type, NE, 2 * NVH);
            {   vk::Dispatch d; d.p = &pipe["gdn_prep_l2"];
                d.args = {vk::Arg::B(qkv), vk::Arg::V(KEYD), vk::Arg::V(DK), vk::Arg::V(EPS)};
                d.grid[0] = NKH; d.grid[1] = 2; d.tg[0] = DK; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["gdn_step"];
                d.args = {vk::Arg::B(qkv), vk::Arg::B(qkv, KEYD * 4), vk::Arg::B(qkv, 2 * KEYD * 4),
                          vk::Arg::B(zbuf), vk::Arg::B(ba), vk::Arg::B(ba, NVH * 4),
                          vk::Arg::B(DW(blk(il, "ssm_a"))), vk::Arg::B(DW(blk(il, "ssm_dt.bias"))),
                          vk::Arg::B(delta_state[il]), vk::Arg::B(ybuf), vk::Arg::B(yout),
                          vk::Arg::V(NVH), vk::Arg::V(NKH), vk::Arg::V(DK), vk::Arg::V(DV), vk::Arg::V(QSCALE)};
                d.grid[0] = NVH; d.tg[0] = DV; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["gdn_norm_gate"];
                d.args = {vk::Arg::B(ybuf), vk::Arg::B(zbuf), vk::Arg::B(DW(blk(il, "ssm_norm.weight"))),
                          vk::Arg::V(NVH), vk::Arg::V(DV), vk::Arg::V(EPS)};
                d.grid[0] = NVH; d.tg[0] = DV; run1(d); }
            const q4gguf::Tensor* to = T(blk(il, "ssm_out.weight"));
            gemv(DW(blk(il, "ssm_out.weight")), ybuf, block, to->type, VD, NE);
        } else {
            const q4gguf::Tensor* tq = T(blk(il, "attn_q.weight"));
            gemv(DW(blk(il, "attn_q.weight")), mixed, qg, tq->type, NE, NH * 2 * HD);
            {   vk::Dispatch d; d.p = &pipe["qsa_split"];
                d.args = {vk::Arg::B(qg), vk::Arg::B(qq), vk::Arg::B(gtbuf), vk::Arg::V(NH), vk::Arg::V(HD)};
                d.grid[0] = (NH * HD + 255) / 256; d.tg[0] = 256; run1(d); }
            auto rope = [&](const char* wname, const vk::Buffer& V, uint32_t heads) {
                vk::Dispatch d; d.p = &pipe["qsa_rope_norm"];
                d.args = {vk::Arg::B(V), vk::Arg::B(DW(blk(il, wname))), vk::Arg::V(heads), vk::Arg::V(HD),
                          vk::Arg::V(ROPE_DIM), vk::Arg::V(pos), vk::Arg::V(ROPE_BASE), vk::Arg::V(EPS)};
                d.grid[0] = heads; d.tg[0] = 256; run1(d);
            };
            rope("attn_q_norm.weight", qq, NH);
            const q4gguf::Tensor* tk = T(blk(il, "attn_k.weight"));
            gemv(DW(blk(il, "attn_k.weight")), mixed, kbuf, tk->type, NE, NKV * HD);
            rope("attn_k_norm.weight", kbuf, NKV);
            const q4gguf::Tensor* tv = T(blk(il, "attn_v.weight"));
            gemv(DW(blk(il, "attn_v.weight")), mixed, vbuf, tv->type, NE, NKV * HD);
            {   vk::Dispatch d; d.p = &pipe["kv_store"];
                d.args = {vk::Arg::B(kbuf), vk::Arg::B(vbuf), vk::Arg::B(kcache[il]), vk::Arg::B(vcache[il]),
                          vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(pos)};
                d.grid[0] = (NKV * HD + 255) / 256; d.tg[0] = 256; run1(d); }
            {   vk::Dispatch d; d.p = &pipe["qsa_attn"];
                d.args = {vk::Arg::B(qq), vk::Arg::B(gtbuf), vk::Arg::B(kcache[il]), vk::Arg::B(vcache[il]),
                          vk::Arg::B(attnout), vk::Arg::V(NH), vk::Arg::V(NKV), vk::Arg::V(HD), vk::Arg::V(pos),
                          vk::Arg::V(1.0f / 16.0f)};
                d.grid[0] = NH; d.tg[0] = 256; run1(d); }
            const q4gguf::Tensor* to = T(blk(il, "attn_output.weight"));
            gemv(DW(blk(il, "attn_output.weight")), attnout, block, to->type, NH * HD, NE);
        }
        {   vk::Dispatch d; d.p = &pipe["hc_combine"];
            d.args = {vk::Arg::B(streams), vk::Arg::B(block), vk::Arg::B(inject), vk::Arg::V(NE), vk::Arg::V(HC)};
            d.grid[0] = (HID + 255) / 256; d.tg[0] = 256; run1(d); }

        // ---- ffn half ----
        hc_mix(blk(il, "hc_ffn_norm.weight"), blk(il, "hc_ffn_down_inject.weight"), blk(il, "hc_ffn_up.weight"), false);
        const q4gguf::Tensor* tr = T(blk(il, "ffn_gate_inp.weight"));
        gemv(DW(blk(il, "ffn_gate_inp.weight")), mixed, logits, tr->type, NE, NEXP);
        {   vk::Dispatch d; d.p = &pipe["moe_route"];
            d.args = {vk::Arg::B(logits), vk::Arg::B(idxbuf), vk::Arg::B(wselbuf), vk::Arg::V(NEXP), vk::Arg::V(KUSE)};
            d.grid[0] = 1; d.tg[0] = 256; run1(d); }
        flushsync();  // host reads idx/wsel below; experts staged before more tape
        cur_seg = "expert";
        std::memset(block.ptr, 0, NE * 4);
        const uint32_t* eidx = idxbuf.as<uint32_t>();
        {
            const bool prof = std::getenv("Q4RUN_PROFILE") != nullptr;
            const q4gguf::Tensor* tg_all = T(blk(il, "ffn_gate_exps.weight"));
            const q4gguf::Tensor* tu_all = T(blk(il, "ffn_up_exps.weight"));
            const q4gguf::Tensor* td_all = T(blk(il, "ffn_down_exps.weight"));
            const size_t ebg = (size_t)tg_all->nbytes / NEXP, ebu = (size_t)tu_all->nbytes / NEXP,
                         ebd = (size_t)td_all->nbytes / NEXP;
            auto t0 = std::chrono::steady_clock::now();
            uint32_t slots[KUSE];
            if (pool_cap) {
                // Resident pool: per-expert GEMV with slot offset binds.
                // Route sync above drained the GPU, so slot reuse is safe.
                // Two passes: gu/up first (dn must wait for batched silu_mul).
                for (uint32_t s = 0; s < KUSE; ++s) {
                    const uint32_t e = eidx[s] % NEXP;
                    const uint32_t key = (uint32_t)il * NEXP + e;
                    auto it = pool_map.find(key);
                    uint32_t slot;
                    if (it != pool_map.end()) {
                        ++pool_hits;
                        slot = it->second.first;
                        pool_lru.erase(it->second.second);
                        it->second.second = pool_lru.insert(pool_lru.begin(), key);
                    } else {
                        ++pool_miss;
                        if (pool_map.size() >= pool_cap) {
                            uint32_t victim = pool_lru.back(); pool_lru.pop_back();
                            slot = pool_map[victim].first;
                            pool_map.erase(victim);
                        } else {
                            slot = (uint32_t)pool_map.size();
                        }
                        std::memcpy((uint8_t*)pool_g.ptr + (size_t)slot * pool_ebg,
                                    (const uint8_t*)shard_base[tg_all->shard] + tg_all->file_off + (size_t)e * ebg, ebg);
                        std::memcpy((uint8_t*)pool_u.ptr + (size_t)slot * pool_ebu,
                                    (const uint8_t*)shard_base[tu_all->shard] + tu_all->file_off + (size_t)e * ebu, ebu);
                        std::memcpy((uint8_t*)pool_dn.ptr + (size_t)slot * pool_ebd,
                                    (const uint8_t*)shard_base[td_all->shard] + td_all->file_off + (size_t)e * ebd, ebd);
                        pool_map[key] = {slot, pool_lru.insert(pool_lru.begin(), key)};
                    }
                    slots[s] = slot;
                    gemv(pool_g, mixed, eg, tg_all->type, NE, FF, 1.0f, (size_t)slot * pool_ebg, 0, (size_t)s * FF * 4);
                    gemv(pool_u, mixed, eu, tu_all->type, NE, FF, 1.0f, (size_t)slot * pool_ebu, 0, (size_t)s * FF * 4);
                }
            } else {
                for (uint32_t s = 0; s < KUSE; ++s) {
                    const uint32_t e = eidx[s] % NEXP;
                    std::memcpy((uint8_t*)exp_g.ptr + (size_t)s * ebg,
                                (const uint8_t*)shard_base[tg_all->shard] + tg_all->file_off + (size_t)e * ebg, ebg);
                    std::memcpy((uint8_t*)exp_u.ptr + (size_t)s * ebu,
                                (const uint8_t*)shard_base[tu_all->shard] + tu_all->file_off + (size_t)e * ebu, ebu);
                    std::memcpy((uint8_t*)exp_dnb.ptr + (size_t)s * ebd,
                                (const uint8_t*)shard_base[td_all->shard] + td_all->file_off + (size_t)e * ebd, ebd);
                }
            }
            if (prof) prof_stage_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!pool_cap) {
                gemv_b(exp_g, mixed, eg, tg_all->type, NE, FF, (uint32_t)ebg, 0);
                gemv_b(exp_u, mixed, eu, tu_all->type, NE, FF, (uint32_t)ebu, 0);
            }
            {   vk::Dispatch d; d.p = &pipe["silu_mul"];
                d.args = {vk::Arg::B(eg), vk::Arg::B(eu), vk::Arg::V(FF * KUSE)};
                d.grid[0] = (FF * KUSE + 255) / 256; d.tg[0] = 256; run1(d); }
            if (!pool_cap) gemv_b(exp_dnb, eg, edn, td_all->type, FF, NE, (uint32_t)ebd, FF);
            else {
                for (uint32_t s = 0; s < KUSE; ++s)
                    gemv(pool_dn, eg, edn, td_all->type, FF, NE, 1.0f, (size_t)slots[s] * pool_ebd, (size_t)s * FF * 4, (size_t)s * NE * 4);
            }
            {   vk::Dispatch d; d.p = &pipe["wacc"];
                d.args = {vk::Arg::B(block), vk::Arg::B(edn), vk::Arg::B(wselbuf), vk::Arg::V(NE), vk::Arg::V(KUSE)};
                d.grid[0] = (NE + 255) / 256; d.tg[0] = 256; run1(d); }
        }
        {   // shared expert
            vk::Dispatch d; d.p = &pipe["dot1_sig"];
            d.args = {vk::Arg::B(DW(blk(il, "ffn_gate_inp_shexp.weight"))), vk::Arg::B(mixed), vk::Arg::B(sgbuf),
                      vk::Arg::V(NE)};
            d.grid[0] = 1; d.tg[0] = 256; run1(d);
            const q4gguf::Tensor* tg = T(blk(il, "ffn_gate_shexp.weight"));
            gemv(DW(blk(il, "ffn_gate_shexp.weight")), mixed, eg, tg->type, NE, FF);
            const q4gguf::Tensor* tu = T(blk(il, "ffn_up_shexp.weight"));
            gemv(DW(blk(il, "ffn_up_shexp.weight")), mixed, eu, tu->type, NE, FF);
            vk::Dispatch d2; d2.p = &pipe["silu_mul"];
            d2.args = {vk::Arg::B(eg), vk::Arg::B(eu), vk::Arg::V(FF)};
            d2.grid[0] = (FF + 255) / 256; d2.tg[0] = 256; run1(d2);
            const q4gguf::Tensor* td = T(blk(il, "ffn_down_shexp.weight"));
            gemv(DW(blk(il, "ffn_down_shexp.weight")), eg, edn, td->type, FF, NE);
            vk::Dispatch d3; d3.p = &pipe["wacc"];
            d3.args = {vk::Arg::B(block), vk::Arg::B(edn), vk::Arg::B(sgbuf), vk::Arg::V(NE), vk::Arg::V(1u)};
            d3.grid[0] = (NE + 255) / 256; d3.tg[0] = 256; run1(d3);
        }
        {   vk::Dispatch d; d.p = &pipe["hc_combine"];
            d.args = {vk::Arg::B(streams), vk::Arg::B(block), vk::Arg::B(inject), vk::Arg::V(NE), vk::Arg::V(HC)};
            d.grid[0] = (HID + 255) / 256; d.tg[0] = 256; run1(d); }
        flush();  // segment boundary: experts of this layer done (profile splits dense/expert)
    }

    cur_seg = "tail";
    flushsync();  // caller reads streams / argmax after step()
    ++pos;
    if (std::getenv("Q4RUN_PROFILE") && pos % 8 == 0) {
        std::fprintf(stderr, "profile @pos %u segments:\n", pos);
        for (auto& kv : prof_seg)
            std::fprintf(stderr, "  %-8s %8.1f ms  %llu disp\n", kv.first.c_str(), kv.second.first,
                         (unsigned long long)kv.second.second);
        std::fprintf(stderr, "  stage=%.2fs rec=%.2fs sub=%.2fs wait=%.2fs pool hits=%llu miss=%llu\n",
                     prof_stage_s, prof_rec_s, prof_sub_s, prof_wait_s,
                     (unsigned long long)pool_hits, (unsigned long long)pool_miss);
    }
    if (nlay != 40) return -1;
    // head
    hc_mix("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", true);
    const uint32_t ROWS = 248320;
    const uint32_t tiles = (ROWS + 7) / 8;
    {   vk::Dispatch d; d.p = &pipe["q5k_logits"];
        d.args = {vk::Arg::B(DW("output.weight")), vk::Arg::B(mixed), vk::Arg::B(pval), vk::Arg::B(pidx),
                  vk::Arg::V(NE), vk::Arg::V(ROWS)};
        d.grid[0] = tiles; d.tg[0] = 256; run1(d); }
    {   vk::Dispatch d; d.p = &pipe["argmax_reduce"];
        d.args = {vk::Arg::B(pval), vk::Arg::B(pidx), vk::Arg::B(outidx), vk::Arg::B(outval), vk::Arg::V(tiles)};
        d.grid[0] = 1; d.tg[0] = 256; run1(d); }
    flushsync();  // argmax result read below
    return (int)outidx.as<uint32_t>()[0];
}

}  // namespace q4run
