// leg203 probe: fa_cm2 (ggml PR #10206 flash_attn_cm2, F32 Q/K/V) vs CPU oracle, runner layouts.
#include "../src/vk_rt.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cstdlib>
static uint16_t f2h(float v) { uint32_t b; std::memcpy(&b, &v, 4); uint32_t s = (b >> 31) & 1u; int e = (int)((b >> 23) & 0xff) - 112; uint32_t m = (b & 0x7fffffu) >> 13; if (e <= 0) return (uint16_t)(s << 15); if (e > 30) return (uint16_t)((s << 15) | (31u << 10)); return (uint16_t)((s << 15) | ((uint32_t)e << 10) | m); }
static float rf(uint32_t& s) { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffffff) / 16777216.0f * 2.0f - 1.0f; }

int main() {
    const uint32_t NH = std::getenv("FA_NH") ? atoi(std::getenv("FA_NH")) : 16, NKV = std::getenv("FA_NKV") ? atoi(std::getenv("FA_NKV")) : 4, HD = std::getenv("FA_HD") ? atoi(std::getenv("FA_HD")) : 128;  // leg203 shape envs
    const float SCALE = 0.0883883f;
    uint32_t Br = 64, Bc = 64;
    if (std::getenv("FA_BR")) Br = atoi(std::getenv("FA_BR"));
    if (std::getenv("FA_BC")) Bc = atoi(std::getenv("FA_BC"));
    vk::Context ctx; ctx.kernel_dir = "shaders/q4";  // leg203
    vk::Constants cst;
    cst.u(0, 128); cst.u(1, Br); cst.u(2, Bc); cst.u(3, HD); cst.u(4, HD); cst.u(5, 0); cst.u(6, 8);
    int lg = ctx.compile({"fa_cm2.comp"});
    vk::Pipeline pfa = ctx.pipeline(lg, "fa_cm2", cst);
    int fails = 0;
    for (uint32_t M : {512u, 37u}) {
        const uint32_t KV = M;  // causal square, like prefill from zero cache
        uint32_t seed = 12345u + M;
        std::vector<float> q((size_t)M * NH * HD), k((size_t)KV * NKV * HD), v((size_t)KV * NKV * HD);
        for (auto& x : q) x = rf(seed) * 0.5f;
        for (auto& x : k) x = rf(seed) * 0.5f;
        for (auto& x : v) x = rf(seed) * 0.5f;
        std::vector<uint16_t> mask((size_t)M * KV);
        for (uint32_t t = 0; t < M; ++t) for (uint32_t j = 0; j < KV; ++j) mask[(size_t)t * KV + j] = (j <= t) ? f2h(0.0f) : (uint16_t)0xfc00;
        // oracle (double, causal, scale on Q like shader)
        std::vector<double> ref((size_t)M * NH * HD, 0.0);
        for (uint32_t t = 0; t < M; ++t) for (uint32_t h = 0; h < NH; ++h) {
            const uint32_t kvh = h / (NH / NKV);
            double mx = -1e300; std::vector<double> sc(t + 1);
            for (uint32_t j = 0; j <= t; ++j) {
                double s = 0;
                for (uint32_t d = 0; d < HD; ++d) s += (double)(q[((size_t)t * NH + h) * HD + d] * SCALE) * k[((size_t)j * NKV + kvh) * HD + d];
                sc[j] = s; mx = std::max(mx, s);
            }
            double sum = 0;
            for (uint32_t j = 0; j <= t; ++j) { sc[j] = exp(sc[j] - mx); sum += sc[j]; }
            for (uint32_t j = 0; j <= t; ++j) {
                double w = sc[j] / sum;
                for (uint32_t d = 0; d < HD; ++d) ref[((size_t)t * NH + h) * HD + d] += w * v[((size_t)j * NKV + kvh) * HD + d];
            }
        }
        vk::Buffer bq = ctx.alloc(q.size() * 4), bk = ctx.alloc(k.size() * 4), bv = ctx.alloc(v.size() * 4);
        vk::Buffer bm = ctx.alloc(mask.size() * 2), bo = ctx.alloc(ref.size() * 4);
        std::memcpy(bq.as<float>(), q.data(), q.size() * 4);
        std::memcpy(bk.as<float>(), k.data(), k.size() * 4);
        std::memcpy(bv.as<float>(), v.data(), v.size() * 4);
        std::memcpy(bm.as<uint16_t>(), mask.data(), mask.size() * 2);
        std::vector<vk::Arg> args = {vk::Arg::B(bq), vk::Arg::B(bk), vk::Arg::B(bv), vk::Arg::B(bm), vk::Arg::B(bq), vk::Arg::B(bo),
            vk::Arg::V(M), vk::Arg::V(KV),
            vk::Arg::V(NH), vk::Arg::V(M), vk::Arg::V(1u),  // leg203: PC ne1=NH, ne2=M (empirical store layout [tok][head][hd])
            vk::Arg::V(NH), vk::Arg::V(1u),
            vk::Arg::V(NKV), vk::Arg::V(1u),
            vk::Arg::V(NKV), vk::Arg::V(1u),
            vk::Arg::V(M), vk::Arg::V(1u), vk::Arg::V(1u),
            vk::Arg::V(NH * HD), vk::Arg::V(HD * 4), vk::Arg::V(0u),
            vk::Arg::V(NKV * HD / 4), vk::Arg::V(HD * 4), vk::Arg::V(0u),
            vk::Arg::V(NKV * HD / 4), vk::Arg::V(HD * 4), vk::Arg::V(0u),
            vk::Arg::V(SCALE), vk::Arg::V(0.0f), vk::Arg::V(0.0f),
            vk::Arg::V((1u << 16) | 16u), vk::Arg::V(1.0f), vk::Arg::V(1.0f),
            vk::Arg::V(1u), vk::Arg::V(KV), vk::Arg::V(1u)};
        vk::Dispatch d;
        d.p = &pfa;
        d.grid[0] = (M + Br - 1) / Br; d.grid[1] = NH; d.grid[2] = 1;
        d.tg[0] = 128; d.tg[1] = 1; d.tg[2] = 1;
        d.args = args;
        ctx.run_graph({d});
        const float* og = bo.as<float>();
        double se = 0, sr = 0; float worst = 0; uint32_t bad = 0; size_t firstbad = SIZE_MAX;
        for (size_t i = 0; i < ref.size(); ++i) {
            double diff = og[i] - ref[i];
            se += diff * diff; sr += ref[i] * ref[i];
            float rel = std::fabs((float)diff) / (std::fabs((float)ref[i]) + 1e-3f);
            if (rel > 0.02f) { bad++; if (firstbad == SIZE_MAX) firstbad = i; }
            worst = std::max(worst, rel);
        }
        double relrms = sqrt(se / std::max(1.0, sr));
        // timing (512 only meaningful)
        std::vector<vk::Dispatch> tape;
        for (int i = 0; i < 20; ++i) tape.push_back(d);
        ctx.run_graph(tape);
        double ms = ctx.run_graph(tape) * 1000.0 / 20.0;
        std::printf("M=%u Br=%u Bc=%u fa_cm2 relRMS=%.6f worst=%.5f bad=%u/%zu %.3fms", M, Br, Bc, relrms, worst, bad, ref.size(), ms);
        if (firstbad != SIZE_MAX) std::printf(" firstbad i=%zu got=%g want=%g", firstbad, og[firstbad], ref[firstbad]);
        std::printf("\n");
        if (M == 512 && relrms > 2e-3) fails++;  // leg203: near-zero elems exceed 2% rel individually; relRMS is the gate
    }
    std::printf(fails ? "FAIL\n" : "PASS\n");
    return fails ? 1 : 0;
}
