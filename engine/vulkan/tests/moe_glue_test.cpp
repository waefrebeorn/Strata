// moe_glue_test.cpp - gates for moe_route / silu_mul / wacc vs CPU oracles
// (wubu_moe_route + wubu_topk semantics: softmax-all, top-k ties->lower
// index descending, renormalise; silu(g)*u; block += w*dn).
// Router tested on random logits and on a constructed tie case.
// Exit 0 = PASS.
#include "../src/vk_rt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rng_state = 0x19e3u;
static float rng_f() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return (float)((rng_state >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

static void oracle_route(const std::vector<float>& lg, uint32_t k,
                         std::vector<uint32_t>& oi, std::vector<double>& ow) {
    const uint32_t n = (uint32_t)lg.size();
    float mx = lg[0];
    for (float v : lg) mx = std::max(mx, v);
    std::vector<double> pr(n);
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) { pr[i] = std::exp((double)lg[i] - mx); sum += pr[i]; }
    for (auto& v : pr) v /= sum;
    std::vector<uint32_t> ids(n);
    for (uint32_t i = 0; i < n; ++i) ids[i] = i;
    std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
        if (pr[a] != pr[b]) return pr[a] > pr[b];
        return a < b;
    });
    oi.assign(ids.begin(), ids.begin() + k);
    ow.resize(k);
    double ws = 0.0;
    for (uint32_t s = 0; s < k; ++s) { ow[s] = pr[oi[s]]; ws += ow[s]; }
    for (auto& v : ow) v /= ws;
}

int main() {
    vk::Context ctx;
    std::fprintf(stderr, "device: %s\n", ctx.device_name().c_str());
    ctx.kernel_dir = "shaders/q4";
    int lib = ctx.compile({"moe_route.comp", "silu_mul.comp", "wacc.comp"});
    vk::Pipeline proute = ctx.pipeline(lib, "moe_route");
    vk::Pipeline psilu = ctx.pipeline(lib, "silu_mul");
    vk::Pipeline pwacc = ctx.pipeline(lib, "wacc");
    int bad = 0;

    // --- route: random + tie case ---
    for (int tc = 0; tc < 2; ++tc) {
        const uint32_t NEXP = 256, K = 8;
        std::vector<float> lg(NEXP);
        for (auto& v : lg) v = rng_f() * 3.0f;
        if (tc == 1) {  // force a 3-way tie at the top
            lg[10] = lg[200] = lg[55] = 9.0f;
            lg[77] = 9.0f;
        }
        vk::Buffer bl = ctx.alloc(lg.size() * 4), bi = ctx.alloc(K * 4), bw = ctx.alloc(K * 4);
        std::memcpy(bl.ptr, lg.data(), lg.size() * 4);
        vk::Dispatch d; d.p = &proute;
        d.args = {vk::Arg::B(bl), vk::Arg::B(bi), vk::Arg::B(bw), vk::Arg::V(NEXP), vk::Arg::V(K)};
        d.grid[0] = 1; d.tg[0] = 256;
        ctx.run({d});
        const uint32_t* gi = bi.as<uint32_t>();
        const float* gw = bw.as<float>();
        std::vector<uint32_t> oi; std::vector<double> ow;
        oracle_route(lg, K, oi, ow);
        double werr = 0.0;
        for (uint32_t s = 0; s < K; ++s) {
            if (gi[s] != oi[s]) {
                std::fprintf(stderr, "route tc=%d s=%u got idx %u want %u\n", tc, s, gi[s], oi[s]);
                ++bad;
            }
            werr = std::max(werr, std::fabs(gw[s] - ow[s]));
        }
        double wsum = 0.0;
        for (uint32_t s = 0; s < K; ++s) wsum += gw[s];
        std::fprintf(stderr, "moe_route tc=%d werr=%.3g wsum=%.9g\n", tc, werr, wsum);
        if (werr > 1e-5 || std::fabs(wsum - 1.0) > 1e-6) ++bad;
    }

    // --- silu_mul ---
    {
        const uint32_t N = 512;
        std::vector<float> g(N), u(N);
        for (auto& v : g) v = rng_f() * 4.0f;
        for (auto& v : u) v = rng_f() * 2.0f;
        vk::Buffer bg = ctx.alloc(N * 4), bu = ctx.alloc(N * 4);
        std::memcpy(bg.ptr, g.data(), N * 4);
        std::memcpy(bu.ptr, u.data(), N * 4);
        vk::Dispatch d; d.p = &psilu;
        d.args = {vk::Arg::B(bg), vk::Arg::B(bu), vk::Arg::V(N)};
        d.grid[0] = (N + 255) / 256; d.tg[0] = 256;
        ctx.run({d});
        const float* gg = bg.as<float>();
        double w = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            double want = (g[i] / (1.0 + std::exp(-(double)g[i]))) * u[i];
            w = std::max(w, std::fabs(gg[i] - want) / (std::fabs(want) + 1e-6));
            if (!std::isfinite(gg[i])) ++bad;
        }
        std::fprintf(stderr, "silu_mul worst=%.3g\n", w);
        if (w > 1e-4) ++bad;
    }

    // --- wacc ---
    {
        const uint32_t N = 2048, K = 8;
        std::vector<float> blk(N), dn((size_t)K * N), ws(K);
        for (auto& v : blk) v = rng_f();
        for (auto& v : dn) v = rng_f();
        for (auto& v : ws) v = rng_f() * 0.5f;
        vk::Buffer bb = ctx.alloc(N * 4), bd = ctx.alloc((size_t)K * N * 4), bw = ctx.alloc(K * 4);
        std::memcpy(bb.ptr, blk.data(), N * 4);
        std::memcpy(bd.ptr, dn.data(), (size_t)K * N * 4);
        std::memcpy(bw.ptr, ws.data(), K * 4);
        vk::Dispatch d; d.p = &pwacc;
        d.args = {vk::Arg::B(bb), vk::Arg::B(bd), vk::Arg::B(bw), vk::Arg::V(N), vk::Arg::V(K)};
        d.grid[0] = (N + 255) / 256; d.tg[0] = 256;
        ctx.run({d});
        const float* gb = bb.as<float>();
        double w = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            double want = blk[i];
            for (uint32_t s2 = 0; s2 < K; ++s2) want += (double)ws[s2] * dn[(size_t)s2 * N + i];
            w = std::max(w, std::fabs(gb[i] - want) / (std::fabs(want) + 1e-6));
        }
        std::fprintf(stderr, "wacc worst=%.3g\n", w);
        if (w > 1e-4) ++bad;  // batched 8-term f32 sum; was 1e-5 for single-term
    }
    // --- batched M=3 (leg43): grid.z = token ---
    {
        const uint32_t M = 3, NEXP = 256, K = 8, N = 2048;
        // moe_route x3
        {
            std::vector<float> lg((size_t)M * NEXP);
            for (auto& v : lg) v = rng_f() * 3.0f;
            vk::Buffer bl = ctx.alloc(lg.size() * 4), bi = ctx.alloc((size_t)M * K * 4), bw = ctx.alloc((size_t)M * K * 4);
            std::memcpy(bl.ptr, lg.data(), lg.size() * 4);
            vk::Dispatch d; d.p = &proute;
            d.args = {vk::Arg::B(bl), vk::Arg::B(bi), vk::Arg::B(bw), vk::Arg::V(NEXP), vk::Arg::V(K)};
            d.grid[0] = 1; d.grid[2] = M; d.tg[0] = 256;
            ctx.run({d});
            const uint32_t* gi = bi.as<uint32_t>();
            const float* gw = bw.as<float>();
            for (uint32_t t = 0; t < M; ++t) {
                std::vector<float> one(lg.begin() + (size_t)t * NEXP, lg.begin() + (size_t)(t + 1) * NEXP);
                std::vector<uint32_t> oi; std::vector<double> ow;
                oracle_route(one, K, oi, ow);
                for (uint32_t s = 0; s < K; ++s) {
                    if (gi[(size_t)t * K + s] != oi[s]) ++bad;
                    if (std::fabs((double)gw[(size_t)t * K + s] - ow[s]) > 1e-5) ++bad;
                }
            }
            std::fprintf(stderr, "moe_route[M3] done bad=%d\n", bad);
        }
        // silu_mul x3
        {
            std::vector<float> g((size_t)M * N), u((size_t)M * N);
            for (auto& v : g) v = rng_f() * 2.0f;
            for (auto& v : u) v = rng_f();
            vk::Buffer bg = ctx.alloc(g.size() * 4), bu = ctx.alloc(u.size() * 4);
            std::memcpy(bg.ptr, g.data(), g.size() * 4);
            std::memcpy(bu.ptr, u.data(), u.size() * 4);
            vk::Dispatch d; d.p = &psilu;
            d.args = {vk::Arg::B(bg), vk::Arg::B(bu), vk::Arg::V(N)};
            d.grid[0] = (N + 255) / 256; d.grid[2] = M; d.tg[0] = 256;
            ctx.run({d});
            const float* gg = bg.as<float>();
            double w = 0.0;
            for (size_t i = 0; i < g.size(); ++i) {
                double want = (g[i] / (1.0 + std::exp(-(double)g[i]))) * u[i];
                w = std::max(w, std::fabs(gg[i] - want) / (std::fabs(want) + 1e-6));
                if (!std::isfinite(gg[i])) ++bad;
            }
            std::fprintf(stderr, "silu_mul[M3] worst=%.3g\n", w);
            if (w > 1e-4) ++bad;
        }
        // wacc x3
        {
            std::vector<float> blk((size_t)M * N), dn((size_t)M * K * N), ws((size_t)M * K);
            for (auto& v : blk) v = rng_f();
            for (auto& v : dn) v = rng_f();
            for (auto& v : ws) v = rng_f() * 0.5f;
            vk::Buffer bb = ctx.alloc(blk.size() * 4), bd = ctx.alloc(dn.size() * 4), bw = ctx.alloc(ws.size() * 4);
            std::memcpy(bb.ptr, blk.data(), blk.size() * 4);
            std::memcpy(bd.ptr, dn.data(), dn.size() * 4);
            std::memcpy(bw.ptr, ws.data(), ws.size() * 4);
            vk::Dispatch d; d.p = &pwacc;
            d.args = {vk::Arg::B(bb), vk::Arg::B(bd), vk::Arg::B(bw), vk::Arg::V(N), vk::Arg::V(K)};
            d.grid[0] = (N + 255) / 256; d.grid[2] = M; d.tg[0] = 256;
            ctx.run({d});
            const float* gb = bb.as<float>();
            double w = 0.0, ma = 0.0;
            for (uint32_t t = 0; t < M; ++t)
                for (uint32_t i = 0; i < N; ++i) {
                    double want = blk[(size_t)t * N + i];
                    for (uint32_t s = 0; s < K; ++s) want += (double)ws[(size_t)t * K + s] * dn[((size_t)t * K + s) * N + i];
                    double ae = std::fabs(gb[(size_t)t * N + i] - want);
                    ma = std::max(ma, ae);
                    if (ae > 1e-5 && ae > 1e-4 * std::fabs(want)) ++bad;
                    w = std::max(w, ae / (std::fabs(want) + 1e-6));
                }
            std::fprintf(stderr, "wacc[M3] worst=%.3g maxabs=%.3g\n", w, ma);
            if (ma > 1e-4) ++bad;
        }
    }
    if (bad) return 1;
    std::fprintf(stderr, "PASS moe_glue\n");
    return 0;
}
