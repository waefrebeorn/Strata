// q4_runner_test.cpp - end-to-end decode parity ladder vs CPU q4_model
// streams dumps (IN2_DUMP_STREAMS). Usage:
//   q4_runner_test <shard1> <shard2> <dumpdir> [nlay|full]
// Ladder mode (default nlay=4): for k=1..nlay, reset state, run token 310,
// compare streams vs <dumpdir>/streams_L{k-1}.f32 (relRMS + max|d|, NaN-safe).
// Full mode: nlay=40, assert argmax == 279 (CPU reference).
// Exit 0 = PASS.
#include "../src/q4_runner.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static bool read_f32(const std::string& path, std::vector<float>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f) / 4;
    std::fseek(f, 0, SEEK_SET);
    out.resize(n);
    bool ok = std::fread(out.data(), 4, n, f) == (size_t)n;
    std::fclose(f);
    return ok;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <shard1> <shard2> <dumpdir> [nlay|full]\n", argv[0]);
        return 2;
    }
    std::string mode = argc > 4 ? argv[4] : "4";
    q4run::Runner r;
    std::string err;
    const int nlay = (mode == "full" || mode == "prefill" || mode == "pfbench" || mode == "pfbench2") ? 40 : mode == "pf1" ? 1 : mode == "pf0" ? 0 : mode == "pfx" ? (argc > 5 ? std::atoi(argv[5]) : 2) : std::atoi(mode.c_str());
    if (!r.init({argv[1], argv[2]}, nlay, &err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 2;
    }
    std::fprintf(stderr, "device: %s\n", r.ctx.device_name().c_str());
    int bad = 0;
    if (mode == "prefill" || mode == "pf1" || mode == "pf0" || mode == "pfx" || mode == "pfbench" || mode == "pfbench2") {
        // leg44 gate: prefill(M=8) streams/argmax vs sequential decode steps.
        const int32_t toks8[8] = {310, 25, 900, 12345, 310, 77, 2024, 555};
        const int32_t toks1[1] = {310};
        const int32_t* toks = mode == "pf1" || mode == "pf0" ? toks1 : toks8;
        static std::vector<int32_t> bench_toks;
        const int M = getenv("Q4PF_M") ? std::atoi(getenv("Q4PF_M"))   // exactness gate at any M (crosses chunk boundaries)
                     : mode == "pfbench" || mode == "pfbench2" ? (argc > 5 ? std::atoi(argv[5]) : 512)
                                        : mode == "pf1" || mode == "pf0" ? 1 : mode == "pfx" ? 2 : 8, HID = 8192;
        if (mode == "pfbench" || mode == "pfbench2") {
            bench_toks.resize(M);
            for (int i = 0; i < M; ++i) bench_toks[i] = 310 + (i * 37) % 1000;
            toks = bench_toks.data();
            r.reset_state();
            auto bt0 = std::chrono::steady_clock::now();
            int blast = r.prefill(toks, M);
            auto bt1 = std::chrono::steady_clock::now();
            double bel = std::chrono::duration<double>(bt1 - bt0).count();
            std::fprintf(stderr, "pfbench: %d tok in %.3fs = %.1f tok/s last=%d (skeleton replay)\n", M, bel, M / bel, blast);
            if (mode == "pfbench2") {
                r.reset_state();
                auto bt2 = std::chrono::steady_clock::now();
                int blast2 = r.prefill(toks, M);
                auto bt3 = std::chrono::steady_clock::now();
                double bel2 = std::chrono::duration<double>(bt3 - bt2).count();
                std::fprintf(stderr, "pfbench2: %d tok in %.3fs = %.1f tok/s last=%d (steady)\n", M, bel2, M / bel2, blast2);
            }
            std::fprintf(stderr, "PASS q4_runner\n");
            return 0;
        }
        std::vector<int32_t> gtoks((size_t)M);
        const int gseed = getenv("Q4PF_SEED") ? std::atoi(getenv("Q4PF_SEED")) : 0;   // vary the stream to tell content-driven spikes from index-driven ones
        for (int i = 0; i < M; ++i) gtoks[i] = (310 + gseed + (i * 37) % 1000) % 1000;
        if (M > 8) toks = gtoks.data();   // Q4PF_M runs use the same synthetic stream
        std::vector<float> snap((size_t)M * HID);
        std::vector<int> dec_arg;
        r.reset_state();
        for (int t = 0; t < M; ++t) {
            dec_arg.push_back(r.step(toks[t]));
            if (std::getenv("Q4DBGTOK")) std::fprintf(stderr, "dbgstep t=%d arg=%d streams0=%g\n", t, dec_arg.back(), r.streams_ptr()[0]);
            std::memcpy(&snap[(size_t)t * HID], r.streams_ptr(), HID * 4);
        }
        r.reset_state();
        // Pass 1 (logic exactness): PF_GEMV forces per-token GEMV replay inside
        // gemm_b -> streams must be BIT-EXACT vs sequential decode.
        setenv("PF_GEMV", "1", 1);
        r.prefill(toks, M);
        unsetenv("PF_GEMV");
        const float* pf = r.pf_streams_ptr();
        int exact_arg_bad = 0;
        for (int t = 0; t < M; ++t) {
            double sa = 0, sb = 0, sd = 0; int nf = 0;
            for (int i = 0; i < HID; ++i) {
                double g = pf[(size_t)t * HID + i], w = snap[(size_t)t * HID + i];
                if (!std::isfinite(g)) ++nf;
                sa += g * g; sb += w * w; double d = g - w; sd += d * d;
            }
            double relrms = sb > 0 ? std::sqrt(sd / sb) : 0.0;
            int pa = (t < (int)r.pf_argmax.size()) ? r.pf_argmax[t] : -999;
            std::fprintf(stderr, "tok%d[gemv]: relRMS=%.3g nonfinite=%d argmax pf=%d dec=%d\n",
                         t, relrms, nf, pa, dec_arg[t]);
            // grouped-expert atomic epilogue reorders the 8-pick sum: ~1e-6 class.
            const double tol1 = std::getenv("Q4IDOT") ? 0.05 : 1e-4;  // leg147: idot act-quant noise (argmax still required exact)
            if (!(relrms <= tol1) || nf || pa != dec_arg[t]) ++exact_arg_bad;
        }
        // Pass 2 (coopmat GEMM): int8 activation quant noise is inherent;
        // bound it and require argmax agreement on all but at most one token.
        r.reset_state();
        auto t0 = std::chrono::steady_clock::now();
        int last = r.prefill(toks, M);
        auto t1 = std::chrono::steady_clock::now();
        double el = std::chrono::duration<double>(t1 - t0).count();
        std::fprintf(stderr, "prefill: %d tok in %.3fs = %.1f tok/s (skeleton replay)\n", M, el, M / el);
        pf = r.pf_streams_ptr();
        int arg_bad = 0;
        for (int t = 0; t < M; ++t) {
            double sa = 0, sb = 0, sd = 0, mx = 0; int nf = 0;
            for (int i = 0; i < HID; ++i) {
                double g = pf[(size_t)t * HID + i], w = snap[(size_t)t * HID + i];
                if (!std::isfinite(g)) ++nf;
                sa += g * g; sb += w * w; double d = g - w; sd += d * d; mx = std::max(mx, std::fabs(d));
            }
            double relrms = sb > 0 ? std::sqrt(sd / sb) : 0.0;
            int pa = (t < (int)r.pf_argmax.size()) ? r.pf_argmax[t] : -999;
            std::fprintf(stderr, "tok%d: relRMS=%.3g max|d|=%.3g nonfinite=%d argmax pf=%d dec=%d\n",
                         t, relrms, mx, nf, pa, dec_arg[t]);
            if (!(relrms <= 0.2) || nf) ++bad;
            if (pa != dec_arg[t]) ++arg_bad;
        }
        if (arg_bad > 1) ++bad;
        if (exact_arg_bad) ++bad;
        if (nlay == 40 && last != dec_arg[M - 1] && arg_bad == 0) ++bad;
    } else if (mode == "full") {
        int nxt = r.step(310);
        std::fprintf(stderr, "full40: token 310 -> argmax %d (want 279)\n", nxt);
        if (nxt != 279) ++bad;
        const int NT = std::getenv("Q4DEC_N") ? std::atoi(std::getenv("Q4DEC_N")) : 32;
        auto t0 = std::chrono::steady_clock::now();
        int cur = nxt;
        std::vector<int> seq;  // Q4SEQ_GOLD: a decoded sequence, not just the first argmax.
        seq.push_back(cur);
        for (int i = 1; i < NT; ++i) { cur = r.step(cur); seq.push_back(cur); if (std::getenv("Q4DBGTOK")) std::fprintf(stderr, "dbgfull i=%d cur=%d streams0=%g\n", i, cur, r.streams_ptr()[0]); }
        // A one-token gate passes while a 31-token sequence silently diverges (measured: a
        // barrier-removal experiment printed 279 here but decoded to 220/198). So print the
        // whole sequence and, when Q4SEQ_GOLD names a reference file, diff against it.
        {
            std::string line = "seq:";
            for (size_t i = 0; i < seq.size(); ++i) line += " " + std::to_string(seq[i]);
            std::fprintf(stderr, "%s\n", line.c_str());
            if (const char* g = std::getenv("Q4SEQ_GOLD")) {
                std::FILE* f = std::fopen(g, "rb");
                if (!f) { std::fprintf(stderr, "seqgold: cannot open %s\n", g); ++bad; }
                else {
                    std::string want; char buf[4096]; size_t n;
                    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) want.append(buf, n);
                    std::fclose(f);
                    auto trim = [](std::string v) {
                        while (!v.empty() && (v.back() == '\n' || v.back() == ' ' || v.back() == '\r')) v.pop_back();
                        return v;
                    };
                    if (trim(want) == trim(line)) std::fprintf(stderr, "seqgold: PASS (%zu tokens)\n", seq.size());
                    else { std::fprintf(stderr, "seqgold: FAIL - sequence differs from %s\n", g); ++bad; }
                }
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        std::fprintf(stderr, "decode: %d tok in %.3fs = %.1f tok/s (last=%d)\n", NT - 1, s, (NT - 1) / s, cur);
    } else {
        for (int k = 1; k <= nlay; ++k) {
            r.nlay = k;
            r.reset_state();
            r.step(310);
            std::vector<float> ref;
            char path[512];
            std::snprintf(path, sizeof path, "%s/streams_L%d.f32", argv[3], k - 1);
            if (!read_f32(path, ref)) {
                std::fprintf(stderr, "L%d: no dump %s\n", k - 1, path);
                ++bad;
                continue;
            }
            const float* got = r.streams_ptr();
            double sa = 0, sb = 0, sd = 0, mx = 0;
            int nf = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!std::isfinite(got[i])) ++nf;
                sa += (double)got[i] * got[i];
                sb += (double)ref[i] * ref[i];
                double d = (double)got[i] - ref[i];
                sd += d * d;
                mx = std::max(mx, std::fabs(d));
            }
            double relrms = std::sqrt(sd / sb);
            std::fprintf(stderr, "L%d: relRMS=%.3g max|d|=%.3g nonfinite=%d (ref rms %.4g)\n",
                         k - 1, relrms, mx, nf, std::sqrt(sb / ref.size()));
            if (!(relrms <= 2e-3) || nf) ++bad;
        }
    }
    if (bad) return 1;
    std::fprintf(stderr, "PASS q4_runner\n");
    return 0;
}
