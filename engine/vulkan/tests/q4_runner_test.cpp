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
    const int nlay = mode == "full" ? 40 : std::atoi(mode.c_str());
    if (!r.init({argv[1], argv[2]}, nlay, &err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 2;
    }
    std::fprintf(stderr, "device: %s\n", r.ctx.device_name().c_str());
    int bad = 0;
    if (mode == "full") {
        int nxt = r.step(310);
        std::fprintf(stderr, "full40: token 310 -> argmax %d (want 279)\n", nxt);
        if (nxt != 279) ++bad;
        const int NT = 32;
        auto t0 = std::chrono::steady_clock::now();
        int cur = nxt;
        for (int i = 1; i < NT; ++i) cur = r.step(cur);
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
