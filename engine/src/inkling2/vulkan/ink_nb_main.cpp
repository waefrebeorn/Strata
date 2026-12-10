/* ink_nb_main.cpp — extern "C" entry for the Nanbeige strata-vk runner.
 * Keeps vk_rt includes out of ink_main.cpp (plugin TU boundary, same shape
 * as ink_vk_backend.cpp). */
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "ink_nb_runner.h"
#include "../ink_nb_cpu.h"

extern "C" int ink_nb_bench(const char* path, int prompt_len, int gen_len, const char* shdir)
{
    if (const char* e = std::getenv("INK_NB_CPU"); e && e[0] == '1') {
        /* CPU oracle gate: same weights/semantics, independent f32 forward. */
        std::vector<int> cids;
        std::string cerr;
        if (!ink2::nb_detail::nb_cpu_run(path, prompt_len, gen_len, cids, cerr)) {
            fprintf(stderr, "nanbeige cpu-oracle: %s\n", cerr.c_str());
            return 1;
        }
        fprintf(stderr, "[bench] nanbeige backend=CPU-oracle prompt=%d gen=%d\n[bench] ids", prompt_len, gen_len);
        for (int id : cids) fprintf(stderr, " %d", id);
        fprintf(stderr, "\n");
        return 0;
    }
    std::vector<int> ids;
    std::string err;
    double tok_s = 0.0;
    const bool ok = ink2::nb_detail::nb_run_decode(path, prompt_len, gen_len, shdir, ids, err, &tok_s);
    if (!ok) {
        fprintf(stderr, "nanbeige: %s\n", err.c_str());
        return 1;
    }
    fprintf(stderr, "[bench] nanbeige backend=VULKAN(nb) prompt=%d gen=%d", prompt_len, gen_len);
    if (gen_len > 0 && tok_s > 0) fprintf(stderr, " decode=%.2f tps", 1.0 / tok_s);
    fprintf(stderr, "\n[bench] ids");
    for (int id : ids) fprintf(stderr, " %d", id);
    fprintf(stderr, "\n");
    return 0;
}
