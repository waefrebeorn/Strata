// runner_config.h - typed, read-only view of the startup flags in env_flags.h (leg270).
// Field names prefixed f_; an int knob overrides its bool presence twin.
#ifndef RUNNER_CONFIG_H
#define RUNNER_CONFIG_H
#include "env_flags.h"
struct RunnerConfig {
    const char* f_fa_bc;
    bool f_pfsets_dbg;
    bool f_pf_gemv;
    bool f_pf_phase;
    bool f_pf_trace;
    bool f_q4cm2;
    bool f_q4cm2gu_off;
    bool f_q4cm2iq;
    bool f_q4cm2q4;
    bool f_q4cm2q5;
    bool f_q4cm2q6;
    bool f_q4cm2q8;
    int f_q4cm2tk;
    int f_q4cm2tk_dn;
    int f_q4cm2tk_gu;
    int f_q4cm2tn;
    int f_q4cm2tn_dn;
    int f_q4cm2tn_gu;
    int f_q4dense_tk;
    bool f_q4embd_dev;
    bool f_q4fadvise_dbg;
    bool f_q4fa_off;
    bool f_q4fa_upstream;
    bool f_q4gdncm2_off;
    bool f_q4graph;
    bool f_q4gu_fused;
    bool f_q4hot_auto;
    int f_q4hot_cal;
    bool f_q4idot;
    int f_q4mk_nwg;
    bool f_q4mk_on;
    bool f_q4mtp;
    bool f_q4mtp_build;
    bool f_q4mtp_draft;
    bool f_q4mtp_probe;
    bool f_q4mtp_skipblock;
    bool f_q4mtp_trace;
    bool f_q4mvlegacy;
    bool f_q4nilp;
    bool f_q4no_split;
    const char* f_q4pfsets;
    bool f_q4pf_dma2;
    bool f_q4pf_memcpy;
    bool f_q4pf_nodrain;
    bool f_q4pf_skipstage;
    bool f_q4pf_staging;
    bool f_q4qfuse_dbg;
    const char* f_q4resident;
    bool f_q4route_async;
    bool f_q4route_gpu;
    bool f_q4run_nople;
    bool f_q4run_no_q8gate;
    bool f_q4run_profile;
    bool f_q4run_trace;
    bool f_q4silu_tpose;
    bool f_q4skipstage;
    bool f_q4split_flush;
    bool f_q4stage_dma;
    bool f_q5k_packed;
    bool f_q6k_packed;
    bool f_q8ilp;
    bool f_q4qfuse;
    bool f_q4dw_log;
    const char* f_q4arena;
    const char* f_q4fadvise;
    const char* f_q4hotdump;
    const char* f_q4hotload;
    const char* f_q4hot_keep;
    const char* f_q4mtp_dump;
    const char* f_q4nb_after;
    const char* f_q4pack;
    const char* f_q4run_dump_ple;
    const char* f_q4run_pool_mib;
    const char* f_q4verify;
    const char* f_q4verify_standalone;
};
static const RunnerConfig cfg = {
    env_s_FA_BC,
    env_PFSETS_DBG,
    env_PF_GEMV,
    env_PF_PHASE,
    env_PF_TRACE,
    env_Q4CM2,
    env_Q4CM2GU_OFF,
    env_Q4CM2IQ,
    env_Q4CM2Q4,
    env_Q4CM2Q5,
    env_Q4CM2Q6,
    env_Q4CM2Q8,
    env_i_Q4CM2TK,
    env_i_Q4CM2TK_DN,
    env_i_Q4CM2TK_GU,
    env_i_Q4CM2TN,
    env_i_Q4CM2TN_DN,
    env_i_Q4CM2TN_GU,
    env_i_Q4DENSE_TK,
    env_Q4EMBD_DEV,
    env_Q4FADVISE_DBG,
    env_Q4FA_OFF,
    env_Q4FA_UPSTREAM,
    env_Q4GDNCM2_OFF,
    env_Q4GRAPH,
    env_Q4GU_FUSED,
    env_Q4HOT_AUTO,
    env_i_Q4HOT_CAL,
    env_Q4IDOT,
    env_i_Q4MK_NWG,
    env_Q4MK_ON,
    env_Q4MTP,
    env_Q4MTP_BUILD,
    env_Q4MTP_DRAFT,
    env_Q4MTP_PROBE,
    env_Q4MTP_SKIPBLOCK,
    env_Q4MTP_TRACE,
    env_Q4MVLEGACY,
    env_Q4NILP,
    env_Q4NO_SPLIT,
    env_s_Q4PFSETS,
    env_Q4PF_DMA2,
    env_Q4PF_MEMCPY,
    env_Q4PF_NODRAIN,
    env_Q4PF_SKIPSTAGE,
    env_Q4PF_STAGING,
    env_Q4QFUSE_DBG,
    env_s_Q4RESIDENT,
    env_Q4ROUTE_ASYNC,
    env_Q4ROUTE_GPU,
    env_Q4RUN_NOPLE,
    env_Q4RUN_NO_Q8GATE,
    env_Q4RUN_PROFILE,
    env_Q4RUN_TRACE,
    env_Q4SILU_TPOSE,
    env_Q4SKIPSTAGE,
    env_Q4SPLIT_FLUSH,
    env_Q4STAGE_DMA,
    env_Q5K_PACKED,
    env_Q6K_PACKED,
    env_Q8ILP,
    env_Q4QFUSE,
    env_Q4DW_LOG,
    env_s_Q4ARENA,
    env_s_Q4FADVISE,
    env_s_Q4HOTDUMP,
    env_s_Q4HOTLOAD,
    env_s_Q4HOT_KEEP,
    env_s_Q4MTP_DUMP,
    env_s_Q4NB_AFTER,
    env_s_Q4PACK,
    env_s_Q4RUN_DUMP_PLE,
    env_s_Q4RUN_POOL_MIB,
    env_s_Q4VERIFY,
    env_s_Q4VERIFY_STANDALONE,
};
#endif
