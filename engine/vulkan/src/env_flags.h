// env_flags.h - presence flags read once at startup (leg266). VALUE-reading envs (paths, numbers) stay as getenv.
#ifndef ENV_FLAGS_H
#define ENV_FLAGS_H
#include <cstdlib>
static const bool env_FA_BC = std::getenv("FA_BC") != nullptr;
static const bool env_PFSETS_DBG = std::getenv("PFSETS_DBG") != nullptr;
static const bool env_PF_GEMV = std::getenv("PF_GEMV") != nullptr;
static const bool env_PF_PHASE = std::getenv("PF_PHASE") != nullptr;
static const bool env_PF_TRACE = std::getenv("PF_TRACE") != nullptr;
static const bool env_Q4CM2 = std::getenv("Q4CM2") != nullptr;
static const bool env_Q4CM2GU_OFF = std::getenv("Q4CM2GU_OFF") != nullptr;
static const bool env_Q4CM2IQ = std::getenv("Q4CM2IQ") != nullptr;
static const bool env_Q4CM2Q4 = std::getenv("Q4CM2Q4") != nullptr;
static const bool env_Q4CM2Q5 = std::getenv("Q4CM2Q5") != nullptr;
static const bool env_Q4CM2Q6 = std::getenv("Q4CM2Q6") != nullptr;
static const bool env_Q4CM2Q8 = std::getenv("Q4CM2Q8") != nullptr;
static const bool env_Q4CM2TK = std::getenv("Q4CM2TK") != nullptr;
static const bool env_Q4CM2TK_DN = std::getenv("Q4CM2TK_DN") != nullptr;
static const bool env_Q4CM2TK_GU = std::getenv("Q4CM2TK_GU") != nullptr;
static const bool env_Q4CM2TN = std::getenv("Q4CM2TN") != nullptr;
static const bool env_Q4CM2TN_DN = std::getenv("Q4CM2TN_DN") != nullptr;
static const bool env_Q4CM2TN_GU = std::getenv("Q4CM2TN_GU") != nullptr;
static const bool env_Q4DENSE_TK = std::getenv("Q4DENSE_TK") != nullptr;
static const bool env_Q4EMBD_DEV = std::getenv("Q4EMBD_DEV") != nullptr;
static const bool env_Q4FADVISE_DBG = std::getenv("Q4FADVISE_DBG") != nullptr;
static const bool env_Q4FA_OFF = std::getenv("Q4FA_OFF") != nullptr;
static const bool env_Q4FA_UPSTREAM = std::getenv("Q4FA_UPSTREAM") != nullptr;
static const bool env_Q4GDNCM2_OFF = std::getenv("Q4GDNCM2_OFF") != nullptr;
static const bool env_Q4GRAPH = std::getenv("Q4GRAPH") != nullptr;
static const bool env_Q4GU_FUSED = std::getenv("Q4GU_FUSED") != nullptr;
static const bool env_Q4HOT_AUTO = std::getenv("Q4HOT_AUTO") != nullptr;
static const bool env_Q4HOT_CAL = std::getenv("Q4HOT_CAL") != nullptr;
static const bool env_Q4IDOT = std::getenv("Q4IDOT") != nullptr;
static const bool env_Q4MK_NWG = std::getenv("Q4MK_NWG") != nullptr;
static const bool env_Q4MK_ON = std::getenv("Q4MK_ON") != nullptr;
static const bool env_Q4MTP = std::getenv("Q4MTP") != nullptr;
static const bool env_Q4MTP_BUILD = std::getenv("Q4MTP_BUILD") != nullptr;
static const bool env_Q4MTP_DRAFT = std::getenv("Q4MTP_DRAFT") != nullptr;
static const bool env_Q4MTP_PROBE = std::getenv("Q4MTP_PROBE") != nullptr;
static const bool env_Q4MTP_SKIPBLOCK = std::getenv("Q4MTP_SKIPBLOCK") != nullptr;
static const bool env_Q4MTP_TRACE = std::getenv("Q4MTP_TRACE") != nullptr;
static const bool env_Q4MVLEGACY = std::getenv("Q4MVLEGACY") != nullptr;
static const bool env_Q4NILP = std::getenv("Q4NILP") != nullptr;
static const bool env_Q4NO_SPLIT = std::getenv("Q4NO_SPLIT") != nullptr;
static const bool env_Q4PFSETS = std::getenv("Q4PFSETS") != nullptr;
static const bool env_Q4PF_DMA2 = std::getenv("Q4PF_DMA2") != nullptr;
static const bool env_Q4PF_MEMCPY = std::getenv("Q4PF_MEMCPY") != nullptr;
static const bool env_Q4PF_NODRAIN = std::getenv("Q4PF_NODRAIN") != nullptr;
static const bool env_Q4PF_SKIPSTAGE = std::getenv("Q4PF_SKIPSTAGE") != nullptr;
static const bool env_Q4PF_STAGING = std::getenv("Q4PF_STAGING") != nullptr;
static const bool env_Q4QFUSE_DBG = std::getenv("Q4QFUSE_DBG") != nullptr;
static const bool env_Q4RESIDENT = std::getenv("Q4RESIDENT") != nullptr;
static const bool env_Q4ROUTE_ASYNC = std::getenv("Q4ROUTE_ASYNC") != nullptr;
static const bool env_Q4ROUTE_GPU = std::getenv("Q4ROUTE_GPU") != nullptr;
static const bool env_Q4RUN_NOPLE = std::getenv("Q4RUN_NOPLE") != nullptr;
static const bool env_Q4RUN_NO_Q8GATE = std::getenv("Q4RUN_NO_Q8GATE") != nullptr;
static const bool env_Q4RUN_PROFILE = std::getenv("Q4RUN_PROFILE") != nullptr;
static const bool env_Q4RUN_TRACE = std::getenv("Q4RUN_TRACE") != nullptr;
static const bool env_Q4SILU_TPOSE = std::getenv("Q4SILU_TPOSE") != nullptr;
static const bool env_Q4SKIPSTAGE = std::getenv("Q4SKIPSTAGE") != nullptr;
static const bool env_Q4SPLIT_FLUSH = std::getenv("Q4SPLIT_FLUSH") != nullptr;
static const bool env_Q4STAGE_DMA = std::getenv("Q4STAGE_DMA") != nullptr;
static const bool env_Q5K_PACKED = std::getenv("Q5K_PACKED") != nullptr;
static const bool env_Q6K_PACKED = std::getenv("Q6K_PACKED") != nullptr;
static const bool env_Q8ILP = std::getenv("Q8ILP") != nullptr;

static inline int env_i(const char* n, int d) { const char* v = std::getenv(n); return v ? std::atoi(v) : d; }
static const int env_i_Q4DENSE_TK = env_i("Q4DENSE_TK", 64);
static const int env_i_Q4CM2TN = env_i("Q4CM2TN", 64);
static const int env_i_Q4CM2TK = env_i("Q4CM2TK", 128);
static const int env_i_Q4CM2TN_GU = env_i("Q4CM2TN_GU", env_i_Q4CM2TN);
static const int env_i_Q4CM2TK_GU = env_i("Q4CM2TK_GU", env_i_Q4CM2TK);
static const int env_i_Q4CM2TN_DN = env_i("Q4CM2TN_DN", env_i_Q4CM2TN);
static const int env_i_Q4CM2TK_DN = env_i("Q4CM2TK_DN", env_i_Q4CM2TK);
static const int env_i_Q4HOT_CAL = env_i("Q4HOT_CAL", 16);
static const int env_i_Q4MK_NWG = env_i("Q4MK_NWG", 80);
static const bool env_Q4QFUSE = std::getenv("Q4QFUSE") != nullptr;
static const bool env_Q4DW_LOG = std::getenv("Q4DW_LOG") != nullptr;
#endif
