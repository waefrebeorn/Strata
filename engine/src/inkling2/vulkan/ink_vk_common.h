// ink_vk_common.h - Shared Vulkan host/device definitions, .strata v1.1 manifest parser,
// and zero-copy unified-memory loader for Inkling-2-Mini (24 physical -> 48 virtual visits).
// 100% MIT clean-room implementation.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "hy4_json.h"
#include "vk_rt.h"

#if !defined(__aarch64__) && !defined(__arm__)
// x86 host shim: GCC 12+ _Float16 for storage/convert paths (targets are aarch64).
#define __fp16 _Float16
#endif

#include "strata/artifact/strata_reader.hpp"
#include "strata/artifact/strata_layout.hpp"
#ifdef INK_VK_WITH_MODEL_FILE
#include "../ink_gguf_transcode.h"
#endif

namespace ink_vk {

// Weight formats used in Inkling-2-Mini .strata v1.1 Section 1 & Section 4
enum InkFmt : int32_t {
    FMT_S1_25 = 0,
    FMT_S1_5  = 1,
    FMT_S2    = 2,
    FMT_S3    = 3,
    FMT_S4    = 4,
    FMT_S5    = 5,
    FMT_S6    = 6,
    FMT_S8    = 8,
    FMT_SF4   = 15,   // Lossless NVFP4 (E2M1 + F8_E4M3/16w + 4x F32 header)
    FMT_MX8   = 16,   // Lossless MXFP8 (F8_E4M3 + UE8M0/32w)
    FMT_GGUF_RAW = 20,// Native lossless GGUF quant blocks (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ3_XXS/IQ4_NL/Q4_0/Q3_K/Q2_K/MXFP4/BF16/F16/F32)
    FMT_Q8ROW = 100,  // [N float32 scales][N * K int8]
    FMT_F32   = 101,
    FMT_BF16  = 102,
    FMT_F16   = 103,
};

inline bool gguf_type_has_vulkan_kernel(uint32_t t) noexcept {
    switch (t) {
        case 0: case 1: case 2: case 8:
        case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 20:
        case 21: case 22: case 23: case 30: case 39: case 40: case 42:
            return true;
        default:
            return false;
    }
}

inline int fmt_from_name(const std::string& s) {
    if (s == "F32" || s == "float32") return FMT_F32;
    if (s == "BF16" || s == "bfloat16") return FMT_BF16;
    if (s == "F16" || s == "float16") return FMT_F16;
    if (s == "Q8_ROW") return FMT_Q8ROW;
    if (s == "S1_25" || s == "S1.25") return FMT_S1_25;
    if (s == "S1_5" || s == "S1.5") return FMT_S1_5;
    if (s == "S2_K") return FMT_S2;
    if (s == "S3_K") return FMT_S3;
    if (s == "S4_K") return FMT_S4;
    if (s == "S5_K") return FMT_S5;
    if (s == "S6_K") return FMT_S6;
    if (s == "S8_K") return FMT_S8;
    if (s == "SF4") return FMT_SF4;
    if (s == "MX8") return FMT_MX8;
    fprintf(stderr, "[ink_vk] unknown tensor format: %s\n", s.c_str());
    return FMT_F32;
}

inline const char* fmt_name(int fmt) {
    switch (fmt) {
        case FMT_S1_25: return "S1.25";
        case FMT_S1_5:  return "S1.5";
        case FMT_S2:    return "S2_K";
        case FMT_S3:    return "S3_K";
        case FMT_S4:    return "S4_K";
        case FMT_S5:    return "S5_K";
        case FMT_S6:    return "S6_K";
        case FMT_S8:    return "S8_K";
        case FMT_SF4:   return "SF4";
        case FMT_MX8:   return "MX8";
        case FMT_GGUF_RAW: return "GGUF_RAW";
        case FMT_Q8ROW: return "Q8_ROW";
        case FMT_F32:   return "F32";
        case FMT_BF16:  return "BF16";
        case FMT_F16:   return "F16";
        default:        return "?";
    }
}

struct InkTensorInfo {
    std::string name;
    int fmt = FMT_F32;
    std::vector<int64_t> shape;
    uint64_t off = 0;    // relative to Section 1
    uint64_t bytes = 0;
    int64_t rows() const { return shape.size() > 1 ? shape[0] : 1; }
    int64_t cols() const { return shape.empty() ? 0 : shape.back(); }
};

struct InkCfg {
    int n_phys = 24;
    int n_visits = 48;
    int hidden = 2304;
    int inter = 1152;
    int vocab_padded = 201024;
    int vocab_unpadded = 200058;
    int n_head = 24;
    int n_kv = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int swa_win = 1024;
    int block_size = 6;
    int n_experts = 128;
    int top_k = 8;
    int core_start = 6;
    int core_end = 18;
    int num_passes = 3;
    int gate_rank = 64;
    int sconv_k = 4;
    int eos_id = 200006;
    int image_pad_id = 200054;
    float rms_eps = 1e-6f;
    float qk_l2_clip = 22.627416997969522f;
    float rel_l2_clip = 8.0f;
    float log_scale_alpha = 0.1f;
    int log_scale_floor = 8192;
    float logit_softcap = 30.0f;
    float situ_beta = 4.0f;
    float situ_lb = 25.0f;
    float route_scale = 8.0f;
    std::vector<int> is_swa;  // [n_phys], 1=local SWA-1024, 0=global

    // DSpark Block-8 Recurrent Markov config
    bool has_dspark = false;
    int dspark_layers = 3;
    int dspark_inter = 9216;
    int dspark_block_size = 8;
    int dspark_markov_rank = 256;
    float dspark_rope_theta = 1000000.0f;
    int dspark_swa_win = 1025;
    int dspark_taps[4] = {5, 23, 41, 48};
    int dspark_is_swa[3] = {1, 0, 1};

    int phys_for_visit(int v) const {
        const int clen = core_end - core_start;
        if (v < core_start) return v;
        if (v < core_start + num_passes * clen) return core_start + ((v - core_start) % clen);
        return core_end + (v - core_start - num_passes * clen);
    }
    int pass_for_visit(int v) const {
        const int clen = core_end - core_start;
        if (v < core_start || v >= core_start + num_passes * clen) return 0;
        return (v - core_start) / clen;
    }
};

struct InkManifest {
    InkCfg c;
    std::string build;
    std::string chat_template;
    std::string tokenizer_json;
    std::unordered_map<std::string, InkTensorInfo> T;
    std::unordered_map<std::string, InkTensorInfo> D;  // dspark tensors

    bool has(const std::string& n) const { return T.count(n) > 0; }
    const InkTensorInfo& get(const std::string& n) const {
        auto it = T.find(n);
        if (it == T.end()) {
            fprintf(stderr, "[ink_vk] missing trunk tensor: %s\n", n.c_str());
            exit(2);
        }
        return it->second;
    }
    bool has_d(const std::string& n) const { return D.count(n) > 0; }
    const InkTensorInfo& get_d(const std::string& n) const {
        auto it = D.find(n);
        if (it == D.end()) {
            fprintf(stderr, "[ink_vk] missing dspark tensor: %s\n", n.c_str());
            exit(2);
        }
        return it->second;
    }
};

// GPU-side expert descriptor matching ink_vk_codecs.vulkan (16 bytes)
struct InkExpertDev {
    uint64_t body_off;   // byte offset inside sec4_piece_bufs[chunk_idx]
    uint32_t dn_off;
    uint8_t gu_code;
    uint8_t dn_code;
    uint16_t chunk_idx;  // flat dl-wrap piece index into sec4_piece_bufs / the sec4[] array
};
static_assert(sizeof(InkExpertDev) == 16, "InkExpertDev must be 16 B");

// GPU-side attention dispatch arguments matching ink_vk_ops.vulkan
struct InkAttnArgs {
    int32_t M;           // total tokens in batch
    int32_t is_swa;      // 1 = SWA-1024 ring, 0 = global
    int32_t swa_win;     // 1024
    int32_t rel_extent;  // 1024
    int32_t kv_stride;   // per-slot KV capacity in tokens (1024 for SWA, max_ctx for global)
    int32_t kv_fp8;      // 0 = FP16, 1 = FP8_E4M3
    float scale;         // 1 / sqrt(128)
    int32_t pad;
};
static_assert(sizeof(InkAttnArgs) == 32, "InkAttnArgs must be 32 B");

// Parse Section 0 JSON of Inkling-2-Mini .strata v1.1
inline bool parse_ink_manifest(const std::string& json_text, InkManifest& m, std::string& err) {
    try {
        hy4::JVal root = hy4::json_parse(json_text);
        if (const auto* b = root.get("build")) m.build = b->str();
        if (const auto* ct = root.get("chat_template")) m.chat_template = ct->str();
        if (const auto* tj = root.get("tokenizer_json")) m.tokenizer_json = tj->str();

        const hy4::JVal& cfg = root.at("config");
        const hy4::JVal& tc = cfg.at("text_config");
        InkCfg& c = m.c;
        if (const auto* v = cfg.get("eos_token_id")) c.eos_id = (int)v->i();
        c.n_phys = (int)tc.at("num_hidden_layers").i();
        c.hidden = (int)tc.at("hidden_size").i();
        c.inter = (int)tc.at("intermediate_size").i();
        c.vocab_padded = (int)tc.at("vocab_size").i();
        if (const auto* v = tc.get("unpadded_vocab_size")) c.vocab_unpadded = (int)v->i();
        c.n_head = (int)tc.at("num_attention_heads").i();
        c.n_kv = (int)tc.at("num_key_value_heads").i();
        c.head_dim = (int)tc.at("head_dim").i();
        if (const auto* v = tc.get("d_rel")) c.d_rel = (int)v->i();
        if (const auto* v = tc.get("rel_extent")) c.rel_extent = (int)v->i();
        if (const auto* v = tc.get("sliding_window_size")) c.swa_win = (int)v->i();
        if (const auto* v = tc.get("n_layers_per_attn_res_block")) c.block_size = (int)v->i();
        if (const auto* v = tc.get("n_routed_experts")) c.n_experts = (int)v->i();
        if (const auto* v = tc.get("num_experts_per_tok")) c.top_k = (int)v->i();
        if (const auto* v = tc.get("rms_norm_eps")) c.rms_eps = (float)v->f();
        if (const auto* v = tc.get("qk_l2_clip_threshold")) c.qk_l2_clip = (float)v->f();
        if (const auto* v = tc.get("rel_l2_clip_threshold")) c.rel_l2_clip = (float)v->f();
        if (const auto* v = tc.get("log_scaling_alpha")) c.log_scale_alpha = (float)v->f();
        if (const auto* v = tc.get("log_scaling_n_floor")) c.log_scale_floor = (int)v->i();
        if (const auto* v = tc.get("final_logit_softcapping")) c.logit_softcap = (float)v->f();
        if (const auto* v = tc.get("mlp_gate_softcap")) c.situ_beta = (float)v->f();
        if (const auto* v = tc.get("mlp_up_softcap")) c.situ_lb = (float)v->f();
        if (const auto* v = tc.get("route_scale")) c.route_scale = (float)v->f();

        c.is_swa.assign(c.n_phys, 0);
        if (const auto* locs = tc.get("local_layer_ids")) {
            for (const auto& lid : locs->a) {
                int id = (int)lid.i();
                if (id >= 0 && id < c.n_phys) c.is_swa[id] = 1;
            }
        }
        if (const auto* lc = tc.get("loop_config")) {
            c.core_start = (int)lc->at("core_start").i();
            c.core_end = (int)lc->at("core_end").i();
            c.num_passes = (int)lc->at("num_passes").i();
            c.gate_rank = (int)lc->at("gate_rank").i();
        }
        c.n_visits = c.core_start + c.num_passes * (c.core_end - c.core_start) + (c.n_phys - c.core_end);

        if (const auto* mc = cfg.get("mtp_config")) {
            c.dspark_layers = (int)mc->at("num_hidden_layers").i();
            c.dspark_inter = (int)mc->at("intermediate_size").i();
            c.dspark_block_size = (int)mc->at("block_size").i();
            c.dspark_markov_rank = (int)mc->at("markov_rank").i();
            if (const auto* v = mc->get("rope_theta")) c.dspark_rope_theta = (float)v->f();
            if (const auto* v = mc->get("sliding_window_size")) c.dspark_swa_win = (int)v->i() + 1;
            if (const auto* tl = mc->get("target_layer_ids")) {
                for (size_t i = 0; i < std::min<size_t>(4, tl->a.size()); ++i) c.dspark_taps[i] = (int)tl->a[i].i();
            }
            for (int i = 0; i < 3; ++i) c.dspark_is_swa[i] = 0;
            if (const auto* ll = mc->get("local_layer_ids")) {
                for (const auto& x : ll->a) {
                    int id = (int)x.i();
                    if (id >= 0 && id < 3) c.dspark_is_swa[id] = 1;
                }
            }
        }

        for (const auto& t : root.at("trunk_tensors").a) {
            InkTensorInfo ti;
            ti.name = t.at("name").str();
            ti.fmt = fmt_from_name(t.at("format").str());
            for (const auto& d : t.at("shape").a) ti.shape.push_back(d.i());
            ti.off = (uint64_t)t.at("offset").i();
            ti.bytes = (uint64_t)t.at("bytes").i();
            m.T[ti.name] = std::move(ti);
        }
        if (const auto* dt = root.get("dspark_tensors")) {
            for (const auto& t : dt->a) {
                InkTensorInfo ti;
                ti.name = t.at("name").str();
                ti.fmt = fmt_from_name(t.at("format").str());
                for (const auto& d : t.at("shape").a) ti.shape.push_back(d.i());
                ti.off = (uint64_t)t.at("offset").i();
                ti.bytes = (uint64_t)t.at("bytes").i();
                m.D[ti.name] = std::move(ti);
            }
            c.has_dspark = !m.D.empty();
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("parse_ink_manifest: ") + e.what();
        return false;
    }
}

// Loaded Inkling-2-Mini .strata v1.1 model mapped zero-copy into Apple Silicon Unified Memory
struct InkVulkanModel {
    InkManifest man;
    std::string path;
    int fd = -1;
    uint8_t* base = nullptr;
    size_t fsize = 0;
    size_t map_len = 0;
    uint64_t sec1_off = 0, sec1_bytes = 0;
    uint64_t sec4_off = 0, sec4_bytes = 0;
    uint8_t format_minor = 0;
    bool page16k = false;                  // the 16 KiB-aligned .strata layout (SQ-20 v2 and later): the only pack DFlash 2 is validated on (strata_layout.hpp)
    static constexpr size_t kMaxSec4Chunks = 4;
    vk::Buffer sec1_buf;                  // zero-copy wrap over Section 1 (trunk + DSpark)
    // wakeup #63: sec1 wrap hoisted onto a thread during the expert-plan
    // CPU phase; consumed by do_wraps step 1 when sec1_early_done_ is set.
    vk::Buffer sec1_buf_early_;
    uint64_t sec1_map_len_early_ = 0;
    bool sec1_early_done_ = false;
    bool sec1_early_used_ = false;
    std::string sec1_early_err_;
    uint64_t sec1_map_off = 0;
    vk::Buffer sec4_bufs[kMaxSec4Chunks]; // 1..4 page-aligned zero-copy Vulkan buffers over Section 4
    size_t n_sec4_chunks = 0;
    // One descriptor element per dl-wrap piece of the buffers above: an arrayed
    // binding resolves each element to a single BufferImpl, so InkExpertDev
    // addresses experts by (flat piece index, offset inside that piece).
    std::vector<vk::Buffer> sec4_piece_bufs;
    static constexpr size_t kMaxSec4Pieces = 64;  // == sec4[] extent in ink_moe_common.glsl
    vk::Buffer expert_dev_buf;            // [24 * 128] InkExpertDev
    vk::Buffer msg_queries_buf;           // [12 * 4 * 2304] F32 pre-stacked cross-pass queries
    vk::Buffer static_sconv_buf;          // [24 * (1024+1024+2304+2304) * 4] F32 pre-oriented [C, 4] lag3..lag0
    vk::Buffer rel_proj_pad_buf;          // [24 * 16 * 1025] F32 zero-padded col 1024
    vk::Buffer rel_proj_t_f16_buf;        // [24 * 1025 * 16] FP16 transposed (L1-hot for Vulkan 4 FlashAttention-2!)
    std::vector<InkExpertDev> experts;     // [24 * 128] indexed by layer * 128 + expert_id
    std::vector<uint16_t> vram_load_order; // [3072] 3x loop-weighted priority order from Section 3
    // WuBu Stage B pool state (persisted for adapt swaps; see adapt_pool_swaps)
    vk::Buffer pool_buf_;
    std::vector<uint64_t> pool_off_of_, exp_body_bytes_, orig_off_;
    bool pool_h2d_ = false;  // wakeup #57: INK_VK_POOL_H2D escape
    bool pool_xfer_pending_ = false;  // wakeup #65: async D2D fill in flight (slot 7)
    std::vector<uint16_t> orig_chunk_;
    uint64_t pool_bytes_total_ = 0;
    uint16_t pool_piece_idx_ = 0;
    bool pool_on_ = false;
    double t_load = 0.0;

    // Offsets into static_sconv_buf (in floats) per physical layer
    static constexpr size_t kSconvLayerFloats = (1024 + 1024 + 2304 + 2304) * 4;
    static constexpr size_t kSconvKOff = 0;
    static constexpr size_t kSconvVOff = 1024 * 4;
    static constexpr size_t kSconvAttnOff = 2048 * 4;
    static constexpr size_t kSconvMlpOff = (2048 + 2304) * 4;

    ~InkVulkanModel() {
        if (base && base != MAP_FAILED) munmap(base, map_len);
        if (fd >= 0) ::close(fd);
    }

    bool load(vk::Context& cx, const std::string& p, std::string& err) {
        double t0 = vk::now_s();
        path = p;

        // Read header + Section 0 + Section 3 directly (supporting v1.1 34 B Section 3 entries!)
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open " + p;
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 4096) {
            err = "invalid .strata file size: " + p;
            return false;
        }
        fsize = (size_t)st.st_size;

        // Use StrataFileReader for Section 0 ZSTD manifest decompression (works for both v1.0 and v1.1 headers;
        // note stock v1.0 StrataFileReader rejects 34 B Section 3 entries, so read header/sec0/sec3 manually with zstd!)
        uint8_t frame[4096];
        if (::pread(fd, frame, 4096, 0) != 4096) {
            err = "short read on 4 KiB header frame";
            return false;
        }
        // magic, 6 sections, and which header layout (4 KiB or 16 KiB aligned) this file has: strata_layout.hpp
        strata::artifact::StrataHeader shdr;
        if (!strata::artifact::strata_parse_header_frame(frame, 4096, (uint64_t)fsize, shdr, err)) {
            return false;
        }
        format_minor = (uint8_t)(shdr.flags & 0xFFu);
        page16k = (shdr.layout == strata::artifact::StrataLayout::Page16K);
        const strata::artifact::StrataSectionEntry* secs = shdr.sections;
        sec1_off = secs[1].file_offset;
        sec1_bytes = secs[1].byte_length;
        sec4_off = secs[4].file_offset;
        sec4_bytes = secs[4].byte_length;

        // Decompress Section 0 manifest via StrataFileReader helper or ZSTD
        std::string manifest_json;
        if (!read_section0_json(fd, secs[0].file_offset, secs[0].byte_length, manifest_json, err)) {
            return false;
        }
        if (!parse_ink_manifest(manifest_json, man, err)) {
            return false;
        }

        // Read Section 3 (v1.1: 32 B StrataExpertEntry + 2 B uint16 vram_load_order when flags & 1)
        const size_t n_total = (size_t)man.c.n_phys * (size_t)man.c.n_experts;
        experts.assign(n_total, InkExpertDev{0, 0, 0, 0, 0});
        std::vector<uint64_t> exp_body_bytes(n_total, 0);
        vram_load_order.clear();
        if (secs[3].byte_length > 0) {
            std::vector<uint8_t> s3(secs[3].byte_length);
            if (::pread(fd, s3.data(), s3.size(), (off_t)secs[3].file_offset) != (ssize_t)s3.size()) {
                err = "short read on Section 3";
                return false;
            }
            const bool has_order = (secs[3].flags & 1u) != 0;
            // the 16 KiB layout pads Section 3: the entry count is then the manifest's (layers x experts), not length / 34
            size_t n_ent = 0;
            if (!strata::artifact::strata_section3_entry_count(shdr, s3.size(), has_order,
                                                               shdr.layout == strata::artifact::StrataLayout::Page16K ? n_total : 0, n_ent, err)) {
                return false;
            }
            const size_t dir_bytes = n_ent * 32;
            const auto* ents = reinterpret_cast<const strata::artifact::StrataExpertEntry*>(s3.data());
            for (size_t i = 0; i < std::min(n_ent, n_total); ++i) {
                const size_t layer = i / (size_t)man.c.n_experts;
                const size_t gid = layer * (size_t)man.c.n_experts + ents[i].expert_id;
                if (gid < n_total) {
                    experts[gid] = InkExpertDev{
                        ents[i].body_offset,
                        ents[i].dn_offset,
                        ents[i].gu_code_id,
                        ents[i].dn_code_id,
                        0,
                    };
                    exp_body_bytes[gid] = ents[i].body_bytes;
                }
            }
            if (has_order && s3.size() >= dir_bytes + n_ent * 2) {
                vram_load_order.resize(n_ent);
                std::memcpy(vram_load_order.data(), s3.data() + dir_bytes, n_ent * 2);
            }
        }

        // Zero-copy mmap entire .strata file and wrap Section 1 & Section 4 cleanly within maxBufferLength!
        const size_t pg = 16384;
        map_len = (fsize + pg - 1) / pg * pg;
        void* m = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) {
            err = "mmap failed for " + p;
            return false;
        }
        base = static_cast<uint8_t*>(m);
        if (!wrap_model_buffers(cx, exp_body_bytes, err)) {
            return false;
        }

        // Upload compact metadata & pre-oriented tables to GPU
        expert_dev_buf = cx.alloc_device(experts.size() * sizeof(InkExpertDev));
        cx.transfer({vk::Context::write(expert_dev_buf, 0, experts.data(), experts.size() * sizeof(InkExpertDev))});

        prepare_preoriented_tables(cx);


        const size_t max_buf = cx.max_buffer_length();
        t_load = vk::now_s() - t0;
        fprintf(stderr,
                "[ink_vk] loaded %s (build=%s, minor=%u, %.2f GiB, trunk=%zu, dspark=%zu, experts=%zu, vram_order=%zu, sec4_bufs=%zu) in %.2fs (workSet=%.1f GiB, maxBuf=%.1f GiB)\n",
                p.c_str(), man.build.c_str(), format_minor, fsize / (1024.0 * 1024.0 * 1024.0),
                man.T.size(), man.D.size(), experts.size(), vram_load_order.size(), n_sec4_chunks, t_load,
                cx.recommended_working_set() / (1024.0 * 1024.0 * 1024.0),
                max_buf / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    // Wrap Section 1 and Section 4 as separate page-aligned zero-copy Vulkan buffers, splitting Section 4
    // into up to kMaxSec4Chunks buffers when Section 4 > maxBufferLength (fixes #6630 out-of-bounds sec4 read!).
    // Sec1 wrap on a side thread (wakeup #63): identical math to do_wraps
    // step 1. Runs while the main thread does the expert-plan CPU phase
    // (no Vulkan calls there), so Impl has a single writer at all times.
    // Poll the async pool D2D fill (slot 7) to completion. Called by the
    // backend after runner init (wakeup #70): D2D overlaps load-tail +
    // runner-init CPU work; nothing reads the pool before first forward.
    // (wakeup #65 fix: first cut polled only in load(), missing GGUF path.)
    void wait_pool_xfer(vk::Context& cx) {
        if (!pool_xfer_pending_) return;
        const double w0 = vk::now_s();
        while (!cx.xfer_event_set(7)) std::this_thread::yield();
        pool_xfer_pending_ = false;
        if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: pool D2D waited %.3fs\n", vk::now_s() - w0);
    }

    void early_sec1_wrap(vk::Context& cx) {
        const uint64_t pg = 16384ull;
        const uint64_t hw_max_buf = (cx.max_buffer_length() / pg) * pg;
        sec1_map_off = (sec1_off / pg) * pg;
        const uint64_t sec1_end_pg = std::min<uint64_t>(map_len, ((sec1_off + sec1_bytes + pg - 1) / pg) * pg);
        sec1_map_len_early_ = std::max<uint64_t>(pg, sec1_end_pg > sec1_map_off ? (sec1_end_pg - sec1_map_off) : pg);
        if (sec1_map_len_early_ <= hw_max_buf) {
            sec1_buf_early_ = cx.wrap(base + sec1_map_off, sec1_map_len_early_);
        } else {
            sec1_buf_early_ = cx.wrap(base + sec1_map_off, sec1_map_len_early_, 1ull << 30);
        }
        for (const auto* tab : {&man.T, &man.D}) {
            for (const auto& kv : *tab) {
                const uint64_t at = (sec1_off - sec1_map_off) + kv.second.off;
                if (sec1_buf_early_.span_at(at) < kv.second.bytes) {
                    sec1_early_err_ = "Section 1 tensor " + kv.first + " (" + std::to_string(kv.second.bytes) +
                                      " bytes) crosses a device buffer chunk; its tail would read as zeros";
                    return;
                }
            }
        }
        sec1_early_done_ = true;
    }

    bool wrap_model_buffers(vk::Context& cx, const std::vector<uint64_t>& exp_body_bytes, std::string& err) {
        exp_body_bytes_ = exp_body_bytes;
        const double tw0 = vk::now_s();
        const uint64_t pg = 16384ull;
        const uint64_t hw_max_buf = (cx.max_buffer_length() / pg) * pg;
        uint64_t eff_max_buf = hw_max_buf;
        if (const char* ev = std::getenv("INK_VK_MAX_BUF_MB")) {
            const uint64_t mb = std::strtoull(ev, nullptr, 10);
            if (mb >= 256ull) {
                const uint64_t cap = ((mb << 20) / pg) * pg;
                if (cap < eff_max_buf) eff_max_buf = cap;
            }
        }

        // WuBu Stage B: device-local hot-expert pool. On discrete GPUs the
        // sec4 wraps below overflow the heap into host-mirror pieces and the
        // GPU reads experts over PCIe (~32 GB/s measured here vs ~250 GB/s
        // VRAM). Claim pool bytes FIRST (by load-order priority), copy bodies
        // from the arena, point resident InkExpertDev entries at the pool
        // piece; cold experts stay in the wraps. INK_VK_EXPERT_POOL_MB caps
        // (0=off); unset = auto from vram_free() - trunk - workspace reserve.
        // UMA (vram_free()==0) stays off exactly as before.
        // Wraps body as a lambda so it can overlap the pool copy on a
        // thread (wakeup #50): imports append to Impl bufs; the pool
        // copy's transfer() allocates no Impl buffers when staging is
        // pre-reserved below, so the wrap thread is the only writer.
        // Escape: INK_VK_NO_WRAP_ASYNC=1.
        uint64_t sec1_map_len = 0, s4_start = 0, s4_end = 0, overlap = 0;
        uint64_t chunk_start[kMaxSec4Chunks]{};
        uint64_t chunk_end[kMaxSec4Chunks]{};
        auto do_wraps = [&]() -> bool {
            // 1. Wrap Section 1 (trunk + DSpark) -- or take the early thread's
            // result (wakeup #63) when it ran.
            if (sec1_early_done_ || !sec1_early_err_.empty()) {
                sec1_buf = sec1_buf_early_;
                sec1_map_len = sec1_map_len_early_;
                sec1_early_used_ = true;
                if (!sec1_early_err_.empty()) { err = sec1_early_err_; return false; }
            } else {
            sec1_map_off = (sec1_off / pg) * pg;
            const uint64_t sec1_end_pg = std::min<uint64_t>(map_len, ((sec1_off + sec1_bytes + pg - 1) / pg) * pg);
            sec1_map_len = std::max<uint64_t>(pg, sec1_end_pg > sec1_map_off ? (sec1_end_pg - sec1_map_off) : pg);
            if (sec1_map_len <= hw_max_buf) {
                sec1_buf = cx.wrap(base + sec1_map_off, sec1_map_len);
            } else {
                sec1_buf = cx.wrap(base + sec1_map_off, sec1_map_len, 1ull << 30);
            }
            // A binding reaches only its own chunk, so a tensor running past that chunk would read zeros there.
            for (const auto* tab : {&man.T, &man.D}) {
                for (const auto& kv : *tab) {
                    const uint64_t at = (sec1_off - sec1_map_off) + kv.second.off;
                    if (sec1_buf.span_at(at) < kv.second.bytes) {
                        err = "Section 1 tensor " + kv.first + " (" + std::to_string(kv.second.bytes) +
                              " bytes) crosses a device buffer chunk; its tail would read as zeros";
                        return false;
                    }
                }
            }

            }  // end inline sec1 wrap (or early-thread result above)
            if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: wrap sec1 done %.2fs\n", vk::now_s() - tw0);

            // 2. Partition Section 4 into 1..kMaxSec4Chunks page-aligned Vulkan buffers with minimal expert-aligned overlap
            uint64_t max_eb = 0;
            for (uint64_t eb : exp_body_bytes) max_eb = std::max(max_eb, eb);
            s4_start = (sec4_off / pg) * pg;
            s4_end = std::min<uint64_t>(map_len, ((sec4_off + sec4_bytes + pg - 1) / pg) * pg);
            if (s4_end <= s4_start) s4_end = std::min<uint64_t>(map_len, s4_start + pg);

            overlap = ((max_eb + 2 * pg - 1) / pg) * pg;
            if (eff_max_buf <= overlap) {
                err = "INK_VK_MAX_BUF_MB too small for expert size";
                return false;
            }

            n_sec4_chunks = 0;
            uint64_t cur = s4_start;
            while (cur < s4_end) {
                if (n_sec4_chunks >= kMaxSec4Chunks) {
                    err = "Section 4 (" + std::to_string((s4_end - s4_start) >> 20) + " MiB) exceeds " +
                          std::to_string(kMaxSec4Chunks) + " Vulkan buffers of " +
                          std::to_string(eff_max_buf >> 20) + " MiB each";
                    return false;
                }
                const uint64_t end = std::min<uint64_t>(s4_end, cur + eff_max_buf);
                chunk_start[n_sec4_chunks] = cur;
                chunk_end[n_sec4_chunks] = end;
                sec4_bufs[n_sec4_chunks] = cx.wrap(base + cur, end - cur);
                if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: wrap sec4 chunk %zu done %.2fs\n", (size_t)n_sec4_chunks, vk::now_s() - tw0);
                ++n_sec4_chunks;
                if (end >= s4_end) break;
                cur = ((end - overlap) / pg) * pg;
            }
            if (n_sec4_chunks == 0) {
                err = "failed to wrap Section 4 Vulkan buffer";
                return false;
            }

            return true;
        };
        bool wraps_async = false;
        bool wrap_ok = true;
        std::thread wrap_thread;
        pool_off_of_.assign(experts.size(), UINT64_MAX);
        {
            uint64_t cap_mb = ~0ull;
            bool disabled = false;
            if (const char* ev = std::getenv("INK_VK_EXPERT_POOL_MB")) {
                const uint64_t mb = std::strtoull(ev, nullptr, 10);
                if (mb == 0) disabled = true; else cap_mb = mb;
            }
            const uint64_t free0 = cx.vram_free();
            // +128MiB slack: sec1 wrap req needs page-rounded map_len +
            // alignment over sec1_bytes; avail==sec1_bytes fails cap0 and
            // the 512MiB retry grid then crosses the embed tensor.
            // Was 1664MiB (Stage-B embed-crossing era, before the reserve_vram
            // preset below accounted pool->sec1->runner shares). Measured
            // @512/128 on RTX 5050: 1664->744 experts 9.1tps, 1024->905 9.8,
            // 512->1025(capped <4GiB) 10.5-11.1. Env INK_VK_POOL_RESERVE_MB overrides.
            // Early sec1 wrap already placed its bytes: don't reserve twice.
            const uint64_t sec1_reserve = sec1_early_done_ ? 0 : sec1_bytes;  // joined before wrap_model_buffers: done_ is final here
            uint64_t reserve = sec1_reserve + (512ull << 20);
            if (const char* ev = std::getenv("INK_VK_POOL_RESERVE_MB"))
                reserve = sec1_reserve + (std::strtoull(ev, nullptr, 10) << 20);
            uint64_t budget = 0;
            if (!disabled && free0 > reserve) budget = free0 - reserve;
            if (budget > (cap_mb << 20)) budget = cap_mb << 20;
            // ED_BODY reads body_off as u32 (ink_moe_common.glsl LDU32): pool
            // slots must stay < 4GiB or stored offsets wrap and resident
            // experts silently read wrong bytes (measured: 4112MiB pool flips
            // tokens, 3599MiB correct). Cap claim below 4GiB with margin.
            const uint64_t pool_u32_cap = 0x100000000ull - (16ull << 20);
            if (budget > pool_u32_cap) budget = pool_u32_cap;
            if (budget >= (64ull << 20)) {
                std::vector<uint32_t> order;
                if (vram_load_order.size() == experts.size() && !vram_load_order.empty())
                    for (uint16_t g : vram_load_order)
                        if (g < experts.size()) order.push_back(g);
                if (order.empty()) {
                    const size_t ne = man.c.n_experts ? man.c.n_experts : 128;
                    for (size_t e = 0; e < ne; ++e)
                        for (size_t g = e; g < experts.size(); g += ne)
                            order.push_back((uint32_t)g);
                }
                // Selection pass (round-robin order decides the resident SET
                // under budget), then slot reassignment in gid order so dst
                // offsets are src-monotonic: the D2D fill can merge per-layer
                // runs into ~48 big copies instead of ~1000 small ones
                // (wakeup #58; per-copy overhead dominated at ~0.19s).
                uint64_t pool_bytes = 0;
                for (uint32_t g : order) {
                    const uint64_t eb = (g < exp_body_bytes.size()) ? exp_body_bytes[g] : 0;
                    if (!eb) continue;
                    const uint64_t slot = (pool_bytes + 63ull) & ~63ull;
                    if (slot + eb > budget) continue;
                    pool_off_of_[g] = slot;
                    pool_bytes = slot + eb;
                }
                {
                    uint64_t reassigned = 0;
                    for (size_t g = 0; g < experts.size(); ++g) {
                        if (pool_off_of_[g] == UINT64_MAX) continue;
                        const uint64_t slot = (reassigned + 63ull) & ~63ull;
                        pool_off_of_[g] = slot;
                        reassigned = slot + exp_body_bytes[g];
                    }
                    pool_bytes = reassigned;
                }
                if (pool_bytes >= (64ull << 20)) {
                    // Preset the reserve BEFORE claiming: picks then account
                    // pool (now) -> sec1 wrap (next) -> runner headroom (kept),
                    // instead of sec4 wraps eating the runner's share.
                    if (free0 > pool_bytes + sec1_bytes + (128ull << 20))
                        cx.reserve_vram(free0 - pool_bytes - sec1_bytes - (128ull << 20));
                    pool_buf_ = cx.alloc_device(pool_bytes);
                    // Pool fill (wakeup #57): default D2D from the sec4 wraps
                    // after join+remap -- the pool bytes crossed PCIe once
                    // already inside the wraps; H2D from the host arena would
                    // cross them a second time (~4 GiB). INK_VK_POOL_H2D=1
                    // restores the overlapped H2D fill (escape).
                    pool_h2d_ = std::getenv("INK_VK_POOL_H2D") != nullptr;
                    wraps_async = !std::getenv("INK_VK_NO_WRAP_ASYNC");
                    if (wraps_async) {
                        if (pool_h2d_) {
                            size_t batch = 0, cnt = 0;
                            for (size_t g = 0; g < experts.size() && cnt < 128; ++g) {
                                if (pool_off_of_[g] == UINT64_MAX) continue;
                                batch += (size_t)exp_body_bytes[g];
                                ++cnt;
                            }
                            cx.reserve_transfer(batch);
                        }
                        wrap_thread = std::thread([&] { wrap_ok = do_wraps(); });
                    }
                    if (pool_h2d_) {
                        std::vector<vk::Context::Transfer> ws;
                        for (size_t g = 0; g < experts.size(); ++g) {
                            if (pool_off_of_[g] == UINT64_MAX) continue;
                            ws.push_back(vk::Context::write(pool_buf_, pool_off_of_[g],
                                base + sec4_off + experts[g].body_off,
                                (size_t)exp_body_bytes[g]));
                            if (ws.size() >= 128) { cx.transfer(ws); ws.clear(); }
                        }
                        if (!ws.empty()) cx.transfer(ws);
                    }
                    size_t n_res = 0;
                    for (uint64_t v : pool_off_of_) if (v != UINT64_MAX) ++n_res;
                    pool_bytes_total_ = pool_bytes;
                    pool_on_ = pool_buf_.handle != nullptr;
                    orig_chunk_.assign(experts.size(), 0);
                    orig_off_.assign(experts.size(), 0);
                    fprintf(stderr,
                        "[ink_vk] expert pool: %.2f MiB claimed device-local, %zu/%zu experts resident (free0=%.2f GiB)\n",
                        pool_bytes_total_ / 1048576.0, n_res, experts.size(),
                        free0 / 1073741824.0);
                }
            }
        }

        if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: expert pool copy %.2fs\n", vk::now_s() - tw0);
        if (wraps_async) {
            wrap_thread.join();
            if (!wrap_ok) return false;
        } else if (!do_wraps()) {
            return false;
        }
        if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: sec1+sec4 wraps %.2fs\n", vk::now_s() - tw0);
        // 3. Flatten each buffer's dl-wrap pieces into sec4_piece_bufs, then remap every
        //    expert's (body_off, chunk_idx) to (flat piece index, offset inside that piece).
        //    A bound descriptor element covers only ONE piece (~cap bytes), so an expert
        //    addressed as (buffer, offset-in-buffer) reads past the bound range once its
        //    body lands in piece 1+ (robustBufferAccess zero-fill -> NaN scales).
        std::vector<uint64_t> piece_abs;
        for (size_t c = 0; c < n_sec4_chunks; ++c) {
            const vk::Buffer& w = sec4_bufs[c];
            const bool gridded = (w.chunks && !w.chunks->empty());
            const size_t np = gridded ? w.chunks->size() : 1;
            const uint64_t cap = gridded ? (uint64_t)w.stride
                                         : (chunk_end[c] - chunk_start[c]);
            const uint64_t ovlp = std::min<uint64_t>(16ull << 20, cap / 8);
            for (size_t j = 0; j < np; ++j) {
                const uint64_t ps = chunk_start[c] + j * cap;
                const uint64_t pe = std::min<uint64_t>(
                    chunk_end[c], ps + cap + (j + 1 < np ? ovlp : 0));
                vk::Buffer pb;
                pb.handle = gridded ? (*w.chunks)[j] : w.handle;
                pb.ptr = w.ptr ? (uint8_t*)w.ptr + (size_t)j * cap : nullptr;
                pb.bytes = pe - ps;
                sec4_piece_bufs.push_back(pb);
                piece_abs.push_back(ps);
            }
        }
        if (pool_buf_.handle) {
            vk::Buffer pb;
            pb.handle = pool_buf_.handle;
            pb.ptr = nullptr;
            pb.bytes = pool_bytes_total_;
            pool_piece_idx_ = (uint16_t)sec4_piece_bufs.size();
            sec4_piece_bufs.push_back(pb);
        }
        if (sec4_piece_bufs.size() > kMaxSec4Pieces) {
            err = "Section 4 spans " + std::to_string(sec4_piece_bufs.size()) +
                  " dl-wrap pieces, over the sec4[] descriptor array size (" +
                  std::to_string(kMaxSec4Pieces) + ")";
            return false;
        }
        if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: flatten done %.2fs\n", vk::now_s() - tw0);
        for (size_t gid = 0; gid < experts.size(); ++gid) {
            const uint64_t eb = (gid < exp_body_bytes.size()) ? exp_body_bytes[gid] : 0;
            if (eb == 0) {
                experts[gid].chunk_idx = 0;
                continue;
            }
            const uint64_t abs_start = sec4_off + experts[gid].body_off;
            const uint64_t abs_end = abs_start + eb;
            bool placed = false;
            for (size_t k = 0; k < sec4_piece_bufs.size(); ++k) {
                const uint64_t pe = piece_abs[k] + sec4_piece_bufs[k].bytes;
                if (abs_start >= piece_abs[k] && abs_end <= pe) {
                    experts[gid].body_off = abs_start - piece_abs[k];
                    experts[gid].chunk_idx = (uint16_t)k;
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                err = "expert " + std::to_string(gid) + " [" + std::to_string(abs_start) + "," +
                      std::to_string(abs_end) + ") does not fit any Vulkan sec4 piece";
                return false;
            }
            if (pool_on_ && pool_off_of_[gid] != UINT64_MAX) {
                orig_chunk_[gid] = experts[gid].chunk_idx;
                orig_off_[gid] = experts[gid].body_off;
                experts[gid].chunk_idx = pool_piece_idx_;
                experts[gid].body_off = pool_off_of_[gid];
            }
            if (std::getenv("INK_DBG_PLACE")) {
                static uint32_t bad_cnt = 0;
                const bool pooled = pool_on_ && pool_off_of_[gid] != UINT64_MAX;
                const uint16_t k = pooled ? orig_chunk_[gid] : experts[gid].chunk_idx;
                const uint64_t off = pooled ? orig_off_[gid] : experts[gid].body_off;
                if (k < sec4_piece_bufs.size() && sec4_piece_bufs[k].ptr) {
                    const char* p = (const char*)sec4_piece_bufs[k].ptr + off;
                    uint32_t gu_t = 0, dn_t = 0;
                    std::memcpy(&gu_t, p + 4, 4);
                    std::memcpy(&dn_t, p + 8, 4);
                    auto gu_type_of = [](uint8_t c) -> uint32_t {
                        switch (c) { case 20: return 19; case 21: return 16;
                                     case 22: return 17; case 23: return 22; default: return 0xFFFFFFFFu; } };
                    auto dn_type_of = [](uint8_t c) -> uint32_t {
                        switch (c) { case 20: return 42; case 24: return 40; default: return 0xFFFFFFFFu; } };
                    const uint32_t wgu = gu_type_of(experts[gid].gu_code);
                    const uint32_t wdn = dn_type_of(experts[gid].dn_code);
                    if ((wgu != 0xFFFFFFFFu && gu_t != wgu) || (wdn != 0xFFFFFFFFu && dn_t != wdn)) {
                        if (bad_cnt < 12)
                            fprintf(stderr,
                                    "[place] gid=%zu k=%u off=%llu want gu=%u dn=%u got gu=%u dn=%u codes=%u/%u\n",
                                    gid, (unsigned)k, (unsigned long long)off,
                                    wgu, wdn, gu_t, dn_t,
                                    experts[gid].gu_code, experts[gid].dn_code);
                        ++bad_cnt;
                    }
                    const uint64_t eb = gid < exp_body_bytes_.size() ? exp_body_bytes_[gid] : 0;
                    const uint64_t lim = sec4_piece_bufs[k].bytes;
                    if (eb && off + eb > lim) {
                        if (bad_cnt < 20)
                            fprintf(stderr,
                                    "[place] OVERFLOW gid=%zu k=%u off=%llu bytes=%llu lim=%llu pooled=%d codes=%u/%u\n",
                                    gid, (unsigned)k, (unsigned long long)off,
                                    (unsigned long long)eb, (unsigned long long)lim,
                                    (int)pooled, experts[gid].gu_code, experts[gid].dn_code);
                        ++bad_cnt;
                    }
                }
            }
        }
        if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: remap done %.2fs\n", vk::now_s() - tw0);
        if (pool_on_ && !pool_h2d_) {
            // Single batch: one submit for the whole pool fill (the 128-flush
            // pattern paid a fence wait per batch; measured wash at #57).
            std::vector<vk::Context::Transfer> ws;
            ws.reserve(experts.size());
            // Merge runs where src (piece,off) and dst slot are both
            // contiguous in gid order (per-layer resident sets are).
            for (size_t g = 0; g < experts.size(); ++g) {
                if (pool_off_of_[g] == UINT64_MAX) continue;
                const uint16_t pc = orig_chunk_[g];
                const uint64_t so = orig_off_[g], dn = pool_off_of_[g], eb = exp_body_bytes[g];
                if (!ws.empty()) {
                    vk::Context::Transfer& last = ws.back();
                    // Gap-tolerant: slot/file 64B alignment padding between
                    // consecutive experts rides along (bytes are in-piece).
                    const uint64_t s_end = last.src_off + last.n, d_end = last.dst_off + last.n;
                    if (last.src == &sec4_piece_bufs[pc] && last.dst == &pool_buf_ &&
                        so >= s_end && dn >= d_end && (so - s_end) == (dn - d_end) &&
                        dn + eb <= pool_buf_.bytes) {
                        last.n = (size_t)(dn + eb - last.dst_off);
                        continue;
                    }
                }
                ws.push_back(vk::Context::copy(pool_buf_, (size_t)dn,
                    sec4_piece_bufs[pc], (size_t)so, (size_t)eb));
            }
            if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: pool D2D ops=%zu\n", ws.size());
            if (!ws.empty()) {
                // Async on the DMA queue (wakeup #65): overlaps the expert
                // table uploads below; polled complete before load returns.
                // INK_VK_POOL_SYNC=1 restores the synchronous transfer.
                if (std::getenv("INK_VK_POOL_SYNC")) {
                    cx.transfer(ws);
                } else {
                    void* ev7 = cx.transfer_async_slot(ws, 7);
                    pool_xfer_pending_ = ev7 != nullptr;
                }
            }
            if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: expert pool D2D %.2fs\n", vk::now_s() - tw0);
        }
        if (n_sec4_chunks > 1 || eff_max_buf < hw_max_buf) {
            fprintf(stderr,
                    "[ink_vk] split-buffer sec1=%.2f GiB + sec4=%.2f GiB across %zu Vulkan buffers (effMaxBuf=%.2f GiB, overlap=%.1f MiB)\n",
                    sec1_map_len / 1073741824.0, (s4_end - s4_start) / 1073741824.0,
                    n_sec4_chunks, eff_max_buf / 1073741824.0, overlap / 1048576.0);
        }
        return true;
    }

    // WuBu Stage B+: frequency-adaptive pool admission (Strata CUDA
    // STRATA_ADAPT_FETCH analog). Runner feeds per-window routing counts
    // (gid space). Swap = copy cold body into the evicted resident's pool
    // slot (same-size only; expert bodies are uniform within a layer) and
    // flip both InkExpertDev entries. The tape re-records itself: changed
    // (buffer,offset) descriptors miss the record_graph cache key.
    size_t adapt_pool_swaps(vk::Context& cx, const std::vector<uint32_t>& freq) {
        if (!pool_on_ || freq.size() != experts.size()) return 0;
        uint64_t margin_x100 = 150;
        if (const char* e = std::getenv("INK_VK_ADAPT_MARGIN_X100"))
            margin_x100 = std::strtoull(e, nullptr, 10);
        uint32_t min_hits = 2;
        if (const char* e = std::getenv("INK_VK_ADAPT_MIN"))
            min_hits = (uint32_t)std::strtoul(e, nullptr, 10);
        size_t swaps = 0;
        const size_t ne = man.c.n_experts;
        std::vector<vk::Context::Transfer> ws;
        for (size_t L = 0; L < man.c.n_phys; ++L) {
            std::vector<uint32_t> res, cold;
            for (size_t e = 0; e < ne; ++e) {
                const size_t g = L * ne + e;
                if (g >= experts.size()) continue;
                if (pool_off_of_[g] != UINT64_MAX) res.push_back((uint32_t)g);
                else cold.push_back((uint32_t)g);
            }
            std::sort(res.begin(), res.end(),
                      [&](uint32_t a, uint32_t b) { return freq[a] < freq[b]; });
            std::sort(cold.begin(), cold.end(),
                      [&](uint32_t a, uint32_t b) { return freq[a] > freq[b]; });
            size_t ri = 0;
            for (uint32_t cg : cold) {
                if (ri >= res.size()) break;
                if (freq[cg] < min_hits) break;
                const uint32_t rg = res[ri];
                if ((uint64_t)freq[cg] * 100 <= (uint64_t)freq[rg] * margin_x100) break;
                if (exp_body_bytes_[cg] != exp_body_bytes_[rg]) { ++ri; continue; }
                const uint64_t slot = pool_off_of_[rg];
                const uint8_t* srcp = (const uint8_t*)sec4_piece_bufs[orig_chunk_[cg]].ptr + orig_off_[cg];
                ws.push_back(vk::Context::write(pool_buf_, slot, srcp,
                                                 (size_t)exp_body_bytes_[cg]));
                experts[cg].chunk_idx = pool_piece_idx_;
                experts[cg].body_off = slot;
                experts[rg].chunk_idx = orig_chunk_[rg];
                experts[rg].body_off = orig_off_[rg];
                pool_off_of_[cg] = slot;
                pool_off_of_[rg] = UINT64_MAX;
                ++ri;
                ++swaps;
            }
        }
        if (swaps) {
            cx.transfer(ws);
            cx.transfer({vk::Context::write(expert_dev_buf, 0, experts.data(),
                                             experts.size() * sizeof(InkExpertDev))});
        }
        return swaps;
    }

    // WuBu Stage C copy lane: stage the routed cold experts of layer `ip`
    // into pool slots (victims = lowest-freq residents NOT in the routed
    // set), flip the device table, and submit host->pool copies async.
    // Returns the completion semaphore (nullptr = nothing staged). Host
    // table state is updated synchronously; the device table write rides
    // the same async batch (ordered before the copies' semaphore).
    void* stage_experts_async(vk::Context& cx, int ip, const std::vector<int>& routed,
                              const std::vector<uint32_t>* freq, int slot) {
        if (!pool_on_ || ip < 0 || ip >= man.c.n_phys) return nullptr;
        const size_t ne = man.c.n_experts;
        std::vector<char> inroute(ne, 0);
        for (int e : routed)
            if (e >= 0 && e < (int)ne) inroute[e] = 1;
        std::vector<uint32_t> victims;
        for (size_t e = 0; e < ne; ++e) {
            const size_t g = (size_t)ip * ne + e;
            if (g >= experts.size() || inroute[e]) continue;
            if (pool_off_of_[g] != UINT64_MAX) victims.push_back((uint32_t)g);
        }
        std::sort(victims.begin(), victims.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t fa = freq && a < freq->size() ? (*freq)[a] : 0;
            const uint32_t fb = freq && b < freq->size() ? (*freq)[b] : 0;
            return fa < fb;
        });
        std::vector<vk::Context::Transfer> ops;
        size_t vi = 0;
        for (int e : routed) {
            if (e < 0 || e >= (int)ne) continue;
            const size_t g = (size_t)ip * ne + e;
            if (pool_off_of_[g] != UINT64_MAX) continue;  // already resident
            bool staged_one = false;
            while (vi < victims.size()) {
                const uint32_t rg = victims[vi++];
                if (exp_body_bytes_[g] != exp_body_bytes_[rg]) continue;
                const uint64_t pslot = pool_off_of_[rg];
                // Device-side copy from the expert's home piece (no host
                // staging memcpy: pieces are imported/mapped or device-local)
                ops.push_back(vk::Context::copy(pool_buf_, pslot, sec4_piece_bufs[orig_chunk_[g]],
                                                (size_t)orig_off_[g], (size_t)exp_body_bytes_[g]));
                experts[g].chunk_idx = pool_piece_idx_;
                experts[g].body_off = pslot;
                experts[rg].chunk_idx = orig_chunk_[rg];
                experts[rg].body_off = orig_off_[rg];
                pool_off_of_[g] = pslot;
                pool_off_of_[rg] = UINT64_MAX;
                staged_one = true;
                break;
            }
            (void)staged_one;
        }
        if (ops.empty()) return nullptr;
        ops.push_back(vk::Context::write(expert_dev_buf, 0, experts.data(),
                                         experts.size() * sizeof(InkExpertDev)));
        return cx.transfer_async_slot(ops, slot);
    }

#ifdef INK_VK_WITH_MODEL_FILE
    // Unified Apple Silicon Vulkan loader for Community/Unsloth .gguf and Official HF .safetensors via InkModelFile.
    // Streams & transcodes GGUF_RAW experts into anonymous page-aligned Unified Memory (zero temp files on disk!).
    bool load_from_model_file(vk::Context& cx, const ink2::InkModelFile& mf, std::string& err) {
        double t0 = vk::now_s();
        path = mf.path;
        fd = -1;
        format_minor = 1;

        // 1. Copy InkManifest & config from InkModelFile
        man = InkManifest{};
        man.build = mf.m.build;
        man.chat_template = mf.m.chat_template;
        man.tokenizer_json = mf.m.tokenizer_json;
        const auto& sc = mf.m.c;
        InkCfg& c = man.c;
        c.n_phys = sc.n_phys;
        c.n_visits = sc.n_visits;
        c.hidden = sc.hidden;
        c.inter = sc.inter;
        c.vocab_padded = sc.vocab_padded;
        c.vocab_unpadded = sc.vocab_unpadded;
        c.n_head = sc.n_head;
        c.n_kv = sc.n_kv;
        c.head_dim = sc.head_dim;
        c.d_rel = sc.d_rel;
        c.rel_extent = sc.rel_extent;
        c.swa_win = sc.swa_win;
        c.block_size = sc.block_size;
        c.n_experts = sc.n_experts;
        c.top_k = sc.top_k;
        c.core_start = sc.core_start;
        c.core_end = sc.core_end;
        c.num_passes = sc.num_passes;
        c.gate_rank = sc.gate_rank;
        c.sconv_k = sc.sconv_k;
        c.eos_id = sc.eos_token_id;
        c.image_pad_id = sc.image_token_id;
        c.rms_eps = sc.rms_eps;
        c.qk_l2_clip = sc.qk_l2_clip;
        c.rel_l2_clip = sc.rel_l2_clip;
        c.log_scale_alpha = sc.log_scale_alpha;
        c.log_scale_floor = sc.log_scale_floor;
        c.logit_softcap = sc.logit_softcap;
        c.situ_beta = sc.situ_beta;
        c.situ_lb = sc.situ_lb;
        c.route_scale = sc.route_scale;
        c.is_swa.assign(c.n_phys, 0);
        for (int i = 0; i < c.n_phys && i < (int)sc.is_swa.size(); ++i) c.is_swa[i] = sc.is_swa[i] ? 1 : 0;

        c.has_dspark = mf.m.dspark.present && !mf.m.dspark_tensors.empty();
        c.dspark_layers = mf.m.dspark.n_layers;
        c.dspark_inter = mf.m.dspark.inter;
        c.dspark_block_size = mf.m.dspark.block_size;
        c.dspark_markov_rank = mf.m.dspark.markov_rank;
        c.dspark_rope_theta = mf.m.dspark.rope_theta;
        c.dspark_swa_win = mf.m.dspark.swa_win;
        for (int i = 0; i < 4 && i < (int)mf.m.dspark.target_visits.size(); ++i) c.dspark_taps[i] = mf.m.dspark.target_visits[i];
        for (int i = 0; i < 3 && i < (int)mf.m.dspark.is_swa.size(); ++i) c.dspark_is_swa[i] = mf.m.dspark.is_swa[i] ? 1 : 0;

        for (const auto& kv : mf.m.trunk) {
            InkTensorInfo ti;
            ti.name = kv.second.name.empty() ? kv.first : kv.second.name;
            ti.fmt = kv.second.fmt;
            ti.shape = kv.second.shape;
            ti.off = kv.second.off;
            ti.bytes = kv.second.bytes;
            man.T[kv.first] = std::move(ti);
        }
        for (const auto& kv : mf.m.dspark_tensors) {
            InkTensorInfo ti;
            ti.name = kv.second.name.empty() ? kv.first : kv.second.name;
            ti.fmt = kv.second.fmt;
            ti.shape = kv.second.shape;
            ti.off = kv.second.off;
            ti.bytes = kv.second.bytes;
            man.D[kv.first] = std::move(ti);
        }

        // 2. Read Section 1 (Trunk + DSpark) and plan native lossless GGUF_RAW or transcoded S_K expert layout
        std::vector<uint8_t> sec1;
        // Span ingest (wakeup #69): GGUF reports sec1 length up front, so the
        // arena can be sized and filled in one pass (no intermediate vector).
        const size_t s1_hint = mf.section1_len();
        const bool s1_span = (s1_hint != SIZE_MAX);
        if (!s1_span && !mf.read_section1(sec1, err)) return false;
        if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: read_section1 %.2fs\n", vk::now_s() - t0);

        const size_t n_total = (size_t)man.c.n_phys * (size_t)man.c.n_experts;
        // Exact-native GGUF_RAW path (gguf_w13 IQ1_S / gguf_w2 Q2_0, proven
        // vs strata::quant::dequant_row oracle) is DEFAULT for eligible
        // experts (gu IQ1_S + dn Q2_0 only; see gate below). It avoids the
        // S4_K requantization error of the transcode (~3.5% logit RMS).
        // Escape hatch: INK_VK_FORCE_SK_TRANSCODE=1 forces SK transcode.
        // INK_NATIVE_LAYERS=<bitmask> restricts native to listed layers.
        const bool force_sk = std::getenv("INK_VK_FORCE_SK_TRANSCODE") && std::getenv("INK_VK_FORCE_SK_TRANSCODE")[0] == '1';
        const auto& raw_dir = mf.expert_directory();
        std::vector<strata::artifact::StrataExpertEntry> adj_dir;
        ink2::transcode::plan_transcoded_expert_directory(mf, adj_dir);
        std::vector<uint8_t> keep_native(n_total, 0);
        size_t n_native_gguf = 0;

        experts.assign(n_total, InkExpertDev{0, 0, 0, 0, 0});
        std::vector<size_t> dir_idx_by_gid(n_total, (size_t)-1);
        std::vector<uint64_t> plan_body_bytes(n_total, 0);
        uint64_t cur_exp_off = 0;
        for (size_t i = 0; i < std::min(adj_dir.size(), n_total); ++i) {
            const size_t layer = i / (size_t)man.c.n_experts;
            const size_t gid = layer * (size_t)man.c.n_experts + adj_dir[i].expert_id;
            if (gid >= n_total) continue;
            dir_idx_by_gid[gid] = i;

            bool native_ok = false;
            uint32_t native_gu_code = 20; // exb gu_code for native bodies (20=IQ1_S, 21=IQ2_XXS, 22=IQ2_XS, 23=IQ2_S)
            uint32_t native_dn_code = 20; // exb dn_code for native bodies (20=Q2_0, 24=NVFP4)
            if (!force_sk && mf.kind == ink2::ModelSourceKind::Gguf && mf.gguf_adapter &&
                i < raw_dir.size() && raw_dir[i].gu_code_id == FMT_GGUF_RAW && raw_dir[i].dn_code_id == FMT_GGUF_RAW &&
                layer < mf.gguf_adapter->layers.size()) {
                const auto& lm = mf.gguf_adapter->layers[layer];
                // Exact-native Vulkan kernels: gu in {IQ1_S(19), IQ2_XXS(16), IQ2_XS(17),
                // IQ2_S(22)} (gguf_w13*) and dn in {Q2_0(42) -> code20, NVFP4(40) ->
                // code24} (gguf_w2/gguf_w2_nvfp4); other GGUF types take SK transcode.
                static const int native_layer_mask = [](){ const char* e = std::getenv("INK_NATIVE_LAYERS"); return e ? (int)std::strtol(e, nullptr, 0) : -1; }();
                const bool gu19 = (lm.gu_type == 19), gu16 = (lm.gu_type == 16);
                const bool gu17 = (lm.gu_type == 17), gu22 = (lm.gu_type == 22);
                const bool dn42 = (lm.dn_type == 42), dn40 = (lm.dn_type == 40);
                if (((gu19 || gu16 || gu17 || gu22) && (dn42 || dn40)) &&
                    (native_layer_mask < 0 || (layer < 31 && (native_layer_mask & (1 << layer)))) &&
                    gguf_type_has_vulkan_kernel(lm.gu_type) &&
                    gguf_type_has_vulkan_kernel(lm.dn_type)) {
                    native_ok = true;
                    if (gu16) native_gu_code = 21;
                    else if (gu17) native_gu_code = 22;
                    else if (gu22) native_gu_code = 23;
                    if (dn40) native_dn_code = 24;
                }
            }
            const auto& ent = native_ok ? raw_dir[i] : adj_dir[i];
            keep_native[gid] = native_ok ? 1 : 0;
            if (native_ok) ++n_native_gguf;
            plan_body_bytes[gid] = ent.body_bytes;
            experts[gid] = InkExpertDev{
                cur_exp_off,
                ent.dn_offset,
                static_cast<uint8_t>(native_ok ? native_gu_code : ent.gu_code_id),
                static_cast<uint8_t>(native_ok ? native_dn_code : ent.dn_code_id),
                0,
            };
            cur_exp_off += ((uint64_t)ent.body_bytes + 63ull) & ~63ull;
        }
        vram_load_order = mf.vram_load_order;

        // 3. Allocate single page-aligned anonymous Unified Memory arena (zero temp files on disk!)
        const size_t pg = 16384;
        sec1_off = 0;
        sec1_bytes = s1_span ? s1_hint : sec1.size();
        sec4_off = ((sec1_bytes + pg - 1) / pg) * pg;
        sec4_bytes = cur_exp_off;
        fsize = sec4_off + sec4_bytes;
        map_len = ((fsize + pg - 1) / pg) * pg;

        void* m = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (m == MAP_FAILED) {
            err = "mmap(MAP_ANON) failed for unified GGUF/safetensors arena (" +
                  std::to_string(map_len / (1024ull * 1024ull)) + " MiB)";
            return false;
        }
        base = static_cast<uint8_t*>(m);
        ::madvise(m, map_len, MADV_HUGEPAGE);  // wakeup #51: 2MB folds cut fault tax (Strata #3321)
        if (s1_span) {
            size_t s1_written = 0;
            if (!mf.read_section1_into(base + sec1_off, sec1_bytes, s1_written, err)) return false;
            if (s1_written != sec1_bytes) { err = "sec1 span size mismatch"; return false; }
        } else if (!sec1.empty()) {
            ink2::gguf_detail::par_memcpy(base + sec1_off, sec1.data(), sec1.size());
        }
        sec1.clear();
        sec1.shrink_to_fit();
        if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: mmap+sec1 memcpy %.2fs\n", vk::now_s() - t0);
        std::thread sec1_early_thr;
        // DEFAULT OFF (wakeup #65): early sec1 wrap allocates sec1 BEFORE the
        // pool claim, reversing the historical alloc order; the changed heap
        // placement cost gu_reg +12% / relpos +29% pool time (prefill
        // 84.2->81.3) for a 0.17s load saving -- bad trade. Opt-in via
        // INK_VK_EARLY_SEC1=1; reopen properly by claiming the pool first.
        if (std::getenv("INK_VK_EARLY_SEC1") && std::getenv("INK_VK_EARLY_SEC1")[0] == '1')
            sec1_early_thr = std::thread([&] { early_sec1_wrap(cx); });

        // Early wrap_model_buffers thread (wakeup #77): pool claim + wraps +
        // flatten/remap/D2D touch only device state and immutable plan fields
        // (body_off), never the host arena being filled below -- so the whole
        // call overlaps the expert loop instead of trailing it serially
        // (~0.43s). Sizes passed are the PLANNED snapshot (loop's written
        // finals can be <= planned for transcoded bodies; slots sized planned
        // stay correct, tail padding ignored). Transcode field mutations
        // (dn_off/gu_code/dn_code) are deferred to after the join below.
        // Escapes: INK_VK_NO_WRAP_EARLY=1, INK_VK_POOL_H2D=1 (reads arena),
        // INK_VK_NO_WRAP_ASYNC=1, INK_VK_EARLY_SEC1=1 (join-order invariant).
        std::string wrap_err_early;
        bool wrap_ok_early = false;
        std::thread wrap_early_thr;
        const bool wrap_early = !std::getenv("INK_VK_NO_WRAP_EARLY") &&
                                !std::getenv("INK_VK_POOL_H2D") &&
                                !std::getenv("INK_VK_NO_WRAP_ASYNC") &&
                                !std::getenv("INK_VK_EARLY_SEC1");
        std::vector<uint32_t> fin_dn_off(n_total, 0);
        std::vector<char> fin_applied(n_total, 0);
        std::vector<uint8_t> fin_gu_code(n_total, 0), fin_dn_code(n_total, 0);
        if (wrap_early) {
            std::vector<uint64_t> planned_snapshot = plan_body_bytes;
            wrap_early_thr = std::thread([&, planned_snapshot] {
                wrap_ok_early = wrap_model_buffers(cx, planned_snapshot, wrap_err_early);
            });
        }

        // 4. Stream native lossless GGUF_RAW (or transcode exotic quants) in parallel directly into base + sec4_off
        const int n_threads = ink2::transcode::default_transcode_threads();
        std::atomic<long long> dbg_read_ns{0}, dbg_memcpy_ns{0};
        const double _loop_t0 = vk::now_s();
        // File-order work queue (wakeup #75): gid is popularity order, which
        // reads the GGUF expert tensors randomly (cold SSD: 0.64 GB/s). di
        // enumerates (layer, expert) = file stacking order, so dispatching
        // in di order makes all three tensor streams sequential + arena
        // writes monotonic. Escape: STRATA_VK_EXPERT_GID_ORDER=1.
        std::vector<size_t> exp_order(n_total);
        for (size_t i = 0; i < n_total; ++i) exp_order[i] = i;
        if (!std::getenv("STRATA_VK_EXPERT_GID_ORDER")) {
            std::sort(exp_order.begin(), exp_order.end(), [&](size_t a, size_t b) {
                size_t da = dir_idx_by_gid[a], db = dir_idx_by_gid[b];
                if (da == (size_t)-1) da = (size_t)-2;
                if (db == (size_t)-1) db = (size_t)-2;
                return da < db;
            });
        }
        bool ok = ink2::transcode::parallel_run(n_total, n_threads, [&](size_t work_idx, std::string& lerr) -> bool {
            const size_t gid = exp_order[work_idx];
            const size_t di = dir_idx_by_gid[gid];
            if (di == (size_t)-1) return true;
            std::vector<uint8_t> body;
            uint32_t dn_off = experts[gid].dn_off;
            uint8_t gu_code = experts[gid].gu_code, dn_code = experts[gid].dn_code;
            const double _rt0 = vk::now_s();
            if (keep_native[gid]) {
                // Span path (wakeup #68): fill the arena slot directly --
                // one faulting pass instead of vector zero-fill + 2 copies.
                size_t written = 0;
                uint8_t* slot = base + sec4_off + experts[gid].body_off;
                if (mf.read_expert_body_into(di, slot, plan_body_bytes[gid], written, lerr)) {
                    dbg_read_ns += (long long)((vk::now_s() - _rt0) * 1e9);
                    plan_body_bytes[gid] = written;
                    return true;
                }
                body.clear();
                if (!mf.read_expert_body(di, body, lerr)) return false;
            } else {
                if (!ink2::transcode::read_or_transcode_expert(mf, di, body, dn_off, gu_code, dn_code, lerr)) {
                    return false;
                }
            }
            if (body.size() > plan_body_bytes[gid]) {
                lerr = "expert body exceeded planned arena slot";
                return false;
            }
            dbg_read_ns += (long long)((vk::now_s() - _rt0) * 1e9);
            { const double _mt0 = vk::now_s();
            std::memcpy(base + sec4_off + experts[gid].body_off, body.data(), body.size());
            dbg_memcpy_ns += (long long)((vk::now_s() - _mt0) * 1e9); }
            fin_dn_off[gid] = dn_off;
            fin_gu_code[gid] = gu_code;
            fin_dn_code[gid] = dn_code; fin_applied[gid] = 1;  // applied after wrap-thread join (wakeup #77)
            plan_body_bytes[gid] = body.size();
            return true;
        }, err);
        if (const char* dg = std::getenv("INK_DBG_GID")) {
            const size_t gid = (size_t)std::strtoul(dg, nullptr, 0);
            const auto& ex = experts[gid];
            const uint8_t* bp = base + sec4_off + ex.body_off;
            auto U32 = [&](size_t o){ uint32_t v; std::memcpy(&v, bp + o, 4); return v; };
            auto F32 = [&](size_t o){ float v; std::memcpy(&v, bp + o, 4); return v; };
            std::vector<uint8_t> ref; std::string lerr;
            size_t di = dir_idx_by_gid[gid];
            bool rok = mf.read_expert_body(di, ref, lerr);
            size_t nd = rok ? 0 : 999;
            size_t first = 0;
            if (rok) {
                size_t nb = std::min(ref.size(), plan_body_bytes[gid]);
                for (size_t i = 0; i < nb; ++i) if (bp[i] != ref[i]) { if (!nd) first = i; ++nd; }
            }
            std::fprintf(stderr, "[dbg-gid] gid=%zu body_off=%llu dn_off=%u gu=%u dn=%u gut=%u dnt=%u flags=%u gs=%g us=%g ds=%g keep=%u refok=%d refsz=%zu plansz=%llu ndiff=%zu firstdiff=%zu\n",
                gid, (unsigned long long)ex.body_off, ex.dn_off, ex.gu_code, ex.dn_code, U32(4), U32(8), U32(12), F32(16), F32(20), F32(24),
                (unsigned)keep_native[gid], (int)rok, ref.size(), (unsigned long long)plan_body_bytes[gid], nd, first);
            if (const char* dp = std::getenv("INK_DBG_DUMP"))
                if (FILE* f = std::fopen(dp, "wb")) { std::fwrite(bp, 1, plan_body_bytes[gid], f); std::fclose(f); }
        }
        if (!ok) return false;
        if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: expert memcpy %.2fs (wall %.2fs, read %.2fs, memcpy %.2fs, threads=%d)\n", vk::now_s() - t0, vk::now_s() - _loop_t0, dbg_read_ns.load() / 1e9 / n_threads, dbg_memcpy_ns.load() / 1e9 / n_threads, n_threads);
        // 5. Wrap zero-copy in Vulkan buffer(s) + upload descriptors & pre-oriented tables
        if (sec1_early_thr.joinable()) sec1_early_thr.join();
        if (wrap_early) {
            wrap_early_thr.join();
            if (!wrap_ok_early) { err = wrap_err_early; return false; }
        } else if (!wrap_model_buffers(cx, plan_body_bytes, err)) return false;
        for (size_t g = 0; g < n_total; ++g) {
            if (fin_applied[g]) {
                experts[g].dn_off = fin_dn_off[g];
                experts[g].gu_code = fin_gu_code[g];
                experts[g].dn_code = fin_dn_code[g];
            }
        }
        if (std::getenv("STRATA_VK_TIMING")) fprintf(stderr, "[ink_vk timing] load: wrap buffers %.2fs\n", vk::now_s() - t0);

        expert_dev_buf = cx.alloc_device(experts.size() * sizeof(InkExpertDev));
        cx.transfer({vk::Context::write(expert_dev_buf, 0, experts.data(), experts.size() * sizeof(InkExpertDev))});
        prepare_preoriented_tables(cx);

        const size_t max_buf = cx.max_buffer_length();
        t_load = vk::now_s() - t0;
        fprintf(stderr,
                "[ink_vk] loaded %s (src=%s, build=%s, %.2f GiB arena, trunk=%zu, dspark=%zu, experts=%zu, native_gguf=%zu, sec4_bufs=%zu) in %.2fs (workSet=%.1f GiB, maxBuf=%.1f GiB)\n",
                path.c_str(), ink2::source_kind_name(mf.kind), man.build.c_str(),
                map_len / (1024.0 * 1024.0 * 1024.0), man.T.size(), man.D.size(), experts.size(), n_native_gguf, n_sec4_chunks, t_load,
                cx.recommended_working_set() / (1024.0 * 1024.0 * 1024.0),
                max_buf / (1024.0 * 1024.0 * 1024.0));
        return true;
    }
#endif

    // Pre-stack cross-pass message queries, pre-orient ShortConv static weights [C, 4] lag3..lag0,
    // and zero-pad rel_logits_proj [16, 1024] -> [16, 1025] (col 1024 = 0.0f) once at load time!
    void prepare_preoriented_tables(vk::Context& cx) {
        const int D = man.c.hidden;
        const int core_len = man.c.core_end - man.c.core_start;

        // 1. Cross-pass message queries: [12, 4, D] = [q_cp[2i], kv_cp[2i], kv_cp[2i+1], q_cp[2i+1]]
        msg_queries_buf = cx.alloc((size_t)core_len * 4 * D * sizeof(float));
        const float* q_cp = reinterpret_cast<const float*>(sec1_ptr("model.llm.middle_cycle_cross_pass_queries"));
        const float* kv_cp = reinterpret_cast<const float*>(sec1_ptr("model.llm.middle_cycle_cross_pass_kv_queries"));
        float* mq = msg_queries_buf.as<float>();
        for (int i = 0; i < core_len; ++i) {
            float* dst = mq + (size_t)i * 4 * D;
            std::memcpy(dst + 0 * D, q_cp + (size_t)(2 * i) * D, D * sizeof(float));
            std::memcpy(dst + 1 * D, kv_cp + (size_t)(2 * i) * D, D * sizeof(float));
            std::memcpy(dst + 2 * D, kv_cp + (size_t)(2 * i + 1) * D, D * sizeof(float));
            std::memcpy(dst + 3 * D, q_cp + (size_t)(2 * i + 1) * D, D * sizeof(float));
        }

        // 2. Static ShortConv weights oriented as [C, 4] with [0]=t-3, [1]=t-2, [2]=t-1, [3]=t
        static_sconv_buf = cx.alloc((size_t)man.c.n_phys * kSconvLayerFloats * sizeof(float));
        float* sc_all = static_sconv_buf.as<float>();
        for (int il = 0; il < man.c.n_phys; ++il) {
            std::string p = "model.llm.layers." + std::to_string(il);
            float* dst = sc_all + (size_t)il * kSconvLayerFloats;
            // attn_sconv [2304, 1, 4] & mlp_sconv [2304, 1, 4]: already [C, 4] lag3..lag0
            std::memcpy(dst + kSconvAttnOff, sec1_ptr(p + ".attn_sconv.weight"), 2304 * 4 * sizeof(float));
            std::memcpy(dst + kSconvMlpOff, sec1_ptr(p + ".mlp_sconv.weight"), 2304 * 4 * sizeof(float));
            if (man.c.is_swa[il]) {
                std::memcpy(dst + kSconvKOff, sec1_ptr(p + ".attn.k_sconv.weight"), 1024 * 4 * sizeof(float));
                std::memcpy(dst + kSconvVOff, sec1_ptr(p + ".attn.v_sconv.weight"), 1024 * 4 * sizeof(float));
            } else {
                // Global static_w is [4, 1024] with lag 0 first -> flip(0).T => [1024, 4] with lag3..lag0!
                const float* kw = reinterpret_cast<const float*>(sec1_ptr(p + ".attn.k_sconv.static_w"));
                const float* vw = reinterpret_cast<const float*>(sec1_ptr(p + ".attn.v_sconv.static_w"));
                for (int c = 0; c < 1024; ++c) {
                    for (int tap = 0; tap < 4; ++tap) {
                        dst[kSconvKOff + c * 4 + tap] = kw[(3 - tap) * 1024 + c];
                        dst[kSconvVOff + c * 4 + tap] = vw[(3 - tap) * 1024 + c];
                    }
                }
            }
        }

        // 3. RelPos projection padded [24, 16, 1025] (col 1024 = 0.0f) + transposed FP16 [24, 1025, 16]
        rel_proj_pad_buf = cx.alloc((size_t)man.c.n_phys * 16 * 1025 * sizeof(float));
        rel_proj_t_f16_buf = cx.alloc((size_t)man.c.n_phys * 1025 * 16 * sizeof(uint16_t));
        float* rp_all = rel_proj_pad_buf.as<float>();
        __fp16* rpt_all = rel_proj_t_f16_buf.as<__fp16>();
        for (int il = 0; il < man.c.n_phys; ++il) {
            std::string p = "model.llm.layers." + std::to_string(il) + ".attn.rel_logits_proj.proj";
            const float* src = reinterpret_cast<const float*>(sec1_ptr(p));
            float* dst = rp_all + (size_t)il * 16 * 1025;
            __fp16* tdst = rpt_all + (size_t)il * 1025 * 16;
            for (int r = 0; r < 16; ++r) {
                std::memcpy(dst + r * 1025, src + r * 1024, 1024 * sizeof(float));
                dst[r * 1025 + 1024] = 0.0f;
                for (int d = 0; d < 1024; ++d) tdst[d * 16 + r] = (__fp16)src[r * 1024 + d];
                tdst[1024 * 16 + r] = (__fp16)0.0f;
            }
        }

        // Decode kernels read these every layer; on a dGPU host RAM sits behind PCIe. The move is optional:
        // on UMA or with VRAM full the host copy stays, since it is already shader-readable.
        for (vk::Buffer* b : {&msg_queries_buf, &static_sconv_buf, &rel_proj_pad_buf, &rel_proj_t_f16_buf}) {
            vk::Buffer dev = cx.alloc_device(b->bytes, /*vram_only=*/true);
            if (!dev.handle) continue;
            cx.transfer({vk::Context::copy(dev, 0, *b, 0, b->bytes)});
            cx.free(*b);
            *b = dev;
        }
    }

    // Touch mapped pages in parallel so first decode doesn't stall on cold page faults
    void warm(int nthreads = 8) {
        madvise(base, fsize, MADV_WILLNEED);
        const uint64_t pg = 16384;
        const uint64_t npages = fsize / pg;
        std::atomic<uint64_t> next{0};
        std::vector<std::thread> th;
        for (int t = 0; t < nthreads; ++t) {
            th.emplace_back([&]() {
                volatile uint8_t sink = 0;
                for (;;) {
                    uint64_t c = next.fetch_add(256);
                    if (c >= npages) break;
                    for (uint64_t i = c; i < std::min(npages, c + 256); ++i) sink += base[i * pg];
                }
                (void)sink;
            });
        }
        for (auto& x : th) x.join();
    }

    const uint8_t* sec1_ptr(const std::string& name) const {
        return base + sec1_off + man.get(name).off;
    }
    vk::Arg tw(const std::string& name) const {
        return vk::Arg::B(sec1_buf, (sec1_off - sec1_map_off) + man.get(name).off);
    }
    vk::Arg dw(const std::string& name) const {
        return vk::Arg::B(sec1_buf, (sec1_off - sec1_map_off) + man.get_d(name).off);
    }
    vk::Arg sec4_arg(size_t chunk = 0) const {
        // chunk is the flat dl-wrap piece index (see sec4_piece_bufs).
        return vk::Arg::B(sec4_piece_bufs[(chunk < sec4_piece_bufs.size()) ? chunk : 0], 0);
    }

    static bool read_section0_json(int fd, uint64_t off, uint64_t len, std::string& out, std::string& err);
};

}  // namespace ink_vk
