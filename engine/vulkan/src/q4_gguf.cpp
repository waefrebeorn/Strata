// q4_gguf.cpp - GGUF v2/v3 header+KV+tensor-info parser (split-aware).
// See q4_gguf.h. Deliberately boring: bounds-checked cursor over the whole
// header region (first 64 MiB max), no allocation of tensor bytes.
#include "q4_gguf.h"

#include <cstdio>
#include <cstring>

namespace q4gguf {
namespace {

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    uint32_t u32() {
        if (end - p < 4) { ok = false; return 0; }
        uint32_t v; std::memcpy(&v, p, 4); p += 4; return v;
    }
    uint64_t u64() {
        if (end - p < 8) { ok = false; return 0; }
        uint64_t v; std::memcpy(&v, p, 8); p += 8; return v;
    }
    std::string str() {
        uint64_t n = u64();
        if (!ok || n > (uint64_t)(end - p) || n > (1u << 26)) { ok = false; return {}; }
        std::string s((const char*)p, (size_t)n);
        p += n;
        return s;
    }
    void skip(uint64_t n) {
        if (n > (uint64_t)(end - p)) { ok = false; return; }
        p += n;
    }
};

uint64_t kv_elem_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

}  // namespace

uint64_t tensor_bytes(uint32_t type, const uint64_t* dims, uint32_t ndims) {
    uint64_t elems = 1;
    for (uint32_t i = 0; i < ndims; ++i) elems *= dims[i];
    uint32_t bb = 0, be = 0;  // block bytes / elems
    switch (type) {
        case 2: bb = 18; be = 32; break;    // Q4_0
        case 3: bb = 20; be = 32; break;    // Q4_1
        case 6: bb = 22; be = 32; break;    // Q5_0
        case 7: bb = 24; be = 32; break;    // Q5_1
        case 8: bb = 34; be = 32; break;    // Q8_0
        case 9: bb = 36; be = 32; break;    // Q8_1
        case 10: bb = 84; be = 256; break;  // Q2_K
        case 11: bb = 110; be = 256; break; // Q3_K
        case 12: bb = 144; be = 256; break; // Q4_K
        case 13: bb = 176; be = 256; break; // Q5_K
        case 14: bb = 210; be = 256; break; // Q6_K
        case 15: bb = 292; be = 256; break; // Q8_K
        case 16: bb = 66; be = 256; break;  // IQ2_XXS
        case 17: bb = 74; be = 256; break;  // IQ2_XS
        case 18: bb = 98; be = 256; break;  // IQ3_XXS
        case 19: bb = 50; be = 256; break;  // IQ1_S
        case 20: bb = 18; be = 32; break;   // IQ4_NL
        case 21: bb = 110; be = 256; break; // IQ3_S
        case 22: bb = 82; be = 256; break;  // IQ2_S
        case 23: bb = 136; be = 256; break; // IQ4_XS
        case 29: bb = 56; be = 256; break;  // IQ1_M
        default: break;
    }
    if (be) return ((elems + be - 1) / be) * bb;
    if (type == 0) return elems * 4;   // F32
    if (type == 1 || type == 30) return elems * 2;  // F16 / BF16
    return 0;
}

bool Model::load(const std::vector<std::string>& paths, std::string* err) {
    tensors.clear();
    for (uint32_t shard = 0; shard < paths.size(); ++shard) {
        FILE* f = std::fopen(paths[shard].c_str(), "rb");
        if (!f) { if (err) *err = "open failed: " + paths[shard]; return false; }
        const size_t cap = 64ull * 1024 * 1024;
        std::vector<uint8_t> buf(cap);
        size_t got = std::fread(buf.data(), 1, cap, f);
        std::fclose(f);
        if (got < 24) { if (err) *err = "short header: " + paths[shard]; return false; }
        Cursor c{buf.data(), buf.data() + got};
        uint32_t magic = c.u32();
        uint32_t version = c.u32();
        if (magic != 0x46554747u /* 'GGUF' LE */ || (version != 2 && version != 3)) {
            if (err) *err = "bad GGUF magic/version in " + paths[shard];
            return false;
        }
        uint64_t ntensors = c.u64();
        uint64_t nkv = c.u64();
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < nkv && c.ok; ++i) {
            std::string key = c.str();
            uint32_t t = c.u32();
            if (!c.ok) break;
            if (t == 9) {  // array
                uint32_t et = c.u32();
                uint64_t cnt = c.u64();
                if (!c.ok) break;
                if (et == 8) {
                    for (uint64_t j = 0; j < cnt && c.ok; ++j) (void)c.str();
                } else {
                    uint64_t es = kv_elem_size(et);
                    if (!es) { c.ok = false; break; }
                    c.skip(es * cnt);
                }
            } else if (t == 8) {
                std::string v = c.str();
                if (shard == 0 && key == "general.alignment" && !v.empty()) {
                    // alignment is numeric in practice; string case ignored
                }
                (void)v;
            } else {
                uint64_t es = kv_elem_size(t);
                if (!es) { c.ok = false; break; }
                if (t == 4 && key == "general.alignment") alignment = c.u32();
                else if (t == 10 && key == "general.alignment") alignment = c.u64();
                else c.skip(es);
            }
        }
        if (!c.ok) { if (err) *err = "KV parse overrun in " + paths[shard]; return false; }
        if (shard == 0) this->alignment = alignment;
        uint64_t align = alignment;
        uint64_t data_start = ((uint64_t)(c.p - buf.data()) + align - 1) / align * align;
        for (uint64_t i = 0; i < ntensors && c.ok; ++i) {
            Tensor t;
            t.name = c.str();
            t.ndims = c.u32();
            if (t.ndims > 4) { c.ok = false; break; }
            for (uint32_t d = 0; d < t.ndims; ++d)
                t.dims[d] = (version == 3) ? c.u64() : c.u32();
            t.type = c.u32();
            uint64_t off = c.u64();
            if (!c.ok) break;
            t.shard = shard;
            t.file_off = data_start + off;
            t.nbytes = tensor_bytes(t.type, t.dims, t.ndims);
            tensors.push_back(t);
        }
        if (!c.ok) { if (err) *err = "tensor-info parse overrun in " + paths[shard]; return false; }
        // GGUF: tensor offsets are relative to the data section, which begins
        // after the tensor infos, aligned. (data_start above was provisional.)
        const uint64_t real_start = ((uint64_t)(c.p - buf.data()) + align - 1) / align * align;
        for (auto& t : tensors)
            if (t.shard == shard) t.file_off += (real_start - data_start);
    }
    return true;
}

const Tensor* Model::find(const std::string& name) const {
    for (const auto& t : tensors)
        if (t.name == name) return &t;
    return nullptr;
}

}  // namespace q4gguf
