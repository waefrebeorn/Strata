// q4_gguf.h - minimal GGUF (v2/v3, split-aware) tensor table for the
// Qwen4 q4lite Vulkan runner. Parses header + KV (skips values correctly)
// + tensor infos across shard files; exposes name -> {ggml type, dims,
// shard index, byte offset in that shard's data section, byte size}.
// Tensor bytes are NOT copied here (mmap stays the caller's business);
// sizes use the standard ggml block geometry for the types we ship.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace q4gguf {

struct Tensor {
    std::string name;
    uint32_t type = 0;        // ggml_type id
    uint32_t ndims = 0;
    uint64_t dims[4] = {0, 0, 0, 0};
    uint32_t shard = 0;       // which file holds the bytes
    uint64_t file_off = 0;    // absolute offset in that shard file
    uint64_t nbytes = 0;
};

struct Model {
    std::vector<Tensor> tensors;
    uint64_t alignment = 32;
    // Load shard file paths (1 or 2). Returns false on parse error.
    bool load(const std::vector<std::string>& paths, std::string* err);
    const Tensor* find(const std::string& name) const;
};

// Byte size of a ggml tensor with these dims/type (host-side geometry).
uint64_t tensor_bytes(uint32_t type, const uint64_t* dims, uint32_t ndims);

}  // namespace q4gguf
