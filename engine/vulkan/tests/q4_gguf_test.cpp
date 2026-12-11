// q4_gguf_test.cpp - loader gate: parse the real Qwen4 IQ2_XXS shards,
// assert tensor count/shape/type/offset invariants (incl. shard-2 tensors
// and per-type byte sizes). Path from argv[1..2] or env Q4_GGUF_DIR.
// Exit 0 = PASS.
#include "../src/q4_gguf.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static int bad = 0;
static void chk(bool cond, const char* what) {
    if (!cond) { std::fprintf(stderr, "  FAIL: %s\n", what); ++bad; }
}

int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : ".";
    if (const char* e = std::getenv("Q4_GGUF_DIR")) dir = e;
    q4gguf::Model m;
    std::string err;
    bool ok = m.load({dir + "/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
                      dir + "/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"}, &err);
    if (!ok) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    std::fprintf(stderr, "tensors=%zu alignment=%llu\n", m.tensors.size(),
                 (unsigned long long)m.alignment);
    chk(m.tensors.size() == 912, "tensor count == 912 (911 shard1 + 1 shard2)");
    chk(m.alignment == 32, "alignment == 32");

    auto* emb = m.find("token_embd.weight");
    chk(emb && emb->type == 20 && emb->dims[0] == 2048 && emb->dims[1] == 248320,
        "token_embd IQ4_NL 2048x248320");
    // IQ4_NL: 248320*2048 elems / 32 * 18 bytes
    chk(emb && emb->nbytes == 248320ull * 2048 / 32 * 18, "token_embd nbytes");

    auto* qkv = m.find("blk.0.attn_qkv_gate.weight");
    chk(qkv && qkv->type == 12 && qkv->dims[0] == 2048 && qkv->dims[1] == 12288,
        "blk.0 attn_qkv_gate Q4_K 2048x12288");
    chk(qkv && qkv->nbytes == (2048ull * 12288 / 256) * 144, "qkv nbytes");

    auto* gu = m.find("blk.0.ffn_gate_exps.weight");
    chk(gu && gu->type == 16 && gu->dims[2] == 256, "blk.0 gate_exps IQ2_XXS 256 experts");
    chk(gu && gu->nbytes == (2048ull * 512 / 256) * 66 * 256, "gate_exps nbytes");

    auto* dn32 = m.find("blk.32.ffn_down_exps.weight");
    chk(dn32 && dn32->type == 18, "blk.32 down_exps IQ3_XXS");

    auto* out = m.find("output.weight");
    chk(out && out->type == 13 && out->dims[1] == 248320, "output Q5_K vocab");

    // every tensor: nonzero bytes, aligned file offset
    uint64_t tot = 0;
    int shard2 = 0;
    for (auto& t : m.tensors) {
        if (!t.nbytes) { std::fprintf(stderr, "  zero-bytes tensor %s type %u\n", t.name.c_str(), t.type); ++bad; }
        if (t.file_off % 32 != 0) { std::fprintf(stderr, "  unaligned %s off %llu\n", t.name.c_str(), (unsigned long long)t.file_off); ++bad; }
        tot += t.nbytes;
        if (t.shard == 1) ++shard2;
    }
    std::fprintf(stderr, "total tensor bytes=%.2f GiB, shard2 tensors=%d\n",
                 tot / 1073741824.0, shard2);
    chk(tot > 20ull * 1024 * 1024 * 1024, "total > 20 GiB");
    chk(shard2 == 1, "shard2 has exactly 1 tensor (per_layer_token_embd)");
    auto* ple = m.find("per_layer_token_embd.weight");
    chk(ple && ple->shard == 1, "per_layer_token_embd in shard2");
    if (bad) return 1;
    std::fprintf(stderr, "PASS q4_gguf\n");
    return 0;
}
