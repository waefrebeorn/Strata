#!/usr/bin/env bash
# Build the PORTED upstream coopmat2 flash-attention shader (f32 variant).
#
# Reproduces, deterministically, exactly the steps that were found by hand:
#
#   1. fetch ggml's flash_attn_cm2.comp + its 6 includes at a PINNED SHA
#      (tools/fetch_fa_upstream.sh; reproducible bytes, never "master")
#   2. prepend GL_GOOGLE_include_directive - ggml's shader generator does this,
#      the checked-in source does not
#   3. trim faDecodeK/faDecodeV to the GGML_TYPE_F32 case only - the checked-in
#      switch references decodeBufIQ4_NL etc. which dequant_funcs_cm2.glsl guards
#      behind DATA_A_*, and those macros are mutually exclusive (types.glsl:225
#      redefines QUANT_K). Our engine runs f32 Q/K/V, so F32 is the only case.
#   4. retype the decode helpers: the as-shipped file returns float16_t/f16vec4,
#      but a cooperative-matrix decode function must return the matrix component
#      type - float/vec4 here (ACC_TYPE=float). Compiler-enforced, not a choice.
#   5. compile with the define set the compiler proved necessary, one error at a
#      time (ACC_TYPE/V4, D_TYPE/V4, Q_TYPE, FLOAT_TYPE/V4, DEQUANTFUNC,
#      BLOCK_SIZE=4, DATA_A_F32).
#
# Output: shaders/q4/upstream/fa_up.spv  (tracked; see .gitignore exception)
#
# NOT YET WIRED: the runner still uses fa_cm2.comp. Wiring needs 18 spec
# constants (upstream uses constant_id up to 17; ours stop at 6) and ggml's
# 31-field push struct order. See docs/research/PREFILL-BATCH-AND-NUMERICS.md.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/shaders/q4/upstream"

bash "$HERE/tools/fetch_fa_upstream.sh" >/dev/null

python3 - "$DEST" <<'EOF'
import pathlib, re, sys
d = pathlib.Path(sys.argv[1])
src = (d / "flash_attn_cm2.comp").read_text()
if "GL_GOOGLE_include_directive" not in src:
    src = src.replace("#version 450",
                      "#version 450\n#extension GL_GOOGLE_include_directive : enable", 1)
# 3. F32-only decode switch
keep = []
for ln in src.split("\n"):
    if re.match(r"\s*case GGML_TYPE_(Q4_0|Q4_1|Q5_0|Q5_1|Q8_0|IQ4_NL|Q1_0):", ln):
        continue
    keep.append(ln)
s = "\n".join(keep)
# 4. decode helpers must return the coop-matrix component type
s = s.replace("float16_t faDecodeK(const", "float faDecodeK(const")
s = s.replace("float16_t faDecodeV(const", "float faDecodeV(const")
s = s.replace("f16vec4 faDecodeKVector(const", "vec4 faDecodeKVector(const")
s = s.replace("f16vec4 faDecodeVVector(const", "vec4 faDecodeVVector(const")
s = s.replace("default: return float16_t(0);", "default: return 0.0;")
s = s.replace("default: return f16vec4(0);", "default: return vec4(0.0);")
(d / "fa_up.comp").write_text(s)
print("fa_up.comp", len(s.split(chr(10))), "lines")
EOF

cd "$DEST"
glslangValidator -V --target-env vulkan1.3 -I. \
    -DACC_TYPE=float -DACC_TYPEV4=vec4 -DD_TYPEV4=vec4 -DDATA_A_F32=1 \
    -DQ_TYPE=float -DD_TYPE=float -DFLOAT_TYPE=float -DFLOAT_TYPEV4=vec4 \
    -DDEQUANTFUNC=dequantFuncF32 -DBLOCK_SIZE=4 \
    fa_up.comp -o fa_up.spv

ls -la fa_up.spv
echo "built: $DEST/fa_up.spv"
