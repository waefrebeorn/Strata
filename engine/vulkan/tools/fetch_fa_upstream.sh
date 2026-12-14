#!/usr/bin/env bash
# Fetch the reference coopmat2 flash-attention shaders at a PINNED upstream revision.
#
# Why this exists: our shaders/q4/fa_cm2.comp is a hand-edited snapshot (347 lines
# against upstream's 680) of ggml's flash_attn_cm2.comp, and its vendored
# flash_attn_base.glsl is 220 lines against 347 - missing GQA_TOK (spec constant 17)
# and the row_tok/row_head helpers. Seven localised theories about which line is
# wrong all died against measurement (see docs/research/PREFILL-BATCH-AND-NUMERICS.md).
# The remaining work is a PORT, and a port needs the reference text held still.
#
# Pinned to c17655bcec2c6449a66f945aa88243a1e8cee0d3 (2026-12-02, "vulkan: add
# support for kv rows to Flash Attention (#33172)"), the most recent commit touching
# flash_attn_cm2.comp as of 2026-12-14. Do not fetch master: the point is that the
# bytes we port against do not move under us.
#
#   bash tools/fetch_fa_upstream.sh            # fetch into shaders/q4/upstream/
#   bash tools/fetch_fa_upstream.sh --check    # verify the pinned files are present
set -euo pipefail

SHA=c17655bcec2c6449a66f945aa88243a1e8cee0d3
BASE=https://raw.githubusercontent.com/ggml-org/llama.cpp/$SHA/ggml/src/ggml-vulkan/vulkan-shaders
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/shaders/q4/upstream"

FILES="flash_attn_cm2.comp flash_attn_base.glsl types.glsl dequant_funcs_cm2.glsl fa_types.glsl ggml_type_ids.glsl dequant_funcs.glsl"
# ggml's host side, needed for the push-constant layout and the spec constants
HOSTFILES="ggml-vulkan.cpp"

if [ "${1:-}" = "--check" ]; then
    st=0
    for f in $FILES; do
        if [ -s "$DEST/$f" ]; then echo "ok   $f ($(wc -l < "$DEST/$f") lines)"
        else echo "MISSING $f"; st=1; fi
    done
    [ -s "$DEST/ggml-vulkan.cpp" ] && echo "ok   ggml-vulkan.cpp" || { echo "MISSING ggml-vulkan.cpp"; st=1; }
    exit $st
fi

mkdir -p "$DEST"
for f in $FILES; do
    curl -sSfL "$BASE/$f" -o "$DEST/$f"
    printf '%-28s %5s lines  %s\n' "$f" "$(wc -l < "$DEST/$f")" "$(sha256sum "$DEST/$f" | cut -c1-16)"
done
# the host file lives one directory up from the shader dir
curl -sSfL "https://raw.githubusercontent.com/ggml-org/llama.cpp/$SHA/ggml/src/ggml-vulkan/ggml-vulkan.cpp" -o "$DEST/ggml-vulkan.cpp"
printf '%-28s %5s lines  %s\n' ggml-vulkan.cpp "$(wc -l < "$DEST/ggml-vulkan.cpp")" "$(sha256sum "$DEST/ggml-vulkan.cpp" | cut -c1-16)"

# ggml's generator prepends the include extension; glslang needs it declared.
python3 - "$DEST" <<'PYEOF'
import sys, pathlib
d = pathlib.Path(sys.argv[1])
src = (d/"flash_attn_cm2.comp").read_text()
if "GL_GOOGLE_include_directive" not in src:
    src = src.replace("#version 450", "#version 450\n#extension GL_GOOGLE_include_directive : enable", 1)
    (d/"flash_attn_cm2_probe.comp").write_text(src)
PYEOF

cat > "$DEST/REVISION" <<EOF
source: ggml-org/llama.cpp
commit: $SHA
date:   2026-12-02
reason: last commit touching flash_attn_cm2.comp as of 2026-12-14
note:   reference text for porting fa_cm2.comp + flash_attn_base.glsl. NOT built by
        the engine - our .spv pipeline compiles shaders/q4/*.comp only.
EOF

echo
echo "next: diff our q4/flash_attn_base.glsl (220) against upstream/flash_attn_base.glsl (346) for GQA_TOK (spec 17) + row_tok/row_head"
echo
echo "compile probe (see docs/research/PREFILL-BATCH-AND-NUMERICS.md):"
echo "  glslangValidator -V --target-env vulkan1.3 -I. \\"
echo "    -DACC_TYPE=float -DACC_TYPEV4=vec4 -DD_TYPEV4=vec4 -DDATA_A_F32=1 \\"
echo "    -DQ_TYPE=float -DD_TYPE=float -DDEQUANTFUNC=dequantFuncF32 -DBLOCK_SIZE=4 \\"
echo "    flash_attn_cm2.comp -o /tmp/up.spv"
