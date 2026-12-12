def grab_tables(path, names):
    s = open(path).read()
    out = []
    for nm in names:
        i = s.index(nm)
        j = s.index(');', i) + 2
        ls = s.rindex('\n', 0, i) + 1
        out.append(s[ls:j])
    return '\n'.join(out)

SKEL = '''// {name}_gemm.comp - grouped expert GEMM: grid.z = expert group (GTAB expert,start,rows16).
// Y[start..start+rows16][N] = A[start..][K] @ W_expert^T for all groups in ONE dispatch.
// BM16 x BN128 x BK32, WG256 = 8 subgroups along N. B dequantized to int8 in BSCR (k-major),
// per-(row,32chunk) scale dg[n]{extra}. Push {{N, K}}. A int8 from q8_act (SX per row/chunk).
#version 450
#extension GL_KHR_memory_scope_semantics : enable
#extension GL_KHR_cooperative_matrix : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer W {{ uvec4 w4[]; }};
layout(set = 0, binding = 1) readonly buffer A {{ int8_t a[]; }};
layout(set = 0, binding = 2) readonly buffer SX {{ float sx[]; }};
layout(set = 0, binding = 3) buffer Y {{ float y[]; }};
layout(set = 0, binding = 4) readonly buffer GTAB {{ uvec4 gtab[]; }};
layout(push_constant) uniform PC {{ uint N; uint K; }} pc;

{tables}

shared {griddecl}
{ksdecl}
shared float dg[{dgdecl}];
shared int8_t bscr[{bscrn}];  // per-WG dequant tile in shared (leg72)
shared int32_t tmps[4096];

uint rdbyte(uint byteidx) {{
    return (w4[byteidx >> 4u][(byteidx >> 2u) & 3u] >> ((byteidx & 3u) * 8u)) & 0xFFu;
}}
uint word_at(uint byteidx) {{  // byteidx multiple of 4
    return w4[byteidx >> 4u][(byteidx >> 2u) & 3u];
}}
uint get32(uint byteoff) {{
    const uint base = byteoff & ~3u;
    const uint sh = (byteoff & 3u) * 8u;
    const uint w0 = word_at(base);
    return sh == 0u ? w0 : ((w0 >> sh) | (word_at(base + 4u) << (32u - sh)));
}}
float half_at(uint byteidx) {{
    return unpackHalf2x16(get32(byteidx) & 0xFFFFu).x;
}}

void main() {{
    const uint t = gl_LocalInvocationID.x;
    const uint sg = t >> 5u;
    const uint n0 = gl_WorkGroupID.x * 128u;
    const uint grp_e = gtab[gl_WorkGroupID.z].x;
    const uint arow = gtab[gl_WorkGroupID.z].y;
    const uint rows16 = gtab[gl_WorkGroupID.z].z;
    if (rows16 == 0u) return;
    const uint nb = pc.K >> 8u;
    const uint ng = pc.K >> 5u;
    const uint gxmax = (pc.N + 127u) >> 7u;
    const uint wgid = gl_WorkGroupID.z * gxmax + gl_WorkGroupID.x;
    const uint wbase = grp_e * pc.N * nb * {bs}u;
    {gridload}
    barrier();
    float accr[8];
    for (uint i = 0u; i < 8u; ++i) accr[i] = 0.0;

    for (uint k0 = 0u; k0 < pc.K; k0 += 32u) {{
        const uint blk256 = k0 >> 8u;
        const uint ib = (k0 >> 5u) & 7u;
        {{
            const uint n = {nmap};
            const uint h = {hmap};
            const uint gn = n0 + n;
            if (gn < pc.N) {{
                const uint bb = wbase + gn * nb * {bs}u + blk256 * {bs}u;
                const float d = half_at(bb);
{dequant}
            }} else {{
                {zerodg}
                for (uint jj = 0u; jj < 16u; ++jj) bscr[(h * 16u + jj) * 144u + n] = int8_t(0);
                {zerodg2}
            }}
        }}
        barrier();
{steps}
        // (leg86: trailing barrier removed, dg double-buffered)
    }}
    for (uint e = 0u; e < 8u; ++e) {{
        const uint m = ((t >> 4u) & 1u) | (((t >> 7u) & 1u) << 1u) | (((e >> 1u) & 1u) << 2u) | (((e >> 2u) & 1u) << 3u);
        const uint n = (t & 15u) | (((t >> 5u) & 1u) << 4u) | (((t >> 6u) & 1u) << 5u) | ((e & 1u) << 6u);
        const uint gn = n0 + n;
        if (m < rows16 && gn < pc.N) y[(arow + m) * pc.N + gn] = accr[e];
    }}
}}
'''

def steps_single():
    return '''        coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> fa;
        coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> fb;
        coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc;
        coopMatLoad(fa, a, arow * pc.K + k0, pc.K, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(fb, bscr, sg * 16u, 144u, gl_CooperativeMatrixLayoutRowMajor);
        acc = coopMatMulAdd(fa, fb, coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0));
        coopMatStore(acc, tmps, sg * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        barrier();
        const uint chunk = k0 >> 5u;
        for (uint e = 0u; e < 8u; ++e) {
            const uint m = ((t >> 4u) & 1u) | (((t >> 7u) & 1u) << 1u) | (((e >> 1u) & 1u) << 2u) | (((e >> 2u) & 1u) << 3u);
            const uint n = (t & 15u) | (((t >> 5u) & 1u) << 4u) | (((t >> 6u) & 1u) << 5u) | ((e & 1u) << 6u);
            accr[e] += float(tmps[(n >> 4u) * 256u + ((m & 15u) << 4u) + (n & 15u)]) * sx[(arow + m) * ng + chunk] * dg[chunk & 1u][n];
        }'''

def steps_double():
    out = []
    for s in (0, 1):
        out.append(f"""        {{
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> fa;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> fb;
            coopMatLoad(fa, a, arow * pc.K + k0, pc.K, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(fb, bscr, {s}u * 4608u + sg * 16u, 144u, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc;
            acc = coopMatMulAdd(fa, fb, coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0));
            coopMatStore(acc, tmps, sg * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            barrier();
            const uint chunk = k0 >> 5u;
            for (uint e = 0u; e < 8u; ++e) {{
                const uint m = ((t >> 4u) & 1u) | (((t >> 7u) & 1u) << 1u) | (((e >> 1u) & 1u) << 2u) | (((e >> 2u) & 1u) << 3u);
                const uint n = (t & 15u) | (((t >> 5u) & 1u) << 4u) | (((t >> 6u) & 1u) << 5u) | ((e & 1u) << 6u);
                accr[e] += float(tmps[(n >> 4u) * 256u + ((m & 15u) << 4u) + (n & 15u)]) * sx[(arow + m) * ng + chunk] * dg[chunk & 1u][{s}][n];
            }}
            barrier();
        }}""")
    return '\n'.join(out)

def steps_double_fused():
    return """        {
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> fa;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> fb;
            coopMatLoad(fa, a, arow * pc.K + k0, pc.K, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc;
            coopMatLoad(fb, bscr, sg * 16u, 144u, gl_CooperativeMatrixLayoutRowMajor);
            acc = coopMatMulAdd(fa, fb, coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0));
            coopMatStore(acc, tmps, sg * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(fb, bscr, 4608u + sg * 16u, 144u, gl_CooperativeMatrixLayoutRowMajor);
            acc = coopMatMulAdd(fa, fb, coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0));
            coopMatStore(acc, tmps, sg * 256u + 2048u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            barrier();
            const uint chunk = k0 >> 5u;
            for (uint e = 0u; e < 8u; ++e) {
                const uint m = ((t >> 4u) & 1u) | (((t >> 7u) & 1u) << 1u) | (((e >> 1u) & 1u) << 2u) | (((e >> 2u) & 1u) << 3u);
                const uint n = (t & 15u) | (((t >> 5u) & 1u) << 4u) | (((t >> 6u) & 1u) << 5u) | ((e & 1u) << 6u);
                const float sxm = sx[(arow + m) * ng + chunk];
                accr[e] += sxm * (dg[chunk & 1u][0][n] * float(tmps[(n >> 4u) * 256u + ((m & 15u) << 4u) + (n & 15u)])
                                + dg[chunk & 1u][1][n] * float(tmps[2048 + (n >> 4u) * 256u + ((m & 15u) << 4u) + (n & 15u)]));
            }
            // (leg86: fused trailing barrier removed)
        }"""

def gen(name, disp, bs, tables, griddecl, ksdecl, gridload, dequant, two, remap=False):
    dgdecl = '2][2][128' if two else '2][128'
    zerodg = 'dg[(k0 >> 5u) & 1u][h][n] = 0.0;' if two else 'dg[(k0 >> 5u) & 1u][n] = 0.0;'
    zerodg2 = 'for (uint jj = 0u; jj < 16u; ++jj) bscr[(1u - h) * 4608u + (h * 16u + jj) * 144u + n] = int8_t(0);\n                dg[(k0 >> 5u) & 1u][1u - h][n] = 0.0;' if two else ''
    s = SKEL.format(name=name, disp=disp, extra=' x2 half-tiles (two db scales per chunk)' if two else '',
                    tables=tables, griddecl=griddecl, ksdecl=ksdecl, dgdecl=dgdecl,
                    gridload=gridload, bs=bs, bscrn=('9216' if two else '4608'),
                    dequant=dequant, zerodg=zerodg, zerodg2=zerodg2,
                    nmap=('t & 127u' if remap else 't >> 1u'), hmap=('t >> 7u' if remap else 't & 1u'),
                    steps=(steps_double_fused() if two=='fused' else steps_double() if two else steps_single()))
    if two != 'fused':
        s = s.replace('shared int32_t tmps[4096];', 'shared int32_t tmps[2048];')
    open(f'shaders/q4/{name}_gemm.comp', 'w').write(s)
    print('wrote', name)

# ---- IQ2_XXS ----
tab = grab_tables('shaders/q4/iq2xxs_mv.comp', ['IQ2XXS_GRID_LO', 'IQ2XXS_GRID_HI', 'KSIGNS'])
deq = '''                const uint aux0 = get32(bb + 2u + ib * 8u);
                const uint aux1 = get32(bb + 6u + ib * 8u);
                const float db = d * (0.5 + float(aux1 >> 28u)) * 0.25;
                dg[(k0 >> 5u) & 1u][n] = db;
                const uint ea = (aux0 >> (16u * h)) & 0xFFu;
                const uint eb = (aux0 >> (16u * h + 8u)) & 0xFFu;
                const uint spa = (aux1 >> (14u * h)) & 0x7Fu;
                const uint spb = (aux1 >> (14u * h + 7u)) & 0x7Fu;
                const uint sga = spa ^ ((uint(bitCount(spa)) & 1u) << 7u); // leg116 popcnt signs (CUDA PR#19624)
                const uint sgb = spb ^ ((uint(bitCount(spb)) & 1u) << 7u);
                const uvec2 ga2 = grid2[ea]; const uint gloa = ga2.x, ghia = ga2.y; // leg118
                const uvec2 gb2 = grid2[eb]; const uint glob = gb2.x, ghib = gb2.y;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    const uint gw = jj < 4u ? gloa : ghia;
                    const uint mag = (gw >> ((jj & 3u) * 8u)) & 0xFFu;
                    const uint nega = 0u - ((sga >> jj) & 1u); const int v = int(int8_t((mag ^ nega) - nega));
                    bscr[(h * 16u + jj) * 144u + n] = int8_t(v);
                }
                for (uint jj = 0u; jj < 8u; ++jj) {
                    const uint gw = jj < 4u ? glob : ghib;
                    const uint mag = (gw >> ((jj & 3u) * 8u)) & 0xFFu;
                    const uint negb = 0u - ((sgb >> jj) & 1u); const int v = int(int8_t((mag ^ negb) - negb));
                    bscr[(h * 16u + 8u + jj) * 144u + n] = int8_t(v);
                }'''
gen('iq2xxs', 'IQ2_XXS', 66, tab, 'uvec2 grid2[256];', 'shared uint kstab[32];',
    'if (t < 256u) { grid2[t] = uvec2(IQ2XXS_GRID_LO[t], IQ2XXS_GRID_HI[t]); }\n    if (t < 32u) kstab[t] = KSIGNS[t];', deq, False)

# ---- IQ2_XS ----
tab = grab_tables('shaders/q4/iq2xs_mv.comp', ['IQ2XS_GRID_LO', 'IQ2XS_GRID_HI', 'KSIGNS'])
deq = '''                const uint sb = rdbyte(bb + 66u + ib);
                const float db = d * (0.5 + float(h == 0u ? (sb & 0xFu) : (sb >> 4u))) * 0.25;
                dg[(k0 >> 5u) & 1u][h][n] = db;
                const uint q01 = get32(bb + 2u + ib * 8u);
                const uint q23 = get32(bb + 6u + ib * 8u);
                const uint qa = h == 0u ? (q01 & 0xFFFFu) : (q23 & 0xFFFFu);
                const uint qb = h == 0u ? (q01 >> 16u) : (q23 >> 16u);
                const uint sa2 = qa >> 9u, sbx = qb >> 9u;
                const uint sga = sa2 ^ ((uint(bitCount(sa2)) & 1u) << 7u); // leg116 popcnt signs
                const uint sgb = sbx ^ ((uint(bitCount(sbx)) & 1u) << 7u);
                const uvec2 ga2 = grid2[qa & 511u]; const uint gloa = ga2.x, ghia = ga2.y; // leg118
                const uvec2 gb2 = grid2[qb & 511u]; const uint glob = gb2.x, ghib = gb2.y;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    const uint gw = jj < 4u ? gloa : ghia;
                    const uint mag = (gw >> ((jj & 3u) * 8u)) & 0xFFu;
                    const uint nega = 0u - ((sga >> jj) & 1u); const int v = int(int8_t((mag ^ nega) - nega));
                    bscr[h * 4608u + (h * 16u + jj) * 144u + n] = int8_t(v);
                    bscr[(1u - h) * 4608u + (h * 16u + jj) * 144u + n] = int8_t(0);
                }
                for (uint jj = 0u; jj < 8u; ++jj) {
                    const uint gw = jj < 4u ? glob : ghib;
                    const uint mag = (gw >> ((jj & 3u) * 8u)) & 0xFFu;
                    const uint negb = 0u - ((sgb >> jj) & 1u); const int v = int(int8_t((mag ^ negb) - negb));
                    bscr[h * 4608u + (h * 16u + 8u + jj) * 144u + n] = int8_t(v);
                    bscr[(1u - h) * 4608u + (h * 16u + 8u + jj) * 144u + n] = int8_t(0);
                }'''
gen('iq2xs', 'IQ2_XS', 74, tab, 'uvec2 grid2[512];', 'shared uint kstab[32];',
    'for (uint i = t; i < 512u; i += 256u) { grid2[i] = uvec2(IQ2XS_GRID_LO[i], IQ2XS_GRID_HI[i]); }\n    if (t < 32u) kstab[t] = KSIGNS[t];', deq, True, remap=True)

# ---- IQ2_S ----
tab = grab_tables('shaders/q4/iq2s_mv.comp', ['IQ2S_GRID_LO', 'IQ2S_GRID_HI'])
deq = '''                const uint sb = rdbyte(bb + 74u + ib);
                const float db = d * (0.5 + float(h == 0u ? (sb & 0xFu) : (sb >> 4u))) * 0.25;
                dg[(k0 >> 5u) & 1u][h][n] = db;
                const uint qh = rdbyte(bb + 66u + ib);
                const uint qs4 = get32(bb + 2u + ib * 4u);
                const uint signs4 = get32(bb + 34u + ib * 4u);
                const uint s0 = 2u * h;
                const uint ga = ((qs4 >> (s0 * 8u)) & 0xFFu) | ((qh << (8u - 2u * s0)) & 0x300u);
                const uint gb = ((qs4 >> ((s0 + 1u) * 8u)) & 0xFFu) | ((qh << (6u - 2u * s0)) & 0x300u);
                const uint sga = (signs4 >> (s0 * 8u)) & 0xFFu;
                const uint sgb = (signs4 >> ((s0 + 1u) * 8u)) & 0xFFu;
                const uint gloa = gridLO[ga], ghia = gridHI[ga];
                const uint glob = gridLO[gb], ghib = gridHI[gb];
                for (uint jj = 0u; jj < 8u; ++jj) {
                    const uint j = h * 16u + jj;
                    const uint gw = jj < 4u ? gloa : ghia;
                    const uint byte = (gw >> ((jj & 3u) * 8u)) & 0xFFu;
                    const int v = int(int8_t(byte)) * (((sga >> jj) & 1u) != 0u ? -1 : 1);
                    bscr[h * 4608u + j * 144u + n] = int8_t(v);
                    bscr[(1u - h) * 4608u + j * 144u + n] = int8_t(0);
                }
                for (uint jj = 0u; jj < 8u; ++jj) {
                    const uint j = h * 16u + 8u + jj;
                    const uint gw = jj < 4u ? glob : ghib;
                    const uint byte = (gw >> ((jj & 3u) * 8u)) & 0xFFu;
                    const int v = int(int8_t(byte)) * (((sgb >> jj) & 1u) != 0u ? -1 : 1);
                    bscr[h * 4608u + j * 144u + n] = int8_t(v);
                    bscr[(1u - h) * 4608u + j * 144u + n] = int8_t(0);
                }'''
gen('iq2s', 'IQ2_S', 82, tab, 'uint gridLO[1024]; shared uint gridHI[1024];', '',
    'for (uint i = t; i < 1024u; i += 256u) { gridLO[i] = IQ2S_GRID_LO[i]; gridHI[i] = IQ2S_GRID_HI[i]; }', deq, 'fused')

# ---- IQ3_XXS ----
tab = grab_tables('shaders/q4/iq3xxs_mv.comp', ['IQ3XXS_GRID', 'KSIGNS'])
deq = '''                const uint aux = get32(bb + 66u + ib * 4u);
                const float db = d * (0.5 + float(aux >> 28u)) * 0.5;
                dg[(k0 >> 5u) & 1u][n] = db;
                const uint qs2 = get32(bb + 2u + ib * 8u);
                const uint qs2b = get32(bb + 6u + ib * 8u);
                const uint s0 = 2u * h;
                const uint spa = (aux >> (7u * s0)) & 0x7Fu;
                const uint spb = (aux >> (7u * (s0 + 1u))) & 0x7Fu;
                const uint sga = (kstab[spa >> 2u] >> ((spa & 3u) * 8u)) & 0xFFu;
                const uint sgb = (kstab[spb >> 2u] >> ((spb & 3u) * 8u)) & 0xFFu;
                const uint a1 = (s0 < 2u) ? ((qs2 >> (s0 * 16u)) & 0xFFu) : ((qs2b >> ((s0 - 2u) * 16u)) & 0xFFu);
                const uint a2 = (s0 < 2u) ? ((qs2 >> (s0 * 16u + 8u)) & 0xFFu) : ((qs2b >> ((s0 - 2u) * 16u + 8u)) & 0xFFu);
                const uint b1 = ((s0 + 1u) < 2u) ? ((qs2 >> ((s0 + 1u) * 16u)) & 0xFFu) : ((qs2b >> ((s0 - 1u) * 16u)) & 0xFFu);
                const uint b2 = ((s0 + 1u) < 2u) ? ((qs2 >> ((s0 + 1u) * 16u + 8u)) & 0xFFu) : ((qs2b >> ((s0 - 1u) * 16u + 8u)) & 0xFFu);
                const uint wa1 = grid3[a1], wa2 = grid3[a2], wb1 = grid3[b1], wb2 = grid3[b2];
                for (uint jj = 0u; jj < 8u; ++jj) {
                    const uint w = jj < 4u ? wa1 : wa2;
                    const uint byte = (w >> ((jj & 3u) * 8u)) & 0xFFu;
                    const int v = int(int8_t(byte)) * (((sga >> jj) & 1u) != 0u ? -1 : 1);
                    bscr[(h * 16u + jj) * 144u + n] = int8_t(v);
                }
                for (uint jj = 0u; jj < 8u; ++jj) {
                    const uint w = jj < 4u ? wb1 : wb2;
                    const uint byte = (w >> ((jj & 3u) * 8u)) & 0xFFu;
                    const int v = int(int8_t(byte)) * (((sgb >> jj) & 1u) != 0u ? -1 : 1);
                    bscr[(h * 16u + 8u + jj) * 144u + n] = int8_t(v);
                }'''
gen('iq3xxs', 'IQ3_XXS', 98, tab, 'uint grid3[256];', 'shared uint kstab[32];',
    'if (t < 256u) grid3[t] = IQ3XXS_GRID[t];\n    if (t < 32u) kstab[t] = KSIGNS[t];', deq, False)
