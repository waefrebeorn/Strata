#!/usr/bin/env python3
"""Generate the .strata v1.1 fixture expected by strata_v1_1_inkling2_test.

Sections: 0 manifest (zstd JSON: s1 tensor table + y_first8 + dspark_tok),
1 tensor blob, 3 expert dir + vram_load_order (flags&1), 4 expert bodies.
Header flags patched to 1 (minor=1) after finalize.
Refs computed with numpy float32 mirroring inkling2_loop.cpp op-for-op;
expert dots use squant dot_sk_q8_1 (exact integer accumulation, matches C++).
"""
import hashlib, struct, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # tools/ -> squant package root
from squant.codecs import CODE_IDS, SUPERBLOCK_BYTES, dot_sk_q8_1, encode_sk, decode_sk, quantize_q8_1_g64
from squant.strata_format import StrataWriter, StrataExpertEntry, PROFILE_TIERED

rng = np.random.default_rng(20261210)
HID, INTER = 2304, 1152
EPS = np.float32(1e-6)

def rms(x):
    ss = np.float32(0.0)
    for v in x: ss = np.float32(ss + v * v)
    inv = np.float32(1.0) / np.sqrt(ss / np.float32(x.size) + EPS, dtype=np.float32)
    return (x * inv).astype(np.float32)

def situ(g, u):
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-g, dtype=np.float32))
    return (np.float32(4.0) * np.tanh(g / np.float32(4.0), dtype=np.float32) * sig *
            (np.float32(25.0) * np.tanh(u / np.float32(25.0), dtype=np.float32))).astype(np.float32)

def dot(a, b):  # float32 sequential-ish dot (numpy pairwise; refs tol 1e-5)
    return np.float32(a @ b)

# --- experts ---
pairs = [("S2_K", "S3_K"), ("S3_K", "S3_K"), ("S1.5", "S1.5"), ("S4_K", "S4_K"), ("S1.25", "S1.25")]
for g, d in pairs: assert g in CODE_IDS and d in CODE_IDS, (g, d)
x_in = (rng.standard_normal(HID) * 0.5).astype(np.float32)
bodies = bytearray(); dir_entries = []; y_first8 = []
for idx, (gu_code, dn_code) in enumerate(pairs):
    w_gu = (rng.standard_normal((2 * INTER, HID)) * 0.04).astype(np.float32)
    w_dn = (rng.standard_normal((HID, INTER)) * 0.04).astype(np.float32)
    sq_xd = np.ones(INTER, dtype=np.float16)  # inv-scale = 1 in C++ dn SK path
    enc_gu = encode_sk(w_gu, gu_code); enc_dn = encode_sk(w_dn, dn_code)
    # manual geometry (codecs.expert_body_bytes asserts inter%256; 1152 fails it, C++ handles via paired packing)
    dn_off = 2*INTER + (2*INTER*HID//256)*SUPERBLOCK_BYTES[gu_code]
    aligned_b = -(-(dn_off + (HID*INTER//256)*SUPERBLOCK_BYTES[dn_code]) // 4096) * 4096
    body_start = len(bodies)
    raw = sq_xd.tobytes() + enc_gu + enc_dn
    assert len(raw) <= aligned_b
    bodies.extend(raw); bodies.extend(b"\x00" * (aligned_b - len(raw)))
    # reference eval: gu dots -> SITU -> dn dots (exact Q8_1 integer dots)
    sb_g = SUPERBLOCK_BYTES[gu_code] * (HID//256)
    gu = np.array([dot_sk_q8_1(enc_gu[r*sb_g:(r+1)*sb_g], gu_code, x_in) for r in range(2*INTER)], dtype=np.float32)
    act = situ(gu[0::2], gu[1::2])
    # dn: paired2 Q8 dot == f32 dot of exact-dequantized weights with dequantized quantized act
    qs, dd, _ss = quantize_q8_1_g64(act)
    act_q = (qs.astype(np.float32) * dd[:, None]).reshape(-1).astype(np.float32)
    y = (decode_sk(enc_dn, dn_code).reshape(HID, INTER) @ act_q).astype(np.float32)
    y_first8.append([float(v) for v in y[:8]])
    dir_entries.append(StrataExpertEntry(expert_id=idx, gu_code_id=CODE_IDS[gu_code],
        dn_code_id=CODE_IDS[dn_code], cluster_id=0, flags=0, body_offset=body_start,
        body_bytes=aligned_b, dn_offset=dn_off))
    print(f"expert {idx} {gu_code}/{dn_code} body={aligned_b} y0={y[0]:.6f}", flush=True)

# --- section-1 op tensors + refs ---
def R(*shape, s=0.3): return (rng.standard_normal(shape) * s).astype(np.float32).reshape(-1)
b0, b1, cur = R(64, s=1.0), R(64, s=1.0), R(64, s=1.0)
q_res = R(3, 64, s=0.5)
states = np.stack([rms(b0), rms(b1), rms(cur)])           # [3,64]
mix = np.empty((3, 64), dtype=np.float32)
for q in range(3):
    sc = (states @ q_res.reshape(3,64)[q]) * np.float32(1.0/8.0)
    w = np.exp(sc - sc.max(), dtype=np.float32); w = (w / w.sum()).astype(np.float32)
    mix[q] = (states * w[:, None]).sum(axis=0).astype(np.float32)

msg = R(64, s=1.0); w_down = R(16, 128); w_gain = R(64, 16); w_forget = R(64, 16)
cat = np.concatenate([rms(cur), rms(msg)])
gate = np.array([dot(w_down.reshape(16,128)[r], cat) for r in range(16)], dtype=np.float32)
g_ = np.tanh(np.array([dot(w_gain.reshape(64,16)[d], gate) for d in range(64)]), dtype=np.float32)
f_ = np.tanh(np.array([dot(w_forget.reshape(64,16)[d], gate) for d in range(64)]), dtype=np.float32)
ctrl_out = ((np.float32(1.0)-f_) * cur + g_ * msg).astype(np.float32)

hist = R(3, 64, s=1.0); sw = R(64, 4); dt = R(4, 4)
h = hist.reshape(3, 64)
acc = h[0]*sw.reshape(64,4)[:,0] + h[1]*sw.reshape(64,4)[:,1] + h[2]*sw.reshape(64,4)[:,2] + cur*sw.reshape(64,4)[:,3]
dtv = dt.reshape(4,4)
for c_ in range(64):
    hd = c_ // 16
    acc[c_] += cur[c_]*dtv[hd,0] + h[2,c_]*dtv[hd,1] + h[1,c_]*dtv[hd,2] + h[0,c_]*dtv[hd,3]
sconv_out = ((cur + acc) * np.float32(1.0/3.0)).astype(np.float32)

state0 = R(16, s=0.5); ctx_v = R(64, s=0.5); base_l = R(32, s=0.5)
mw1 = R(32, 16); rp_w = R(48, 160); rp_b = R(48); ho_w = R(64, 16); ho_b = R(64); unemb = R(32, 64, s=0.2)
joint = np.concatenate([state0, mw1.reshape(32,16)[7], cur, ctx_v]).astype(np.float32)
proj = (rp_w.reshape(48,160) @ joint + rp_b).astype(np.float32)
gate2 = np.float32(1.0) / (np.float32(1.0) + np.exp(-proj[:16], dtype=np.float32))
cand = np.tanh(proj[16:32], dtype=np.float32)
state1 = (cand + gate2 * (state0 - cand)).astype(np.float32)
latent = np.tanh(proj[32:48], dtype=np.float32)
corr = (ho_w.reshape(64,16) @ latent + ho_b).astype(np.float32)
bias = (unemb.reshape(32,64) @ corr).astype(np.float32)
dl = (np.float32(30.0) * np.tanh((base_l + bias) / np.float32(30.0), dtype=np.float32)).astype(np.float32)
dspark_tok = int(np.argmax(dl))

tensors = {
    "x_in": x_in, "b0": b0, "b1": b1, "cur": cur, "q_res": q_res, "mix_out": mix.reshape(-1),
    "msg": msg, "w_down": w_down, "w_gain": w_gain, "w_forget": w_forget, "ctrl_out": ctrl_out,
    "hist": hist, "sw": sw, "dt": dt, "sconv_out": sconv_out,
    "state0": state0, "ctx_v": ctx_v, "base_l": base_l, "mw1": mw1, "rp_w": rp_w, "rp_b": rp_b,
    "ho_w": ho_w, "ho_b": ho_b, "unemb": unemb, "state1": state1, "dspark_logits": dl,
}
blob = bytearray(); s1meta = {}
for name, arr in tensors.items():
    while len(blob) % 64: blob.append(0)
    s1meta[name] = {"offset": len(blob), "numel": int(arr.size)}
    blob.extend(arr.astype(np.float32).tobytes())

order = np.array([0, 2, 1, 3, 4], dtype=np.uint16)
sec3 = b"".join(e.pack() for e in dir_entries) + order.tobytes()
manifest = {"s1": s1meta, "experts": [{"y_first8": row} for row in y_first8], "dspark_tok": dspark_tok,
            "format": "strata-v1.1-fixture", "n_experts": 5}
import sys as _s
out = _s.argv[1] if len(_s.argv) > 1 else "/tmp/fixture11.strata"
w = StrataWriter(out, profile=PROFILE_TIERED, engram_shard_sha256=hashlib.sha256(b"fixture11").digest())
w.write_manifest(manifest)
w.write_section_bytes(1, bytes(blob))
w.write_section_bytes(2, b"\x00" * 4096)
w.write_section_bytes(3, sec3, flags=1)
w.write_section_bytes(4, bytes(bodies))
w.finalize()
with open(out, "r+b") as f:  # header flags u32 @8 := 1 (minor=1)
    f.seek(8); f.write(struct.pack("<I", 1))
print("wrote", out, Path(out).stat().st_size, "dspark_tok", dspark_tok)
