"""Ideogram 4.6 dev -> one GGUF for the universal phone engine (2026-12-14). 8-bit ConvRot (BITS=4 for 4-bit,
Q4K=1 for the Vulkan engine's two-level 4-bit), meant to be STREAMED (STREAM=1): far more than a phone holds at once.
Blocks b0..b33 = layers.0..33.
Per block: qkv (as stored: the rotation already works on halves), o, mlp_in ([w1 8][w3 8] per 16 rows), down; qn, kn;
mod (4D x 512, fp16) + mod.b; the norm weights n1 n2 f1 f2.
Small: x_in (input_proj, columns in the latent's channel order c * 4 + pi * 2 + pj, padded to 256 inputs) + b (with the
picture's indicator rows), r_in (ref_latent_proj) + b (the reference's), txt0..txt12 (llm_cond_proj's columns of tap
k: features h * 13 + k) + txt0.b (the prompt's), cond_norm; t1 t2 tp out_scale (fp16) + b; out (minus the output
layer, rows in the latent's channel order) + b.
Usage: python pack_ideogram.py <out.gguf>   (ComfyUI's venv; SRC overrides the source file)"""
import os
import sys
sys.path[:0] = ["/home/debian/anima-qnn", "/home/debian/llama.cpp/gguf-py"]
import numpy as np
import torch
from safetensors import safe_open
import anima_qnn
import gguf

OUT = sys.argv[1]
GS, BITS = int(os.environ.get("GS", "32")), int(os.environ.get("BITS", "8"))
SRC = os.environ.get("SRC", "/data/phone-v81/ideogram/models/ideogram_4.6_bf16.safetensors")
D, FF, NL, TAPS = 4608, 12288, 34, 13
dev = "cuda" if torch.cuda.is_available() else "cpu"
HT = anima_qnn._HT.to(dev)
f = safe_open(SRC, "pt")
pre = next((p for p in ("model.diffusion_model.", "diffusion_model.", "") if f"{p}input_proj.weight" in f.keys()), "")
g = lambda k: f.get_tensor(pre + k).to(dev).float()
writer = gguf.GGUFWriter(OUT, "ugpu")
index = []
TOK_OF_LAT = torch.tensor([(k % 4) * 32 + k // 4 for k in range(128)], device=dev)

def put(name, kind, a, M, K):
    writer.add_tensor(name, np.ascontiguousarray(a))
    index.append(f"{name} {kind} {M} {K}")
def f16(name, w): put(name, "f16", w.half().contiguous().cpu().numpy(), *w.shape)
def f32(name, v): put(name, "f32", v.float().contiguous().cpu().numpy(), v.numel(), 1)
def rotw(w):
    M, K = w.shape
    return (w.reshape(M, K // HT.shape[0], HT.shape[0]) @ HT).reshape(M, K)
def q8(name, w, b=None):
    M, K = w.shape
    t = rotw(w).view(M, K // GS, GS)
    s = t.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    q = (t / s).round().clamp(-127, 127).to(torch.int8).view(M, K)
    put(name, "q8", q.view(M, K // 16, 16).permute(1, 0, 2).contiguous().cpu().numpy(), M, K)
    put(name + ".s", "qs", s.view(M, K // GS).contiguous().cpu().numpy().astype(np.float32), M, K // GS)
    if b is not None: f32(name + ".b", b)
def q4(name, w, b=None):
    M, K = w.shape
    t = rotw(w).view(M, K // GS, GS)
    s = t.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7
    q = (t / s).round().clamp(-8, 7).to(torch.int16).view(M, K // 32, 2, 16)
    by = ((q[:, :, 0] & 15) | ((q[:, :, 1] & 15) << 4)).to(torch.uint8)
    put(name, "q4", by.permute(1, 0, 2).contiguous().cpu().numpy().view(np.int8), M, K)
    put(name + ".s", "qs", (s / 16).view(M, K // GS).contiguous().cpu().numpy().astype(np.float32), M, K // GS)
    if b is not None: f32(name + ".b", b)
def q4k(name, w, b=None):
    """4-bit with two-level scales for the Vulkan engine (Q4K=1): as pack_qwen.py's q4k"""
    M, K = w.shape
    t = rotw(w).view(M, K // 256, 8, 32)
    s32 = t.abs().amax(-1).clamp_min(1e-12) / 7
    best = None
    for fct in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75):
        d = s32.amax(-1, keepdim=True) / 15 * fct
        sc = (s32 / d).round().clamp(1, 15)
        st = (d * sc).unsqueeze(-1)
        q = (t / st).round().clamp(-8, 7)
        e = ((q * st - t) ** 2).sum((-1, -2))
        if best is None: best = [e, d, sc, q]
        else:
            gm = e < best[0]
            best = [torch.where(gm, e, best[0]), torch.where(gm[..., None], d, best[1]), torch.where(gm[..., None], sc, best[2]),
                    torch.where(gm[..., None, None], q, best[3])]
    _, d, sc, q = best
    q = q.to(torch.int16).view(M, K // 32, 2, 16)
    by = ((q[:, :, 0] & 15) | ((q[:, :, 1] & 15) << 4)).to(torch.uint8)
    put(name, "q4", by.permute(1, 0, 2).contiguous().cpu().numpy().view(np.int8), M, K)
    put(name + ".s", "qs", d.view(M, K // 256).contiguous().cpu().numpy().astype(np.float32), M, K // 256)
    put(name + ".sc", "q4sc", sc.to(torch.uint8).view(M, K // 32).contiguous().cpu().numpy().view(np.int8), M, K // 32)
    if b is not None: f32(name + ".b", b)
qb = (q4k if os.environ.get("Q4K") else q4) if BITS == 4 else q8
def pair_rows(gate, up):
    n = gate.shape[0]
    return torch.stack([gate.view(n // 8, 8, -1), up.view(n // 8, 8, -1)], 1).reshape(2 * n, -1)

with torch.no_grad():
    for i in range(NL):
        p, o = f"layers.{i}.", f"b{i}."
        qb(o + "qkv", g(p + "attention.qkv.weight"))
        qb(o + "o", g(p + "attention.o.weight"))
        qb(o + "mlp_in", pair_rows(g(p + "feed_forward.w1.weight"), g(p + "feed_forward.w3.weight")))
        qb(o + "down", g(p + "feed_forward.w2.weight"))
        f32(o + "qn", g(p + "attention.norm_q.weight")); f32(o + "kn", g(p + "attention.norm_k.weight"))
        f16(o + "mod", g(p + "adaln_modulation.weight")); f32(o + "mod.b", g(p + "adaln_modulation.bias"))
        for n, k in (("n1", "attention_norm1"), ("n2", "attention_norm2"), ("f1", "ffn_norm1"), ("f2", "ffn_norm2")):
            f32(o + n, g(p + k + ".weight"))
        print("block", i, flush=True)
    eii, rli = g("embed_image_indicator.weight"), g("reference_latent_indicator.weight")
    xw = g("input_proj.weight")[:, TOK_OF_LAT]
    q8("x_in", torch.cat([xw, torch.zeros_like(xw)], 1), g("input_proj.bias") + eii[1] + rli[0])
    q8("r_in", g("ref_latent_proj.weight"), g("ref_latent_proj.bias") + eii[0] + rli[1])
    cw = g("llm_cond_proj.weight")
    for k in range(TAPS):
        q8(f"txt{k}", cw[:, k::TAPS].contiguous(), (g("llm_cond_proj.bias") + eii[0] + rli[0]) if k == 0 else None)
    del cw
    f32("cond_norm", g("llm_cond_norm.weight"))
    f16("t1", g("t_embedding.mlp_in.weight")); f32("t1.b", g("t_embedding.mlp_in.bias"))
    f16("t2", g("t_embedding.mlp_out.weight")); f32("t2.b", g("t_embedding.mlp_out.bias"))
    f16("tp", g("adaln_proj.weight")); f32("tp.b", g("adaln_proj.bias"))
    f16("out_scale", g("final_layer.adaln_modulation.weight")); f32("out_scale.b", g("final_layer.adaln_modulation.bias"))
    q8("out", -g("final_layer.linear.weight")[TOK_OF_LAT], -g("final_layer.linear.bias")[TOK_OF_LAT])
writer.add_string("ugpu.model", "ideogram")
writer.add_string("ugpu.index", "\n".join(index))
writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
print("wrote", OUT, os.path.getsize(OUT) / 1e9, "GB,", len(index), "tensors")
