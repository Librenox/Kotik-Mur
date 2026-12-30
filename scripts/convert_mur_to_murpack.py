#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MurPack (.mur) converter — формат движка Теневой кот (Yingmao).

Структура файла .mur:
  0x00  8 байт   magic  b"MURPACK1"
  0x08  u32 LE   header_len
  0x0C  header_len байт  JSON (utf-8):
        {"format":"murpack","version":1,"arch":"mur","name":...,
         "config":{...MurConfig...},
         "tokenizer":{"type":"byte_bpe","vocab":[65536 str],"merges":["a b",...],
                      "bos":1,"eos":2,"pad":0,"special_tokens":{"<|pad|>":0,...}},
         "tensors":[{"name":..., "dtype":"f16|f32|bf16|q8_0", "shape":[...],
                     "offset":<от начала данных>, "nbytes":..., "row_size":...}, ...]}
  data  тензоры, каждый выровнен на 64 байта, offset считается от начала data.

Использование:
  python3 convert_mur_to_murpack.py <model_dir> -o mur-150m.mur [--dtype f16|f32|bf16|q8]
"""
import argparse, json, os, struct, sys
import numpy as np

MAGIC = b"MURPACK1"
ALIGN = 64


def quantize_q8(arr: np.ndarray):
    """Q8_0-подобная блоковая квантизация: блок 32 значения -> f16 scale + 32 int8."""
    a = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(a).max(axis=1, keepdims=True)
    scale = (amax / 127.0).astype(np.float16)  # f16
    inv = np.where(scale.astype(np.float32) > 0, 1.0 / scale.astype(np.float32), 0.0)
    q = np.clip(np.rint(a * inv), -127, 127).astype(np.int8)
    # упаковка: [nblocks, 32 int8] + [nblocks] f16 scales в конце
    return q.reshape(-1), scale.reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--dtype", choices=["f16", "f32", "bf16", "q8"], default="f16")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    d = args.model_dir
    cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    from safetensors.numpy import load_file
    sd = load_file(os.path.join(d, "model.safetensors"))
    tk = json.load(open(os.path.join(d, "tokenizer.json"), encoding="utf-8"))

    # --- токенизатор ---
    vocab_map = tk["model"]["vocab"]
    V = int(cfg["vocab_size"])
    vocab = [None] * V
    for t, i in vocab_map.items():
        if 0 <= i < V:
            vocab[i] = t
    special = {}
    for a in tk.get("added_tokens", []):
        i = int(a["id"])
        if 0 <= i < V:
            vocab[i] = a["content"]
            if a.get("special"):
                special[a["content"]] = i
    assert all(v is not None for v in vocab), "vocab gaps"
    merges = [" ".join(m) if isinstance(m, list) else m for m in tk["model"]["merges"]]

    # --- тензоры: имена графа модели (Mur state_dict) ---
    tensors = []

    def add(name, arr):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if args.dtype == "f16":
            blob = a.astype(np.float16).tobytes()
            dt = "f16"
            shape = list(a.shape)
            row_size = None
        elif args.dtype == "bf16":
            u = a.view(np.uint32)
            u = u + 0x7FFF + ((u >> 16) & 1)
            blob = (u >> 16).astype(np.uint16).tobytes()
            dt = "bf16"
            shape = list(a.shape)
            row_size = None
        elif args.dtype == "f32":
            blob = a.tobytes()
            dt = "f32"
            shape = list(a.shape)
            row_size = None
        elif a.ndim == 2 and a.size >= 32 * 64 and a.size % 32 == 0:  # q8 только для крупных матриц
            q, s = quantize_q8(a)
            blob = q.tobytes() + s.tobytes()
            dt = "q8_0"
            shape = list(a.shape)
            row_size = (a.size // 32) * (32 + 2) // max(1, a.shape[0]) if a.ndim == 2 else None
        else:  # мелкие/1D тензоры (нормы, биасы, скейлы) — f16
            blob = a.astype(np.float16).tobytes()
            dt = "f16"
            shape = list(a.shape)
            row_size = None
        tensors.append({"name": name, "dtype": dt, "shape": shape, "dtype_size": 2 if dt in ("f16", "bf16") else (4 if dt == "f32" else 1), "blob": blob})

    # tied embeddings: lm_head не храним, если tied
    if "model.embed_tokens.weight" in sd:
        add("model.embed_tokens.weight", sd["model.embed_tokens.weight"])
    elif "lm_head.weight" in sd:
        add("model.embed_tokens.weight", sd["lm_head.weight"])
    add("model.norm.weight", sd["model.norm.weight"])
    for k in ("model.ngram_ple.table.weight", "model.ngram_ple.proj.weight"):
        if k in sd:
            add(k, sd[k])
    L = int(cfg["num_hidden_layers"])
    for i in range(L):
        p = f"model.layers.{i}."
        for suf in ("attn_norm.weight", "ffn_norm.weight", "attn.q_proj.weight", "attn.k_proj.weight",
                    "attn.v_proj.weight", "attn.o_proj.weight", "attn.q_norm.weight", "attn.k_norm.weight",
                    "attn.gate_proj.weight", "attn.gate_proj.bias", "attn.conv.weight", "attn.conv.bias",
                    "ffn.w1.weight", "ffn.w3.weight", "ffn.w2.weight"):
            if p + suf in sd:
                add(p + suf, sd[p + suf])
        if p + "ffn.gate.weight" in sd:
            add(p + "ffn.gate.weight", sd[p + "ffn.gate.weight"])
            E = int(cfg.get("moe_num_experts", 0))
            for e in range(E):
                for w in ("w1", "w3", "w2"):
                    k = p + f"ffn.experts.{e}.{w}.weight"
                    if k in sd: add(k, sd[k])
            if int(cfg.get("moe_shared_intermediate_size", 0) or 0) > 0:
                for w in ("w1", "w3", "w2"):
                    k = p + f"ffn.shared.{w}.weight"
                    if k in sd: add(k, sd[k])
        bs = sd.get(p + "block_scale")
        add(p + "block_scale", np.array([float(bs.reshape(-1)[0]) if bs is not None else 1.0], dtype=np.float32))

    # --- сборка ---
    dtype_size = {"f16": 2, "bf16": 2, "f32": 4, "q8_0": 1}
    directory = []
    data = bytearray()
    for t in tensors:
        while len(data) % ALIGN:
            data.append(0)
        off = len(data)
        data += t["blob"]
        nbytes = len(t["blob"])
        e = {"name": t["name"], "dtype": t["dtype"], "shape": t["shape"], "offset": off, "nbytes": nbytes}
        if t["dtype"] == "q8_0":
            e["block"] = 32
        directory.append(e)

    header = {
        "format": "murpack", "version": 1, "arch": "mur",
        "name": args.name or os.path.basename(d.rstrip("/")),
        "config": cfg,
        "tokenizer": {"type": "byte_bpe", "vocab": vocab, "merges": merges,
                      "bos": 1, "eos": 2, "pad": 0, "special_tokens": special},
        "tensors": directory,
    }
    hb = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with open(args.out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(hb)))
        f.write(hb)
        while f.tell() % ALIGN:
            f.write(b"\0")
        f.write(data)
    print("wrote %s: %.1f MB, tensors %d, tokens %d, merges %d, dtype %s" % (
        args.out, os.path.getsize(args.out) / 1e6, len(tensors), V, len(merges), args.dtype))


if __name__ == "__main__":
    main()
