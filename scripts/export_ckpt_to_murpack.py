#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Экспорт обучающего чекпоинта Mur (ckpt_latest.pt) в MurPack (.mur, f16).

Использование:
  python3 export_ckpt_to_murpack.py /mnt/a/models/mur_1b_train/ckpt_latest.pt \
      --model-dir /mnt/a/models/mur_1b_dense -o mur-1b.mur [--dtype f16|f32]
Форматы: --dtype q8|f16|f32. q8 — блок 32: 32 int8 + f16-скейл (как q8_0), файл в ~4 раза меньше f32;
движок читает q8_0 напрямую без распаковки в f32.
MTP-параметры (mtp.*) экспортируются, если есть в чекпоинте (--no-mtp — не включать).
"""
import argparse, json, os, struct, sys
import numpy as np

MAGIC = b"MURPACK1"
ALIGN = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--model-dir", default="/mnt/a/models/mur_1b_dense")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--dtype", choices=["f16", "f32", "q8"], default="f16")
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-mtp", action="store_true")
    args = ap.parse_args()

    import torch
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    step = ck.get("step") if isinstance(ck, dict) else None
    print("ckpt step:", step, "tensors:", len(sd), flush=True)

    d = args.model_dir
    cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    tk = json.load(open(os.path.join(d, "tokenizer.json"), encoding="utf-8"))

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

    def get(name):
        t = sd.get(name)
        if t is None:
            return None
        if torch.is_tensor(t):
            return t.detach().to(torch.float32).cpu().numpy()
        return np.asarray(t, dtype=np.float32)

    tensors = []

    def add_q8(name, arr):
        a = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
        amax = np.abs(a).max(axis=1, keepdims=True)
        scale = (amax / 127.0).astype(np.float16)
        inv = np.where(scale.astype(np.float32) > 0, 1.0 / scale.astype(np.float32), 0.0)
        q = np.clip(np.rint(a * inv), -127, 127).astype(np.int8)
        blob = q.reshape(-1).tobytes() + scale.reshape(-1).tobytes()
        tensors.append({"name": name, "dtype": "q8_0", "shape": list(arr.shape), "blob": blob})

    def add(name, arr, allow_q8=True):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        # q8 только для крупных 2D-матриц (веса линейных слоёв); нормы/биасы/таблицы — f16/f32
        if args.dtype == "q8" and allow_q8 and a.ndim == 2 and a.size >= 32 * 64 and a.size % 32 == 0:
            add_q8(name, a)
            return
        if args.dtype == "f16" or (args.dtype == "q8" and a.dtype == np.float32 and a.size < 32 * 64):
            blob = a.astype(np.float16).tobytes()
            dt = "f16"
        else:
            blob = a.tobytes()
            dt = "f32"
        tensors.append({"name": name, "dtype": dt, "shape": list(a.shape), "blob": blob})

    emb = get("model.embed_tokens.weight")
    if emb is None:
        emb = get("lm_head.weight")
    add("model.embed_tokens.weight", emb)
    add("model.norm.weight", get("model.norm.weight"))
    for k in ("model.ngram_ple.table.weight", "model.ngram_ple.proj.weight"):
        if get(k) is not None:
            add(k, get(k))
    L = int(cfg["num_hidden_layers"])
    for i in range(L):
        p = f"model.layers.{i}."
        for suf in ("attn_norm.weight", "ffn_norm.weight", "attn.q_proj.weight", "attn.k_proj.weight",
                    "attn.v_proj.weight", "attn.o_proj.weight", "attn.q_norm.weight", "attn.k_norm.weight",
                    "attn.gate_proj.weight", "attn.gate_proj.bias", "attn.conv.weight", "attn.conv.bias",
                    "ffn.w1.weight", "ffn.w3.weight", "ffn.w2.weight"):
            a = get(p + suf)
            if a is not None:
                add(p + suf, a)
        if get(p + "ffn.gate.weight") is not None:
            add(p + "ffn.gate.weight", get(p + "ffn.gate.weight"))
            E = int(cfg.get("moe_num_experts", 0))
            for e in range(E):
                for w in ("w1", "w3", "w2"):
                    a = get(p + f"ffn.experts.{e}.{w}.weight")
                    if a is not None: add(p + f"ffn.experts.{e}.{w}.weight", a)
            if int(cfg.get("moe_shared_intermediate_size", 0) or 0) > 0:
                for w in ("w1", "w3", "w2"):
                    a = get(p + f"ffn.shared.{w}.weight")
                    if a is not None: add(p + f"ffn.shared.{w}.weight", a)
        bs = get(p + "block_scale")
        add(p + "block_scale", np.array([float(bs.reshape(-1)[0]) if bs is not None else 1.0], dtype=np.float32))

    # MTP-модули (черновик для спекулятивного декодирования): mtp.{d}.{...}
    num_mtp = int(cfg.get("num_mtp", 0) or 0)
    if not args.no_mtp and num_mtp > 0:
        mtp_added = 0
        for d in range(num_mtp):
            p = f"mtp.{d}."
            for suf in ("h_norm.weight", "e_norm.weight", "proj.weight", "attn_norm.weight",
                        "attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight",
                        "attn.o_proj.weight", "attn.gate_proj.weight", "attn.gate_proj.bias",
                        "attn.conv.weight", "attn.conv.bias", "attn.q_norm.weight", "attn.k_norm.weight",
                        "ffn_norm.weight", "ffn.w1.weight", "ffn.w3.weight", "ffn.w2.weight"):
                a = get(p + suf)
                if a is not None:
                    add(p + suf, a)
                    mtp_added += 1
            bs = get(p + "block_scale")
            add(p + "block_scale", np.array([float(bs.reshape(-1)[0]) if bs is not None else 1.0], dtype=np.float32))
        print("mtp modules:", num_mtp, "tensors:", mtp_added, flush=True)

    directory = []
    data = bytearray()
    for t in tensors:
        while len(data) % ALIGN:
            data.append(0)
        off = len(data)
        data += t["blob"]
        directory.append({"name": t["name"], "dtype": t["dtype"], "shape": t["shape"],
                          "offset": off, "nbytes": len(t["blob"])})

    header = {
        "format": "murpack", "version": 1, "arch": "mur",
        "name": args.name or os.path.basename(os.path.dirname(args.ckpt)),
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
    print("wrote %s: %.1f MB, tensors %d, tokens %d, merges %d, dtype %s, step %s" % (
        args.out, os.path.getsize(args.out) / 1e6, len(tensors), V, len(merges), args.dtype, step))


if __name__ == "__main__":
    main()
