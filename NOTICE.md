# Kotik Mur — NOTICE

This file lists third-party software and data used to build Kotik Mur, with their licenses.
Kotik Mur weights, code and tokenizer are original work of the Kotik project (see `LICENSE*`),
**not** derived from LFM3, Qwen, Llama, Mistral or any other third-party model.

Copyright (c) 2026 Медведев (Librenox) (проект Kotik; Российская Федерация, г. Магадан).
Контакт: librenox@gmail.com; Telegram: @Kotik_LN.

## 1. Software (tools; not part of the model weights)

| Component | License | Use |
|---|---|---|
| Python 3.12 | PSF-2.0 | runtime |
| PyTorch 2.9 (ROCm build) | BSD-3-Clause | training / inference |
| Hugging Face `tokenizers` | Apache-2.0 | BPE tokenizer training (tokenizer itself is trained from scratch on our corpus) |
| Hugging Face `transformers` | Apache-2.0 | training/inference utilities (no third-party model code or weights) |
| `safetensors` | Apache-2.0 | weight serialization |
| `numpy` | BSD-3-Clause | data pipeline |
| `pyarrow` | Apache-2.0 | reading FineWeb-2 parquet shards |
| `llama.cpp` | MIT | GGUF conversion and inference (`llama-server`, Vulkan/ROCm) — planned |
| ROCm / HIP | MIT | AMD GPU compute |
| Vulkan (Khronos) | Apache-2.0-style | portable AMD GPU backend — planned |

When distributing binaries or bundled applications that include the above, include their
license texts and copyright notices.

## 2. Training data

Current corpus manifest: `A:\corpus_big\manifest.json` (kept in sync with this notice).

| Source | License | Volume (as of 19.12.2026) | Attribution / obligations |
|---|---|---|---|
| Russian Wikipedia dump (`ru.wikipedia.org`) | CC BY-SA 4.0 (parts GFDL) | ~1.50B tokens | attribution: Wikipedia contributors, link to CC BY-SA 4.0, indicate modifications (cleaning/filtering) |
| Russian Wikisource/Wikiquote dump (`ru.wikisource.org`) | CC BY-SA 4.0 / public domain | ~1.04B tokens | attribution where CC BY-SA applies; public-domain texts unrestricted |
| Simple English Wikipedia | CC BY-SA 4.0 | ~0.05B tokens | attribution: Simple English Wikipedia contributors, link to license |
| FineWeb-2 `rus_Cyrl` (HuggingFaceFW) | ODC-BY 1.0 | ~5.94B tokens (target 7B) | attribution: "FineWeb-2, Hugging Face", link to ODC-BY 1.0, indicate modifications (dedup/filtering) |
| FineWeb-Edu / FineMath / code (GitHub) | ODC-BY / per-repository | planned (+~7B to reach 22B) | attribution per source; exclude GPL/AGPL/no-license repositories from code mix; record in manifest |

Our tokenizer was trained on ~0.5B characters sampled from ruwiki, ruwikisource, FineWeb-2 and
SimpleWiki with the same licenses as above.

## 3. Prior art (ideas only; implementations are our own)

Transformer (Vaswani et al., 2017), RMSNorm (Zhang & Sennrich, 2019), RoPE (Su et al., 2021),
GQA (Ainslie et al., 2023), SwiGLU (Shazeer, 2020), MoE (Shazeer, 2017; DeepSeekMoE, 2024),
Longformer sliding window (Beltagy et al., 2020), Gated Linear Attention / Gated DeltaNet-family
linear attention (Yang et al., 2024), Mamba (Gu & Dao, 2023), NSA/DSA sparse attention ideas
(DeepSeek, 2024-2025), Hyper-Connections (Zhu et al., 2024), byte-level BPE (Sennrich et al., 2016;
Radford et al., 2019), hashed n-gram feature tables (our own design, cf. open n-gram embedding work).
Algorithms and ideas are not copyrightable; no third-party source code was copied.

## 4. Separation from the LFM-derived branch

Older model artifacts of the project (Kotik v1.1, v2, v3, v4) are derived from LFM3-1.7B under
the **LFM Open License v1.0** (Liquid AI). They are stored separately (`models/kotik-v*` in the
kotik-v2 workspace) and are **not** part of Mur, its training pipeline, or its weights.
