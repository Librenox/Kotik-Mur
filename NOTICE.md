# Kotik Mur — NOTICE

This file lists third-party software and data used to build Kotik Mur, with their licenses.
Kotik Mur weights, code and tokenizer are original work of the Kotik project (see `LICENSE-MODELS.md`),
**not** derived from any third-party model; no third-party model weights were used.

Copyright (c) 2026 Медведев (Librenox) (проект Kotik Mur; Российская Федерация, г. Магадан).
Контакт: librenox@gmail.com; Telegram: @Kotik_LN.

Машиночитаемый манифест корпуса (источники, файлы, объёмы токенов и документов, дата сбора):
[`corpus_manifest.json`](corpus_manifest.json).

## 1. Software (tools; not part of the model weights)

| Component | License | Use |
|---|---|---|
| Python 3.12 | PSF-2.0 | runtime |
| PyTorch | BSD-3-Clause | training / inference |
| Hugging Face `tokenizers` | Apache-2.0 | BPE tokenizer training (tokenizer trained from scratch on our corpus) |
| Hugging Face `transformers` | Apache-2.0 | training/inference utilities (no third-party model code or weights) |
| `safetensors` | Apache-2.0 | weight serialization |
| `numpy` | BSD-3-Clause | data pipeline |
| `pyarrow` | Apache-2.0 | reading FineWeb-2 parquet shards |
| Yingmao (Librenox) | MIT | inference engine (`Librenox/Yingmao`) |
| ROCm / HIP | MIT | AMD GPU compute |

When distributing binaries or bundled applications that include the above, include their
license texts and copyright notices.

## 2. Training data (actually used)

Объёмы и даты сбора приведены по состоянию на 19.12.2026 (см. `corpus_manifest.json`).

| Source | Version / date | License (official text) | Volume | Attribution / obligations |
|---|---|---|---|---|
| Russian Wikipedia dump (`ru.wikipedia.org`) | дамп ruwiki, загружен 19.12.2026 | CC BY-SA 4.0 — https://creativecommons.org/licenses/by-sa/4.0/ (частично GFDL) | ~1.50B tokens | attribution: Wikipedia contributors; ссылка на лицензию; указать изменения (очистка/фильтрация) |
| Russian Wikisource / Wikiquote (`ru.wikisource.org`) | дамп ruwikisource, загружен 19.12.2026 | CC BY-SA 4.0 / Public Domain — https://creativecommons.org/licenses/by-sa/4.0/ | ~1.04B tokens | attribution where CC BY-SA applies; public-domain texts unrestricted |
| Simple English Wikipedia | дамп simplewiki, загружен 19.12.2026 | CC BY-SA 4.0 — https://creativecommons.org/licenses/by-sa/4.0/ | ~0.05B tokens | attribution: Simple English Wikipedia contributors; ссылка на лицензию |
| FineWeb-2 `rus_Cyrl` (HuggingFaceFW) | `rus_Cyrl` split, загружен 19.12.2026 | ODC-BY 1.0 — https://opendatacommons.org/licenses/by/1-0/ | ~5.94B tokens | attribution: «FineWeb-2, Hugging Face»; ссылка на ODC-BY 1.0; указать изменения (dedup/фильтрация); **см. оговорку ниже** |

**Оговорка по FineWeb-2 / ODC-BY 1.0.** Лицензия ODC-BY 1.0 распространяется на права в отношении
базы данных FineWeb-2 и не заменяет лицензии и правовые основания использования отдельных
материалов, включённых в эту базу. Лицензиат обязан учитывать применимые права третьих лиц
на отдельные материалы, включённые в базу данных.

Наш токенизатор обучен на ~0.5B символов из ruwiki, ruwikisource, FineWeb-2 и SimpleWiki
(лицензии указаны выше).

## 3. Planned sources (NOT used yet)

| Source | License | Status |
|---|---|---|
| FineWeb-Edu / FineMath | ODC-BY 1.0 | planned (+~7B to reach 22B) |
| Code (GitHub) | per-repository licenses | planned; exclude GPL/AGPL/no-license repositories; record in manifest |

## 4. Prior art (ideas only; implementations are our own)

Transformer (Vaswani et al., 2017), RMSNorm (Zhang & Sennrich, 2019), RoPE (Su et al., 2021),
GQA (Ainslie et al., 2023), SwiGLU (Shazeer, 2020), MoE (Shazeer, 2017; DeepSeekMoE, 2024),
Longformer sliding window (Beltagy et al., 2020), Gated Linear Attention / Gated DeltaNet-family
linear attention (Yang et al., 2024), Mamba (Gu & Dao, 2023), NSA/DSA sparse attention ideas
(DeepSeek, 2024-2025), Hyper-Connections (Zhu et al., 2024), byte-level BPE (Sennrich et al., 2016;
Radford et al., 2019), hashed n-gram feature tables (our own design, cf. open n-gram embedding work).
Algorithms and ideas are not copyrightable; no third-party source code was copied.

## 5. Separation from the LFM-derived branch

Older model artifacts of the project (Kotik v1.1, v2, v3, v4) are derived from LFM3-1.7B under
the **LFM Open License v1.0** (Liquid AI). They are stored separately (`models/kotik-v*` in the
kotik-v2 workspace) and are **not** part of Kotik Mur, its training pipeline, or its weights.
