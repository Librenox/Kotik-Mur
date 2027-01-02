# Архитектура Котик Мур (Mur)

Mur — собственная гибридная decoder-only архитектура Librenox. Код: `model/mur.py`, конфигурация: `model/config.py`, примеры конфигов: `configs/mur_150m.json`, `configs/mur_1b.json`.

## Схема

```mermaid
flowchart TD
    A[input_ids<br/>B × T] --> B[embed_tokens<br/>× embedding_scale]
    B --> C[+ n-граммный PLE<br/>хешированные эмбеддинги 2–3-грамм]
    C --> D[Слой MurBlock × L]
    D --> E[RMSNorm]
    E --> F[LM head<br/>tied embeddings]
    E --> G[MTP-голова<br/>опционально, 1 голова у Mur-1B]
    F --> H[logits + CE<br/>chunked cross-entropy]
    G --> I[доп. CE на t+d+1<br/>coef 0.3]

    subgraph D2["MurBlock (повторяется L раз)"]
        S1[RMSNorm] --> S2{тип слоя}
        S2 -->|индекс % interval ≠ 3| GLA[LinearRecurrent<br/>Gated Linear Attention<br/>O(1) состояние]
        S2 -->|каждый 4-й слой| GQA[FullAttention<br/>GQA + RoPE θ=1e6 + QK-RMSNorm]
        GLA --> R1[+ residual<br/>× block_scale]
        GQA --> R1
        R1 --> S3[RMSNorm]
        S3 --> S4[SwiGLU FFN<br/>или MoE: top-k + общий эксперт]
        S4 --> R2[+ residual<br/>× block_scale]
    end
```

## Компоненты

| Компонент | Реализация | Детали |
|---|---|---|
| **GLA (LinearRecurrent)** | `LinearRecurrent` / `chunk_gla` | causal depthwise conv1d (k=4), GELU, per-head лог-затухание `g = -softplus(W_g x + b)`, состояние `S ∈ R^{H×D×D}` — O(1) по длине; внутри чанка — батчевое внимание, между чанками — рекуррентное состояние (в текущей версии — замкнутая формула без цикла по T) |
| **GQA (FullAttention)** | `FullAttention` | 4 слоя из 18 у Mur-1B, 24/8 голов (у 150M — 12/4), RoPE θ=1e6, QK-RMSNorm, `F.scaled_dot_product_attention` (когда доступен — FlashAttention для RDNA2) |
| **FFN** | `SwiGLU` | `intermediate_size` 6144 у 1B, 2048 у 150M; поддержка MoE (`ffn_type="moe"`) |
| **Нормализация** | `RMSNorm` | fused `F.rms_norm` в обучающей ветке |
| **n-граммный PLE** | `NgramPLE` | хешированные таблицы для 2–3-грамм, добавляются к эмбеддингам; пресеты SMALL/MEDIUM/LARGE |
| **MTP** | `MTPModule` | предсказывает токен `t+d+1` по скрытому состоянию и эмбеддингу; у Mur-1B 1 голова, коэффициент лосса 0.3 |
| **Блок** | `MurBlock` | pre-norm residual: `x + (attn(norm(x)) + ffn(norm(x+attn))) * block_scale` |

## Контекст и память

- Обученный контекст опубликованных моделей — **1024 токена**.
- GLA-слои имеют состояние O(1), поэтому длинный ввод не раздувает их память; у GQA-слоёв KV-кэш растёт линейно (~8 КБ/токен у Mur-1B при fp16).
- `chunked prefill` позволяет механически обработать ввод длиннее 1024 (до 16k+), но модель не обучалась на таких длинах — качество не гарантируется.
***REMOVED***

## Формат MurPack (`.mur`)

```
0x00  8    magic "MURPACK1"
0x08  u32  header_len (LE)
0x0C  ...  JSON header (utf-8): format, version, arch, name, config, tokenizer, tensors
data       тензоры, выровненные на 64 байта: q8_0, q4_0, f16, bf16, f32
```

Один файл содержит веса, конфиг и токенизатор. Конвертеры — `scripts/export_ckpt_to_murpack.py` (PyTorch → `.mur`), `scripts/convert_mur_to_murpack.py`.
