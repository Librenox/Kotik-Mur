# Kotik Mur — архитектура и модели

Открытая русскоязычная серия компактных LLM **Kotik Mur** от **Librenox** и собственный формат **`.mur` (MurPack)**.

- ⚙️ Движок инференса: [Librenox/yingmao](https://github.com/Librenox/yingmao)
- 📱 Приложение Android: [Librenox/kotik-mur](https://github.com/Librenox/kotik-mur)

## Модели

| Модель | Параметров | Контекст | Архитектура | SFT | Вес q8 `.mur` |
|---|---|---|---|---|---|
| **Mur-150M** | 155,8 млн | 1024 | GLA + GQA, RMSNorm, RoPE θ=1e6, QK-norm, SwiGLU, n-gram PLE | v3, свои данные | ~169 МБ |
| **Mur-1B** | 1,03 млрд (с MTP 1,09 млрд) | 1024 (механически до 131k через chunked prefill) | GLA + GQA (18 слоёв, hidden 2048, 24/8 голов), SwiGLU, n-gram PLE, MTP | v5: 52 381 диалог своих данных, val_loss 0,1767 | 1,16 ГБ |

Mur-1B: претрейн 36 621 шаг (≈0,3 млрд токенов), SFT v5 на собственной базе (личность, безопасность, быт, школа, математика, wiki-триггеры/RAG) — **датасеты не публикуются**.

## Формат .mur (MurPack v1)

```
0x00  8    magic "MURPACK1"
0x08  u32  header_len (LE)
0x0C  ...  JSON header (utf-8)
data       тензоры, каждый выровнен на 64 байта
```

Заголовок JSON: `format`, `version`, `arch`, `name`, `config` (MurConfig), `tokenizer` (byte-BPE, vocab/merges, special tokens), `tensors` (name, dtype, shape, offset, nbytes).
Типы тензоров: `q8_0` (блок 32: 32×int8 + f16 scale), `q4_0`, `f16`, `bf16`, `f32`.
Конвертер: `scripts/export_ckpt_to_murpack.py` — из `ckpt_latest.pt` (обучающий чекпоинт) или `safetensors` в `.mur` (`--dtype q8|f16|f32`), с MTP-головой.

```bash
python3 scripts/export_ckpt_to_murpack.py ckpt_latest.pt \
  --model-dir /path/to/mur_1b_model -o mur-1b.mur --dtype q8
```

## Код

- `model/mur.py`, `model/config.py` — архитектура Mur (PyTorch, pure PyTorch для AMD ROCm/CPU/CUDA).
- `configs/mur_150m.json`, `configs/mur_1b.json` — конфиги.
- `scripts/` — экспорт в `.mur`.
- `benchmarks/` — результаты бенчмарков Mur-150M.

## Веса

- **Mur-1B SFT v5 (q8 `.mur`)**: https://www.kaggle.com/datasets/mrkashak/mur-1b-sft-v5-q8-mur
- **Mur-1B SFT v5 safetensors**: https://www.kaggle.com/datasets/mrkashak/mur-1b-sft-v5
- Hugging Face: скоро.

## Лицензия

Код — **MIT** (см. `LICENSE`).
Модели Mur: **бесплатная коммерция до 500 000 ₽/мес**, роялти 1/2/3/4% свыше лимита, обязательная маркировка «на основе Kotik Mur».

## Участие ИИ

Проект разрабатывается командой **Librenox** при участии ИИ-ассистента **Котик** (OpenCode / DeepSeek): архитектура, код, документация, тесты и обучение.
