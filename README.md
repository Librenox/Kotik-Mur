# Котик Мур (Kotik Mur) — архитектура и семейство моделей

Открытая русскоязычная **серия** компактных LLM **«Котик Мур»** от **Librenox** и собственный формат **`.mur` (MurPack)**.

- ⚙️ Движок инференса: [Librenox/Yingmao](https://github.com/Librenox/Yingmao)
- 📱 Приложение Android: [Librenox/Yingmao-Mobile](https://github.com/Librenox/Yingmao-Mobile)
- 💬 Telegram-канал: [t.me/Librenox](https://t.me/Librenox)
- 🧩 Патч для llama.cpp (архитектура `mur`) и GGUF-модели: [Librenox/Kotik-Mur-llama.cpp](https://github.com/Librenox/Kotik-Mur-llama.cpp)
- 💛 Поддержать проект: [dalink.to/librenox](https://dalink.to/librenox)


«Котик Мур» — **конфигурируемая архитектура** (размер задаётся конфигом в `model/config.py` / `configs/`, а не зашит в код). Сейчас обучены и опубликованы две модели: **Котик Мур-150M** и **Котик Мур-1B**; новые размеры появятся по мере обучения.

## Архитектура «Котик Мур» (Mur)

Гибридная decoder-only архитектура (все компоненты — в `model/mur.py`):

- **Внимание**: чередование **GLA** (линейное внимание с затуханием, постоянная память — большинство слоёв) и **GQA** полного внимания (каждый `full_attention_interval`-й слой). Такой гибрид позволяет обрабатывать длинный контекст без квадратичного роста KV-кэша; опубликованные модели обучены на **1024 токена**.
- **RoPE** θ=1e6, **QK-norm**, **RMSNorm**, **SwiGLU** FFN (архитектура также поддерживает MoE-FFN: `ffn_type="moe"`, но опубликованные модели — плотные).
- **n-gram PLE** (per-layer embeddings по n-граммам) — «память» частых фраз, размер зависит от класса модели.
- **MTP** (multi-token prediction головы) — опционально; у Котик Мур-1B есть (1 голова).
- Масштабируется по размерам: hidden size, число слоёв/голов, tied/untied эмбеддинги, PLE-пресеты (SMALL/MEDIUM/LARGE).

## Модели

| Модель | Параметров | Контекст | SFT | Вес q8 `.mur` |
|---|---|---|---|---|
| **Котик Мур-150M** | 155,8 млн | 1024 | v3, свои данные | ~169 МБ |
| **Котик Мур-1B** | 1,03 млрд (с MTP 1,09 млрд) | 1024 (обучена на 1024; chunked prefill механически обрабатывает длиннее, но качество >1024 не гарантируется) | v5: 52 381 диалог своих данных, val_loss 0,1767 | 1,16 ГБ |

Данные обучения:
- **Котик Мур-150M**: претрейн на **~3 млрд токенов** (3B, собственный русско-английский edu-микс, токенизатор 60/40 RU/EN) + SFT v3 на своих данных. Это **не 1 млрд токенов** — база обучена на 3B.
- **Котик Мур-1B**: претрейн на **~3 млрд токенов** edu-микса + SFT v5 (52 381 диалог: личность, безопасность, быт, школа, математика, wiki-триггеры/RAG) — **датасеты не публикуются**.


## Формат .mur (MurPack v1)

```
0x00  8    magic "MURPACK1"
0x08  u32  header_len (LE)
0x0C  ...  JSON header (utf-8)
data       тензоры, каждый выровнен на 64 байта
```

Заголовок JSON: `format`, `version`, `arch` (`mur`), `name`, `config` (MurConfig), `tokenizer` (byte-BPE, vocab/merges, special tokens), `tensors` (name, dtype, shape, offset, nbytes).
Типы тензоров: `q8_0` (блок 32: 32×int8 + f16 scale), `q4_0`, `f16`, `bf16`, `f32`.
Формат одинаков для моделей любого размера и конфигурации.

Конвертер: `scripts/export_ckpt_to_murpack.py` — из `ckpt_latest.pt` (обучающий чекпоинт) или `safetensors` в `.mur` (`--dtype q8|f16|f32`), с MTP-головой. Для обратной конвертации — `scripts/convert_mur_to_murpack.py`.

```bash
python3 scripts/export_ckpt_to_murpack.py ckpt_latest.pt \
  --model-dir /path/to/mur_model -o model.mur --dtype q8
```

## Код

- `model/mur.py`, `model/config.py` — архитектура Mur (PyTorch, pure PyTorch для AMD ROCm/CPU/CUDA) и конфигурация размеров.
- `configs/` — конфиги моделей (`mur_150m.json`, `mur_1b.json`).
- `scripts/` — экспорт/конвертация `.mur`.
- `benchmarks/` — результаты бенчмарков (Mur-150M, сравнение SFT-проходов Mur-1B).

## Тесты и бенчмарки

- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — сводные таблицы: семейство моделей, тест Mur-3M CPU vs GPU, требования к железу, условия обучения Mur-1B.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — схема архитектуры Mur (Mermaid) и описание компонентов.
- Графики (PNG 1600×700): [loss обучения](docs/assets/loss_curve.png), [скорость обучения](docs/assets/tok_s.png), [скорость генерации](docs/assets/speed.png), [скорость обучения по устройствам](docs/assets/train_speed.png).
- `benchmarks/mur1b_ep1_vs_ep2.md` — 13 заданий (личность, математика, факты с офлайн-Википедией, объяснения, перевод, отказ по несовершеннолетним) для SFT v5 epoch 1 vs epoch 2.
- `benchmarks/bench23_mur150m_sft.md`, `benchmarks/bench23_mur150m_final.md` — бенчмарк из 23 задач для Mur-150M.

Скрипты графиков (matplotlib → PNG 1600×700): `tools/plot_charts.py` (из JSONL-лога обучения) и `tools/plot_bench.py` (из `benchmarks/benchmarks.json`).

## Веса

- **Hugging Face**:
  - [Librenox/Kotik-Mur-1B](https://huggingface.co/Librenox/Kotik-Mur-1B) — `mur-1b-sft-v5-q8.mur` (1,16 ГБ) + конфиг/токенизатор/лицензия;
  - [Librenox/Kotik-Mur-150M](https://huggingface.co/Librenox/Kotik-Mur-150M) — `mur-150m-final-q8.mur` (162 МБ) + конфиг/токенизатор/лицензия.
- **Kaggle**:
  - Котик Мур-1B SFT v5 (q8 `.mur`): https://www.kaggle.com/datasets/mrkashak/mur-1b-sft-v5-q8-mur
  - Котик Мур-1B SFT v5 safetensors: https://www.kaggle.com/datasets/mrkashak/mur-1b-sft-v5

## Лицензия

- **Модели, веса, токенизатор, архитектура и код обучения в этом репозитории** — **Kotik Mur Model License K1**, см. [LICENSE-MODELS.md](LICENSE-MODELS.md) (корневой файл `LICENSE`). Самостоятельная лицензия, разработанная на основе структуры и отдельных положений Apache License 2.0 (не является Apache License 2.0 и не одобрена Apache Software Foundation). Можно всё: использовать, менять, дообучать, квантовать, распространять; коммерция до 500 000 ₽/мес — бесплатно, свыше — роялти 1/2/3/4% (минимум 5 000 ₽/мес); обязательна маркировка «на основе Kotik Mur», запрет выдавать за другой ИИ.
  - некоммерческое использование — бесплатно;
  - коммерция — бесплатно до **500 000 ₽/мес** выручки;
  - свыше порога — прогрессивная шкала **1% / 2% / 3% / 4%** (часть 0,5–1 млн / 1–5 млн / 5–20 млн / свыше 20 млн ₽ в месяц), минимум 5 000 ₽/мес;
  - производные (дообучение, дистилляция, квантование) — на тех же условиях;
  - обязательна маркировка **«на основе Kotik Mur»**, нельзя выдавать модель или производную за другой ИИ.
- Атрибуция данных и сторонних библиотек — [NOTICE.md](NOTICE.md); манифест корпуса — [corpus_manifest.json](corpus_manifest.json).
- Сторонние репозитории Librenox: движок [Yingmao](https://github.com/Librenox/Yingmao) и приложение [Yingmao-Mobile](https://github.com/Librenox/Yingmao-Mobile) — отдельные продукты со своими лицензиями (код MIT).

Вопросы лицензирования: librenox@gmail.com, librenox.com.

## Участие ИИ

Проект разрабатывается командой **Librenox** при участии ИИ-ассистента: архитектура, код, документация, тесты и обучение.

## Поддержать проект

Если вам понравился проект и он оказался полезным — поставьте ⭐ звёздочку этому репозиторию. Это помогает другим найти Librenox и мотивирует развивать проект дальше.
