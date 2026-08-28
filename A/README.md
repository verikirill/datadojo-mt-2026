# Задача A — англ→рус (перевод абзацев), метрика BLEU

**ЧЕМПИОН: 27.6 ЛБ** (топ-1 = 28.44). Модель `google/gemma-4-E2B-it` (fp16) +
промпт «terms». Задача **закрыта** — подробности и все эксперименты в
`../PROGRESS.md`.

## Финальный сабмит
`submission_A_27.6.zip` — плоский zip (Dockerfile + solution.py + weights/),
готов к загрузке в проверяющую систему. Это решение дало 27.6.

## Файлы
| Файл | Роль |
|---|---|
| `solution.py` | **Чемпион-инференс** (gemma + промпт terms, beam4, time-guard 40 мин). Только `output.json` на выходе. |
| `Dockerfile` | Образ как в проверяющей: Yandex pytorch base + `transformers==5.5.0` + accelerate. |
| `download_weights.py` | Скачивает gemma-4-E2B-it в `weights/` (запускать ОДИН раз перед сборкой; на сервере интернета нет). |
| `pack.sh` | Сборка плоского `submission.zip` (Dockerfile + solution.py + weights/). |
| `evaluate.py` | BLEU через sacrebleu на локальной валидации. |
| `experiments.md` | Локальный лог экспериментов A (сводка — в `../PROGRESS.md`). |
| `tz.md` | ТЗ соревнования. |
| `example-input.pickle` / `example-output.json` | Пример формата вход/выход. |
| `input.pickle` / `val_ground_truth.json` | Локальные данные для прогона/оценки. |
| `submission_A_27.6.zip` | Финальный сабмит (27.6). |

## Воспроизведение с нуля
```bash
python download_weights.py     # -> weights/ (нужен интернет, ~10 ГБ)
bash pack.sh                   # -> submission.zip (плоский)
# загрузить submission.zip в проверяющую систему
```

## Ключевые выводы (полностью в ../PROGRESS.md)
- BLEU выигрывает **точность дорогих токенов** (термины/имена/числа), а не регистр
  и не пословность → промпт «terms» (27.6) > baseline (27.2) > literal/natural.
- **Размер модели решает**, но потолок 20 ГБ образа: gemma-4-E2B (~5B fp16) влезает,
  7-9B fp16 — нет, а квант на L4 рискован.
- 💀 Тупики: YandexGPT-8B-GGUF (llama-cpp) = **0.1**, GemmaX2-2B = 22.5, T-lite-FP8 = 11.9.
  **llama-cpp/GGUF у нас непроверяем (Blackwell) → не использовать для сабмита.**
