# Датасеты проекта

Все данные публичные, с HuggingFace Hub (автор — Nart).

| Файл | Источник / происхождение | Объём | Описание |
|------|--------------------------|-------|----------|
| `parallel.csv` | HF `Nart/parallel_ab-ru` | 2 строки → 205 663 пары | Сырой параллельный корпус ru↔ab. Каждая строка — вложенный список переводов (`data` → `translation` → `{ru, ab}`). |
| `mono.csv` | HF `Nart/monolingual_ab` | 1 470 480 строк | Моноязычный абхазский. Использован для back-translation (генерация синтетических ru→ab пар). |
| `train_clean.json` | результат предобработки | 198 893 пары | Обучающая выборка после дедупа и честного группового сплита (без утечки источников). |
| `val_clean.json` | результат предобработки | 6 151 пара | Held-out валидация, `val→train src leak = 0`. |

## Как воспроизвести с нуля

```powershell
$env:PYTHONUTF8="1"
# 1. Скачать сырые датасеты с HF (нужен интернет)
uv run --with datasets --with pandas python download_data.py      # -> data/parallel.csv, data/mono.csv
# 2. Развернуть + почистить + сплит 95/5
uv run --with pandas python prepare_data.py                        # -> data/train.json, data/val.json
# 3. Честный пере-сплит без утечки источников (seed=42, val=3%)
uv run python clean_resplit.py                                     # -> data/train_clean.json, data/val_clean.json
# 4. (опц.) проверка утечки
uv run python check_leakage.py
```

## Замечания
- `parallel.csv` физически содержит всего 2 CSV-строки, потому что датасет хранит
  весь корпус как два вложенных JSON-списка (train/test). Разворачивает их
  `prepare_data.py` через `ast.literal_eval`.
- Промежуточные `train.json`/`val.json` (случайный сплит 95/5) в пакет не включены
  как избыточные — итоговое обучение шло на `*_clean.json`.
- Синтетический BT-корпус (336k→928k) не приложен: он генерируется обратной
  моделью из `mono.csv` (см. `backtranslate_byt5.py`) и весит много; при наличии
  весов обратной модели воспроизводится одной командой.
</content>
