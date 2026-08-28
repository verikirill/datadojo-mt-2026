"""Back-translation для ByT5: моноабхазский -> синтетический русский.

Берём обученную ОБРАТНУЮ ByT5 ab->ru (weights_byt5_rev/best), переводим строки
моноабхазского (data/abkhaz_mono.txt) -> ru. Получаем пары (синт_ru, реал_ab) —
это и есть BT-корпус для дообучения ФОРВАРД-модели ru->ab (target=реальный абхазский).

Запуск:
    uv run python backtranslate_byt5.py --limit 200000 --beam 1
Мониторинг (другой терминал):
    Get-Content B\bt_byt5.log -Wait -Tail 15
"""
import argparse
import json
import os
import time

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights_byt5_rev/best")
    ap.add_argument("--mono", default="data/abkhaz_mono.txt")
    ap.add_argument("--out", default="data/bt_synth.json")
    ap.add_argument("--limit", type=int, default=0, help="0 = весь файл")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--beam", type=int, default=1, help="BT обычно greedy/beam1 — быстрее")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--min_chars", type=int, default=8)
    args = ap.parse_args()

    device = "cuda"
    print(f"[load] {args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device).eval()

    with open(args.mono, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if len(ln.strip()) >= args.min_chars]
    # дедуп с сохранением порядка
    seen = set()
    mono = []
    for ln in lines:
        if ln not in seen:
            seen.add(ln)
            mono.append(ln)
    if args.limit:
        mono = mono[:args.limit]
    print(f"[data] mono unique={len(mono)} (beam={args.beam})", flush=True)

    # сортировка по длине -> меньше padding; вернём исходный порядок не нужен (пары независимы)
    mono.sort(key=len)

    pairs = []
    t0 = time.time()
    for i in tqdm(range(0, len(mono), args.batch_size), desc="back-translate"):
        chunk = mono[i:i + args.batch_size]
        enc = tok(chunk, max_length=args.max_len, truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**enc, max_new_tokens=args.max_len, num_beams=args.beam)
        ru = tok.batch_decode(out, skip_special_tokens=True)
        for ab_src, ru_hyp in zip(chunk, ru):
            ru_hyp = ru_hyp.strip()
            if len(ru_hyp) >= args.min_chars:
                # форвард ru->ab: ru = синтетика (вход), ab = реальный (таргет)
                pairs.append({"ru": ru_hyp, "ab": ab_src})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False)
    print(f"DONE bt_pairs={len(pairs)} -> {args.out} ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
