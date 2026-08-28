"""B inference: ru->ab, ByT5-base (байтовый токенайзер), fine-tune.
Веса грузятся ТОЛЬКО из ./weights (офлайн). На выходе — только output.json.
Батчи с сортировкой по длине, beam=5, fallback пер-предложение, формат {rid, translation}.
"""
import json
import os
import pickle
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_DIR = "./weights"
TIME_BUDGET_S = 27 * 60   # лимит B = 30 мин, держим запас
BEAM = 5
MAX_IN = 1024             # вход (байт-токены); тест короткий — почти не режет
MAX_NEW = 384             # выход
BATCH = 16


def main() -> None:
    start = time.time()
    input_file = "input.pickle"
    if not os.path.exists(input_file) and os.path.exists("example-input.pickle"):
        input_file = "example-input.pickle"
    with open(input_file, "rb") as f:
        rows = pickle.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to(device).eval()

    res = {}

    def flush():
        out = [{"rid": r["rid"], "translation": res.get(r["rid"], r["src"])} for r in rows]
        with open("output.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=4)

    # сортируем по длине -> меньше padding, эффективнее батчи
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["src"]))

    for bstart in range(0, len(order), BATCH):
        if time.time() - start > TIME_BUDGET_S:
            break
        idxs = order[bstart:bstart + BATCH]
        srcs = [rows[i]["src"] for i in idxs]
        try:
            enc = tok(srcs, return_tensors="pt", padding=True,
                      truncation=True, max_length=MAX_IN).to(device)
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=MAX_NEW, num_beams=BEAM)
            hyps = tok.batch_decode(o, skip_special_tokens=True)
            for i, h in zip(idxs, hyps):
                res[rows[i]["rid"]] = h.strip() or rows[i]["src"]
        except Exception:
            # fallback: по одному предложению, чтобы один сбой не убил батч
            for i in idxs:
                try:
                    e = tok([rows[i]["src"]], return_tensors="pt",
                            truncation=True, max_length=MAX_IN).to(device)
                    with torch.no_grad():
                        oo = model.generate(**e, max_new_tokens=MAX_NEW, num_beams=BEAM)
                    res[rows[i]["rid"]] = tok.decode(oo[0], skip_special_tokens=True).strip() or rows[i]["src"]
                except Exception:
                    res[rows[i]["rid"]] = rows[i]["src"]
        flush()  # инкрементально

    flush()
    print(f"done in {time.time()-start:.1f}s, {len(res)}/{len(rows)}")


if __name__ == "__main__":
    main()
