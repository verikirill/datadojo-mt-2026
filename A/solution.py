"""A: en->ru, ЧЕМПИОН 27.6 (ЛБ). gemma-4-E2B (fp16) + промпт terms.
Стек, как в проверяющей: transformers 5.5.0 + accelerate, Yandex pytorch base.
Веса грузятся ТОЛЬКО из ./weights (офлайн). На выходе — только output.json.
"""
import json, os, pickle, time
import torch
from transformers import AutoProcessor, AutoModelForCausalLM

MODEL_DIR = "./weights"
TIME_BUDGET_S = 40 * 60  # лимит 45 мин, держим запас на запись/останов
# промпт-чемпион (terms): BLEU выигрывает точность терминов/имён/чисел
SYSTEM_PROMPT = (
    "You are an expert English-to-Russian translator. Translate accurately, "
    "preserving terminology, named entities and numbers exactly as in the source. "
    "Return ONLY the Russian translation, no remarks. Preserve paragraphs."
)


def main():
    start = time.time()
    rows = pickle.load(open("input.pickle", "rb"))
    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    res = {}

    def flush():  # инкрементальная запись: частичный результат всегда сохранён
        out = [{"rid": r["rid"], "translation": res.get(r["rid"], r["src"])} for r in rows]
        json.dump(out, open("output.json", "w", encoding="utf-8"), ensure_ascii=False, indent=4)

    for row in rows:
        if time.time() - start > TIME_BUDGET_S:
            break
        text = proc.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": row["src"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inp = proc(text=text, return_tensors="pt").to(model.device)
        il = inp["input_ids"].shape[-1]
        try:
            with torch.no_grad():
                o = model.generate(
                    **inp, max_new_tokens=1024, num_beams=4, do_sample=False,
                    repetition_penalty=1.1, early_stopping=True,
                )
            tr = proc.parse_response(
                proc.decode(o[0][il:], skip_special_tokens=False)
            )["content"].strip() or row["src"]
        except Exception:
            tr = row["src"]
        res[row["rid"]] = tr
        inp.to("cpu")
        flush()
    flush()
    print("done", time.time() - start)


if __name__ == "__main__":
    main()
