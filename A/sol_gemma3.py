import json
import os
import pickle
import time

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_DIR = "./weights"
DEADLINE = 40 * 60
INSTRUCTION = (
    "You are an expert English-to-Russian translator. Translate accurately, "
    "preserving terminology, named entities and numbers exactly as in the source. "
    "Return ONLY the Russian translation, no remarks. Preserve paragraphs."
)


def read_inputs():
    for name in ("input.pickle", "example-input.pickle"):
        if os.path.exists(name):
            with open(name, "rb") as f:
                return pickle.load(f)
    raise FileNotFoundError("input.pickle")


def main():
    started = time.time()
    rows = read_inputs()
    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, device_map="auto", torch_dtype=torch.bfloat16
    ).eval()

    done = {}

    def persist():
        out = [{"rid": r["rid"], "translation": done.get(r["rid"], r["src"])} for r in rows]
        with open("output.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=4)

    for row in rows:
        if time.time() - started > DEADLINE:
            break
        try:
            messages = [
                {"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
                {"role": "user", "content": [{"type": "text", "text": row["src"]}]},
            ]
            inputs = proc.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            ).to(model.device)
            cut = inputs["input_ids"].shape[-1]
            with torch.no_grad():
                gen = model.generate(
                    **inputs, max_new_tokens=1024, num_beams=1, do_sample=False,
                    repetition_penalty=1.1,
                )
            text = proc.decode(gen[0][cut:], skip_special_tokens=True).strip()
            done[row["rid"]] = text or row["src"]
        except Exception:
            done[row["rid"]] = row["src"]
        persist()

    persist()


if __name__ == "__main__":
    main()
