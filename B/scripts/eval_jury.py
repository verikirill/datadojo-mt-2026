"""Jury-style eval (idea.md §5): sentence-BLEU mean, tokenize=13a, smooth=exp, NFC.
Прогоняет модель ru->ab на val_clean. + sanity copy-src (~5.2).

  uv run python eval_jury.py --model weights_full_all/best --limit 500
"""
import argparse, json, os, time, unicodedata
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch, sacrebleu
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def post(s):
    s = unicodedata.normalize("NFC", s).strip().strip('"\'`').strip()
    return " ".join(s.split())


def sbleu(hyps, refs):
    sc = [sacrebleu.sentence_bleu(post(h), [r], smooth_method="exp", tokenize="13a").score
          for h, r in zip(hyps, refs)]
    return sum(sc) / len(sc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--val", default="data/val_clean.json")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--num_beams", type=int, default=5)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    val = json.load(open(args.val, encoding="utf-8"))[: args.limit]
    rus = [unicodedata.normalize("NFC", x["ru"]) for x in val]
    refs = [x["ab"] for x in val]

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.src_lang = "rus_Cyrl"
    abk = tok.convert_tokens_to_ids("abk_Cyrl")
    dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype).to(dev).eval()

    hyps = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(rus), 16):
            b = rus[i:i+16]
            enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            g = model.generate(**enc, forced_bos_token_id=abk, num_beams=args.num_beams, max_new_tokens=128)
            hyps += tok.batch_decode(g, skip_special_tokens=True)

    score = sbleu(hyps, refs)
    copy_src = sbleu(rus, refs)  # sanity: копия русского как «перевод»
    print(f"MODEL={args.model}")
    print(f"jury sentence-BLEU = {score:.3f}  (n={len(val)}, beam={args.num_beams}, {time.time()-t0:.0f}s)")
    print(f"sanity copy-src BLEU = {copy_src:.3f} (ждём ~5)")
    for j in range(min(2, len(val))):
        print(f"  RU:  {rus[j][:90]}")
        print(f"  REF: {refs[j][:90]}")
        print(f"  GEN: {post(hyps[j])[:90]}")


if __name__ == "__main__":
    main()
