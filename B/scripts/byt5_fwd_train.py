"""ByT5-base ru->ab ФОРВАРД, warm-start от модели 16.55, дообучение на расширенных
928k (реал + back-translation). Кастомный loop (работает на Blackwell, в отличие от
HF-Trainer, который тут сегфолтит). Каждые save_steps -> нумерованный чекпоинт-кандидат
c{step}/ С посчитанным val BLEU (не вслепую) -> упаковываем в сабмиты.

Запуск (локально):
    uv run python byt5_fwd_train.py --base base_1655 \
        --train orkspace/data/train_clean_noleak.jsonl --val orkspace/data/val_short.jsonl
Мониторинг:
    Get-Content B\train_byt5_fwd.log -Wait -Tail 15
"""
import argparse
import json
import math
import os
import random
import time

import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.optimization import Adafactor

try:
    import sacrebleu
except ImportError:
    sacrebleu = None


def load_pairs(path, forward=True):
    rows = []
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    rows.append(json.loads(ln))
    else:
        with open(path, "r", encoding="utf-8") as f:
            rows = json.load(f)
    # forward: src=ru, tgt=ab ; reverse: src=ab, tgt=ru
    a, b = ("ru", "ab") if forward else ("ab", "ru")
    return [(d[a], d[b]) for d in rows if d.get(a) and d.get(b)]


class PairDS(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i]


class BucketSampler(Sampler):
    def __init__(self, lengths, batch_size, shuffle=True, seed=0):
        self.lengths = lengths
        self.bs = batch_size
        self.shuffle = shuffle
        self.epoch = 0
        self.seed = seed

    def __iter__(self):
        idx = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        rng.shuffle(idx)
        idx.sort(key=lambda i: self.lengths[i])
        batches = [idx[i:i + self.bs] for i in range(0, len(idx), self.bs)]
        if self.shuffle:
            rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self):
        return math.ceil(len(self.lengths) / self.bs)

    def set_epoch(self, e):
        self.epoch = e


class Collator:
    def __init__(self, tok, max_len):
        self.tok = tok
        self.max_len = max_len

    def __call__(self, batch):
        src = [b[0] for b in batch]
        tgt = [b[1] for b in batch]
        enc = self.tok(src, max_length=self.max_len, truncation=True, padding=True, return_tensors="pt")
        lab = self.tok(text_target=tgt, max_length=self.max_len, truncation=True, padding=True, return_tensors="pt")
        labels = lab["input_ids"]
        labels[labels == self.tok.pad_token_id] = -100
        enc["labels"] = labels
        return enc


def save_ckpt(model, tok, path, meta):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def log_event(out_dir, meta):
    with open(os.path.join(out_dir, "training_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"[ckpt] {json.dumps(meta, ensure_ascii=False)}", flush=True)


@torch.no_grad()
def evaluate(model, tok, val_pairs, device, max_len, limit, beam=1):
    if sacrebleu is None:
        return -1.0
    model.eval()
    sub = val_pairs[:limit]
    hyps, refs = [], []
    for i in tqdm(range(0, len(sub), 16), desc="eval", leave=False):
        chunk = sub[i:i + 16]
        enc = tok([c[0] for c in chunk], max_length=max_len, truncation=True,
                  padding=True, return_tensors="pt").to(device)
        out = model.generate(**enc, max_new_tokens=max_len, num_beams=beam)
        hyps += tok.batch_decode(out, skip_special_tokens=True)
        refs += [c[1] for c in chunk]
    model.train()
    return sacrebleu.corpus_bleu(hyps, [refs]).score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="base_1655", help="warm-start: папка весов 16.55 или google/byt5-base")
    ap.add_argument("--train", default="orkspace/data/train_clean_noleak.jsonl")
    ap.add_argument("--val", default="orkspace/data/val_short.jsonl")
    ap.add_argument("--out", default="weights_byt5_fwd")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max_len", type=int, default=256)  # 16.55 учили на 256 -> согласованно
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="ab->ru вместо ru->ab")
    ap.add_argument("--eval_limit", type=int, default=600)
    ap.add_argument("--save_steps", type=int, default=2500, help="нумерованный чекпоинт-кандидат + val")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    forward = not args.reverse
    direction = "ru->ab" if forward else "ab->ru"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    os.makedirs(os.path.join(args.out, "cand"), exist_ok=True)

    print(f"[load] base={args.base}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.to(device)

    train_pairs = load_pairs(args.train, forward)
    val_pairs = load_pairs(args.val, forward)
    print(f"[cfg] {direction} grad_ckpt={args.grad_ckpt} bs={args.batch_size} accum={args.accum} "
          f"eff={args.batch_size*args.accum} max_len={args.max_len}", flush=True)
    print(f"[data] train={len(train_pairs)} val={len(val_pairs)}", flush=True)

    ds = PairDS(train_pairs)
    lengths = [len(p[0]) for p in train_pairs]
    sampler = BucketSampler(lengths, args.batch_size, shuffle=True, seed=args.seed)
    dl = DataLoader(
        ds, batch_sampler=sampler, collate_fn=Collator(tok, args.max_len),
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    opt = Adafactor(model.parameters(), lr=args.lr, scale_parameter=False,
                    relative_step=False, warmup_init=False)

    best_bleu = -1.0
    global_step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        opt.zero_grad()
        running = 0.0
        seen = 0
        last_loss = 0.0
        bar = tqdm(dl, desc=f"epoch {epoch+1}/{args.epochs}")
        for step, batch in enumerate(bar):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / args.accum
            loss.backward()
            last_loss = out.loss.item()
            running += last_loss * batch["input_ids"].size(0)
            seen += batch["input_ids"].size(0)
            if (step + 1) % args.accum == 0:
                opt.step()
                opt.zero_grad()
                global_step += 1
                # нумерованный чекпоинт-кандидат + val BLEU (не вслепую)
                if args.save_steps and global_step % args.save_steps == 0:
                    bleu = evaluate(model, tok, val_pairs, device, args.max_len, args.eval_limit)
                    meta = {"kind": "cand", "epoch": epoch + 1, "global_step": global_step,
                            "loss": round(last_loss, 4), "val_bleu": round(bleu, 3),
                            "minutes": round((time.time() - t0) / 60, 1)}
                    save_ckpt(model, tok, os.path.join(args.out, "cand", f"step{global_step}"), meta)
                    log_event(args.out, meta)
                    if bleu > best_bleu:
                        best_bleu = bleu
                        save_ckpt(model, tok, os.path.join(args.out, "best"), dict(meta, kind="best"))
                        print(f"[best] step{global_step} BLEU {bleu:.3f}", flush=True)
            sps = seen / max(time.time() - t0, 1e-9)
            bar.set_postfix(loss=f"{last_loss:.4f}", sps=f"{sps:.0f}")

        avg_loss = running / max(seen, 1)
        bleu = evaluate(model, tok, val_pairs, device, args.max_len, args.eval_limit)
        meta = {"kind": "epoch", "epoch": epoch + 1, "global_step": global_step,
                "loss": round(last_loss, 4), "avg_loss": round(avg_loss, 4),
                "val_bleu": round(bleu, 3), "minutes": round((time.time() - t0) / 60, 1)}
        save_ckpt(model, tok, os.path.join(args.out, "cand", f"epoch{epoch+1}"), meta)
        log_event(args.out, meta)
        print(f"=== epoch {epoch+1} done avg_loss={avg_loss:.4f} val_BLEU({direction})={bleu:.3f} ===", flush=True)
        if bleu > best_bleu:
            best_bleu = bleu
            save_ckpt(model, tok, os.path.join(args.out, "best"), dict(meta, kind="best"))
            print(f"[best] -> best/ (BLEU {bleu:.3f})", flush=True)

    print(f"DONE best_val_BLEU={best_bleu:.3f} total={(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
