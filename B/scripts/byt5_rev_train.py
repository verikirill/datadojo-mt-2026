"""ByT5-base ab->ru ОБРАТНАЯ модель для back-translation.

Зачем: байтовый токенайзер читает абхазский ВХОД без потерь (NLLB терял ~28 букв
в <unk> -> плохой BT). Обучаем на параллельном корпусе, развернув пары (src=ab, tgt=ru).
Потом этой моделью переводим моноабхазский (data/abkhaz_mono.txt) -> синтетический
ru -> back-translation корпус для дообучения форвард-модели ru->ab.

Под RTX 5060 Ti 16GB (Blackwell sm_120, torch cu13x): bs8 + accum2 + grad_ckpt + bf16.
Рецепт (как у друга на ByT5): adafactor, lr 5e-4 fixed, max_len 256, bucket sampler.

Запуск:
    uv run python byt5_rev_train.py --epochs 2 --batch_size 8 --accum 2
Мониторинг (в ДРУГОМ терминале):
    Get-Content B\train_byt5_rev.log -Wait -Tail 15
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


def load_pairs(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # ожидаем список {"ru":..., "ab":...}; разворот ab->ru делаем здесь
    return [(d["ab"], d["ru"]) for d in data if d.get("ab") and d.get("ru")]


class PairDS(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i]


class BucketSampler(Sampler):
    """Группирует похожие по длине -> меньше padding (друг: +50% скорости).
    Сортируем по длине src, режем на батчи, порядок батчей перемешиваем."""

    def __init__(self, lengths, batch_size, shuffle=True, seed=0):
        self.lengths = lengths
        self.bs = batch_size
        self.shuffle = shuffle
        self.epoch = 0
        self.seed = seed

    def __iter__(self):
        idx = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        # лёгкий шум в сортировке, чтобы батчи не были идентичны эпоха-в-эпоху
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
    """Top-level (не замыкание) — иначе не пиклится для DataLoader-воркеров на Windows/spawn."""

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
    """Сохраняет модель+токенайзер+meta.json (эпоха/батч/loss/bleu) в path."""
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def log_event(out_dir, meta):
    """Дописывает строку метрик в общий training_log.jsonl + печатает."""
    with open(os.path.join(out_dir, "training_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"[ckpt] {json.dumps(meta, ensure_ascii=False)}", flush=True)


@torch.no_grad()
def evaluate(model, tok, val_pairs, device, max_len, limit):
    if sacrebleu is None:
        return -1.0
    model.eval()
    sub = val_pairs[:limit]
    hyps, refs = [], []
    for i in tqdm(range(0, len(sub), 16), desc="eval", leave=False):
        chunk = sub[i:i + 16]
        src = [c[0] for c in chunk]
        enc = tok(src, max_length=max_len, truncation=True, padding=True, return_tensors="pt").to(device)
        out = model.generate(**enc, max_new_tokens=max_len, num_beams=1)
        hyps += tok.batch_decode(out, skip_special_tokens=True)
        refs += [c[1] for c in chunk]
    model.train()
    return sacrebleu.corpus_bleu(hyps, [refs]).score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="google/byt5-base")
    ap.add_argument("--train", default="data/train_byt5.json")
    ap.add_argument("--val", default="data/val_clean.json")
    ap.add_argument("--out", default="weights_byt5_rev")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max_len", type=int, default=320)  # данные: 256 режет 17%, 320 — 11% (как у друга)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="вкл. gradient checkpointing (медленнее ~22%, но мало VRAM). По умолчанию OFF: bs8 пик 12.9ГБ влезает в 16ГБ.")
    ap.add_argument("--eval_limit", type=int, default=600)
    ap.add_argument("--save_steps", type=int, default=4000, help="промежуточный save в {out}/last")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)

    print(f"[load] tokenizer/model: {args.base}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False  # обязателен при grad checkpointing
    print(f"[cfg] grad_ckpt={args.grad_ckpt} bs={args.batch_size} accum={args.accum} "
          f"(eff_batch={args.batch_size*args.accum})", flush=True)
    model.to(device)

    print(f"[load] train={args.train} val={args.val}", flush=True)
    train_pairs = load_pairs(args.train)
    val_pairs = load_pairs(args.val)
    print(f"[data] train={len(train_pairs)} val={len(val_pairs)} (ab->ru)", flush=True)

    ds = PairDS(train_pairs)
    lengths = [len(p[0]) for p in train_pairs]  # длина src (байты ~ символы*coef)
    sampler = BucketSampler(lengths, args.batch_size, shuffle=True, seed=args.seed)
    collate = Collator(tok, args.max_len)
    dl = DataLoader(
        ds, batch_sampler=sampler, collate_fn=collate,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    opt = Adafactor(
        model.parameters(), lr=args.lr,
        scale_parameter=False, relative_step=False, warmup_init=False,
    )

    best_bleu = -1.0
    global_step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        opt.zero_grad()
        running = 0.0
        seen = 0
        bar = tqdm(dl, desc=f"epoch {epoch+1}/{args.epochs}")
        last_loss = 0.0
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
                # промежуточное сохранение -> можно прервать в любой момент без потери
                if args.save_steps and global_step % args.save_steps == 0:
                    meta = {"kind": "intermediate", "epoch": epoch + 1,
                            "batch_step": step + 1, "global_step": global_step,
                            "loss": round(last_loss, 4), "val_bleu": None,
                            "minutes": round((time.time() - t0) / 60, 1)}
                    save_ckpt(model, tok, os.path.join(args.out, "last"), meta)
                    log_event(args.out, meta)
            sps = seen / max(time.time() - t0, 1e-9)
            bar.set_postfix(loss=f"{last_loss:.4f}", sps=f"{sps:.0f}")

        # === чекпоинт КАЖДОЙ эпохи: epochN/ + meta (эпоха, батч, loss, BLEU) ===
        avg_loss = running / max(seen, 1)
        bleu = evaluate(model, tok, val_pairs, device, args.max_len, args.eval_limit)
        mins = (time.time() - t0) / 60
        meta = {"kind": "epoch", "epoch": epoch + 1, "batch_step": step + 1,
                "global_step": global_step, "loss": round(last_loss, 4),
                "avg_loss": round(avg_loss, 4), "val_bleu": round(bleu, 3),
                "minutes": round(mins, 1)}
        save_ckpt(model, tok, os.path.join(args.out, f"epoch{epoch+1}"), meta)
        log_event(args.out, meta)
        print(f"=== epoch {epoch+1} done avg_loss={avg_loss:.4f} "
              f"val_BLEU(ab->ru)={bleu:.3f} ({mins:.1f} min) ===", flush=True)
        if bleu > best_bleu:
            best_bleu = bleu
            bmeta = dict(meta, kind="best")
            save_ckpt(model, tok, os.path.join(args.out, "best"), bmeta)
            log_event(args.out, bmeta)
            print(f"[best] -> best/ (BLEU {bleu:.3f})", flush=True)

    print(f"DONE best_val_BLEU={best_bleu:.3f} total={(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
