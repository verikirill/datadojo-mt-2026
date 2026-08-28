"""Честный пере-сплит train/val без утечки исходных строк.

Группируем по нормализованной русской строке: все пары с одним ru идут целиком
либо в train, либо в val. Пишем в *_clean.json, оригиналы не трогаем.
"""
import json
import random
from collections import defaultdict

random.seed(42)
VAL_FRAC = 0.03


def norm(s):
    return " ".join(str(s).strip().lower().split())


def main():
    tr = json.load(open("data/train.json", encoding="utf-8"))
    va = json.load(open("data/val.json", encoding="utf-8"))
    allp = tr + va

    seen, pairs = set(), []
    for x in allp:
        k = (norm(x["ru"]), norm(x["ab"]))
        if k in seen:
            continue
        seen.add(k)
        pairs.append({"ru": x["ru"], "ab": x["ab"]})

    groups = defaultdict(list)
    for p in pairs:
        groups[norm(p["ru"])].append(p)
    keys = list(groups)
    random.shuffle(keys)

    n_val_target = int(len(pairs) * VAL_FRAC)
    val, train = [], []
    for k in keys:
        (val if len(val) < n_val_target else train).extend(groups[k])

    tr_ru = {norm(x["ru"]) for x in train}
    leak = sum(1 for x in val if norm(x["ru"]) in tr_ru)

    json.dump(train, open("data/train_clean.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(val, open("data/val_clean.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"uniq pairs: {len(pairs)}")
    print(f"train_clean: {len(train)}  val_clean: {len(val)}")
    print(f"val->train src leak after split: {leak} (must be 0)")


if __name__ == "__main__":
    main()
