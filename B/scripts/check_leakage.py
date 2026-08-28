"""Проверка утечки между train.json и val.json (честность BLEU).

Считаем пересечения по: исходным строкам (ru), целевым (ab) и полным парам.
Большое пересечение src/pair => val-BLEU завышен.
"""
import json


def norm(s):
    return " ".join(str(s).strip().lower().split())


def main():
    tr = json.load(open("data/train.json", encoding="utf-8"))
    va = json.load(open("data/val.json", encoding="utf-8"))

    tr_ru = {norm(x["ru"]) for x in tr}
    tr_ab = {norm(x["ab"]) for x in tr}
    tr_pair = {(norm(x["ru"]), norm(x["ab"])) for x in tr}

    va_ru = [norm(x["ru"]) for x in va]
    va_ab = [norm(x["ab"]) for x in va]
    va_pair = [(norm(x["ru"]), norm(x["ab"])) for x in va]

    n = len(va)
    leak_ru = sum(1 for s in va_ru if s in tr_ru)
    leak_ab = sum(1 for s in va_ab if s in tr_ab)
    leak_pair = sum(1 for p in va_pair if p in tr_pair)

    print(f"train={len(tr)}  val={n}")
    print(f"val src (ru) встречается в train:  {leak_ru}/{n}  ({100*leak_ru/n:.1f}%)")
    print(f"val tgt (ab) встречается в train:  {leak_ab}/{n}  ({100*leak_ab/n:.1f}%)")
    print(f"val ПАРА (ru,ab) есть в train:     {leak_pair}/{n}  ({100*leak_pair/n:.1f}%)")
    # дубли внутри val
    print(f"уникальных ru в val: {len(set(va_ru))}/{n}; уникальных ab: {len(set(va_ab))}/{n}")


if __name__ == "__main__":
    main()
