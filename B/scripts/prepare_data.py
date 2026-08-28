import ast
import json
import random
import pandas as pd

def main():
    random.seed(42)
    df = pd.read_csv("data/parallel.csv")
    pairs = []
    seen = set()
    for row in df["data"]:
        data_dict = ast.literal_eval(row)
        for item in data_dict["translation"]:
            ru = str(item["ru"]).strip() if item["ru"] is not None else ""
            ab = str(item["ab"]).strip() if item["ab"] is not None else ""
            if not ru or not ab:
                continue
            if len(ru) < 2 or len(ab) < 2:
                continue
            if len(ru) > 1000 or len(ab) > 1000:
                continue
            pair_key = (ru, ab)
            if pair_key in seen:
                continue
            seen.add(pair_key)
            pairs.append({"ru": ru, "ab": ab})
            
    print(f"Total cleaned pairs: {len(pairs)}")
    random.shuffle(pairs)
    
    split_idx = int(len(pairs) * 0.95)
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]
    
    with open("data/train.json", "w", encoding="utf-8") as f:
        json.dump(train_pairs, f, ensure_ascii=False, indent=2)
        
    with open("data/val.json", "w", encoding="utf-8") as f:
        json.dump(val_pairs, f, ensure_ascii=False, indent=2)
        
    print(f"Saved {len(train_pairs)} train pairs to data/train.json")
    print(f"Saved {len(val_pairs)} val pairs to data/val.json")

if __name__ == "__main__":
    main()
