import ast
import pandas as pd

def main():
    df = pd.read_csv("data/parallel.csv")
    pairs = []
    for row in df["data"]:
        data_dict = ast.literal_eval(row)
        for item in data_dict["translation"]:
            pairs.append((item["ru"], item["ab"]))
    
    num_pairs = len(pairs)
    print(f"Total sentence pairs: {num_pairs}")
    
    total_ru_chars = 0
    total_ru_words = 0
    total_ab_chars = 0
    total_ab_words = 0
    
    for ru, ab in pairs:
        ru = str(ru)
        ab = str(ab)
        total_ru_chars += len(ru)
        total_ru_words += len(ru.split())
        total_ab_chars += len(ab)
        total_ab_words += len(ab.split())
        
    avg_ru_chars = total_ru_chars / num_pairs
    avg_ru_words = total_ru_words / num_pairs
    avg_ab_chars = total_ab_chars / num_pairs
    avg_ab_words = total_ab_words / num_pairs
    
    print(f"Average Russian characters: {avg_ru_chars:.2f}")
    print(f"Average Russian words: {avg_ru_words:.2f}")
    print(f"Average Abkhaz characters: {avg_ab_chars:.2f}")
    print(f"Average Abkhaz words: {avg_ab_words:.2f}")
    
    special_letters = ["ӷ", "ӡ", "қ", "ҟ", "ԥ", "ҭ", "ҷ", "ҽ", "ҿ", "џ", "ә", "ҳ", "ҵ"]
    letter_counts = {l: 0 for l in special_letters}
    
    for _, ab in pairs:
        ab_lower = str(ab).lower()
        for l in special_letters:
            letter_counts[l] += ab_lower.count(l)
            
    print("Abkhaz special letters counts:")
    for l, count in letter_counts.items():
        print(f"  Letter '{l}': {count}")

if __name__ == "__main__":
    main()
