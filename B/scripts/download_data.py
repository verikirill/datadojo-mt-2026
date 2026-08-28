import os
from datasets import load_dataset
import pandas as pd

def main():
    os.makedirs("data", exist_ok=True)
    
    print("Downloading parallel corpus...")
    ds_parallel = load_dataset("Nart/parallel_ab-ru")
    df_parallel = pd.DataFrame(ds_parallel["train"])
    df_parallel.to_csv("data/parallel.csv", index=False, encoding="utf-8")
    print(f"Saved parallel corpus: {len(df_parallel)} rows")
    
    print("Downloading monolingual corpus...")
    ds_mono = load_dataset("Nart/monolingual_ab")
    df_mono = pd.DataFrame(ds_mono["train"])
    df_mono.to_csv("data/mono.csv", index=False, encoding="utf-8")
    print(f"Saved monolingual corpus: {len(df_mono)} rows")

if __name__ == "__main__":
    main()
