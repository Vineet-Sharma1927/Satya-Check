import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import pandas as pd
from datasets import load_dataset

print("[*] Downloading IFND (Indian Fake News Dataset) Benchmark...")

try:
    # We explicitly tell it to ONLY load the clean English/Hindi JSONs
    # This bypasses the Arrow Invalid crash caused by the corrupted Telugu files
    clean_files = {
        "train": ["False_claims.json", "True_Claims.json"]
    }
    
    ifnd = load_dataset("Blue7Bird/Preethi_dataset", data_files=clean_files, split="train")
    df_ifnd = ifnd.to_pandas()
    
    print(f"\n[✓] Successfully loaded {len(df_ifnd)} verified Indian claims!")
    print(f"Columns available: {df_ifnd.columns.tolist()}")
    
    # Save to your project folder
    output_parquet = "indian_fake_news_corpus.parquet"
    output_csv = "indian_fake_news_sample.csv"
    
    df_ifnd.to_parquet(output_parquet, index=False)
    df_ifnd.head(1000).to_csv(output_csv, index=False, encoding="utf-8")
    
    print(f"[✓] Saved to {output_parquet} and {output_csv}.")
    print("\nSample Claim Preview:")
    print(df_ifnd.head(3))

except Exception as e:
    print(f"[!] Error loading IFND corpus: {e}")