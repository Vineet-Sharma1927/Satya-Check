import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import pandas as pd
from datasets import load_dataset

print("[*] Downloading Official XNLI Hindi Premise-Hypothesis Corpus...")

try:
    # 'facebook/xnli' is the official, pre-converted Parquet version
    # 'hi' loads the clean Hindi translation split directly
    dataset = load_dataset("facebook/xnli", "hi", split="train")
    df = dataset.to_pandas()

    print(f"\n[✓] Successfully downloaded {len(df)} premise-hypothesis pairs!")
    print(f"Columns: {df.columns.tolist()}")

    # Mapping labels to human-readable strings:
    # 0 -> entailment (True / Verified)
    # 1 -> neutral (Unverified / Insufficient evidence)
    # 2 -> contradiction (Fake / Debunked)
    label_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
    df["label_text"] = df["label"].map(label_map)

    print("\nSample Data:")
    print(df[["premise", "hypothesis", "label_text"]].head(3))

    # Save clean dataset
    df.to_parquet("indic_xnli_hindi_train.parquet", index=False)
    df.head(1000).to_csv("indic_xnli_hindi_sample.csv", index=False, encoding="utf-8")
    
    print("\n[✓] Saved to indic_xnli_hindi_train.parquet (Full) and sample CSV.")

except Exception as e:
    print(f"[!] Error: {e}")