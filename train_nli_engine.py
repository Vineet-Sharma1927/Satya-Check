import pandas as pd
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from datasets import Dataset
from sklearn.model_selection import train_test_split

print("[*] Initializing the Satya-Check Reasoning Engine (NLI)...")

# 1. Load the XNLI Data
df = pd.read_parquet("indic_xnli_hindi_train.parquet")

# Map labels to integers for PyTorch: 
# entailment (0) -> Verified True
# neutral (1)    -> Insufficient Evidence
# contradiction (2) -> Fake / Debunked
label_mapping = {"entailment": 0, "neutral": 1, "contradiction": 2}
df["label"] = df["label_text"].map(label_mapping)

# Drop any malformed rows
df = df.dropna(subset=["premise", "hypothesis", "label"])

# --- CAPSTONE TIP ---
# To train locally without crashing your laptop, we sample 15,000 balanced rows. 
# For your final thesis submission, run this on Colab with the full dataset!
df_sample = df.sample(n=15000, random_state=42)

train_df, val_df = train_test_split(df_sample, test_size=0.1, stratify=df_sample["label"], random_state=42)

print(f"[*] Training on {len(train_df)} pairs | Validating on {len(val_df)} pairs.")

# Convert back to Hugging Face Dataset format
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

# 2. Load the Cross-Lingual Transformer (XLM-R)
# XLM-RoBERTa is strictly better than MiniLM for Indic code-mixing
MODEL_NAME = "xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    # The tokenizer natively concatenates the Premise and Hypothesis with a [SEP] token
    return tokenizer(
        examples["premise"], 
        examples["hypothesis"], 
        truncation=True, 
        padding="max_length", 
        max_length=128
    )

print("[*] Tokenizing dataset (This takes a minute)...")
tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)

# 3. Initialize the Model with 3 Classification Heads
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

# 4. Define Training Parameters
training_args = TrainingArguments(
    output_dir="./satya_nli_engine",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    load_best_model_at_end=True,
    logging_steps=100,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
)

# 5. Start Fine-Tuning
print("[*] Starting Model Fine-Tuning...")
trainer.train()

# 6. Save the Custom Model
print("[✓] Training Complete! Saving model to local disk...")
trainer.save_model("./satya_nli_final")
tokenizer.save_pretrained("./satya_nli_final")
print("[✓] Engine successfully saved to './satya_nli_final'. Ready for inference!")
