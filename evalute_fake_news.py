import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm

# 1. Load and inspect label balance
df = pd.read_csv("./indian_fake_news_sample.csv")  # Update filename
df = df.dropna(subset=["claim", "justification", "label"]).copy()

print("Dataset Shape:", df.shape)
print("Label Distribution:\n", df["label"].value_counts(), "\n")

# Standardize boolean/string labels -> 1 (True/Entailment), 0 (False/Contradiction)
y_true = df["label"].astype(str).str.lower().map({"true": 1, "false": 0})
valid_mask = y_true.notna()
df = df[valid_mask].reset_index(drop=True)
y_true = y_true[valid_mask].astype(int).tolist()

# 2. Load your Hindi-trained NLI model
model_path = "./satya_nli_final_weights"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[*] Running Zero-Shot Cross-Lingual Eval on: {device.upper()}")

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()

premises = df["justification"].astype(str).tolist()
hypotheses = df["claim"].astype(str).tolist()

batch_size = 32 if device == "cuda" else 8
binary_preds = []
raw_3class_preds = []

for i in tqdm(range(0, len(premises), batch_size)):
    inputs = tokenizer(
        premises[i : i + batch_size],
        hypotheses[i : i + batch_size],
        return_tensors="pt",
        truncation="only_first",
        padding=True,
        max_length=256
    ).to(device)
    
    with torch.no_grad():
        logits = model(**inputs).logits  # [Entailment (0), Neutral (1), Contradiction (2)]
        raw_3class_preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
        # Compare Entailment (idx 0) vs Contradiction (idx 2) for binary True/False
        entail_vs_contra = (logits[:, 0] > logits[:, 2]).int().cpu().tolist()
        binary_preds.extend(entail_vs_contra)

print("\nRaw 3-Class Predictions (0=Entail, 1=Neutral, 2=Contradict):")
print(pd.Series(raw_3class_preds).value_counts().sort_index())

print(f"\nBinary Fact-Check Accuracy: {accuracy_score(y_true, binary_preds):.4f}\n")
print(classification_report(y_true, binary_preds, target_names=["False (Contradiction)", "True (Entailment)"], digits=4))
print("Confusion Matrix (Rows=True, Cols=Pred):")
print(confusion_matrix(y_true, binary_preds))