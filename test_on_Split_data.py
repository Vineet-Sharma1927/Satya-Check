import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm

model_path = "./satya_nli_final_weights"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[*] Running formal evaluation on: {device.upper()}")

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()

# Load the official unseen Hindi XNLI test split (5,010 rows)
test_data = load_dataset("facebook/xnli", "hi", split="test")
premises = test_data["premise"]
hypotheses = test_data["hypothesis"]
true_labels = test_data["label"]

batch_size = 64 if device == "cuda" else 16
preds = []

for i in tqdm(range(0, len(premises), batch_size)):
    batch_p = premises[i : i + batch_size]
    batch_h = hypotheses[i : i + batch_size]
    inputs = tokenizer(
        batch_p, batch_h,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        preds.extend(torch.argmax(logits, dim=1).cpu().tolist())

target_names = ["Entailment (0)", "Neutral (1)", "Contradiction (2)"]
print(f"\nOverall Test Accuracy: {accuracy_score(true_labels, preds):.4f}\n")
print(classification_report(true_labels, preds, target_names=target_names, digits=4))
print("Confusion Matrix (Rows=True, Cols=Pred):")
print(confusion_matrix(true_labels, preds))