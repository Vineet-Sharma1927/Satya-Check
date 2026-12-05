import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print("[*] Loading Pre-Trained Cross-Lingual NLI Engine...")

model_name = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# Model ke actual internal labels extract karo
id2label = model.config.id2label
print(f"[*] Verified Model Label Mapping: {id2label}")

def verify_claim(premise, hypothesis):
    print(f"\n{'-'*55}")
    print(f"Evidence (Premise): {premise}")
    print(f"Claim (Hypothesis): {hypothesis}")
    
    inputs = tokenizer(
        premise, 
        hypothesis, 
        return_tensors="pt", 
        truncation=True, 
        padding=True, 
        max_length=128
    )
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=1).squeeze().tolist()
        
    predicted_class_id = torch.argmax(logits, dim=1).item()
    predicted_label = id2label[predicted_class_id]
    
    # Clean output formatting
    print(f"\n>> Actual Predicted Class: {predicted_label.upper()}")
    for idx, prob in enumerate(probabilities):
        print(f"   - {id2label[idx]}: {prob * 100:.2f}%")
    print(f"{'-'*55}")

# Test Case 1: Matching Fact (Entailment hona chahiye)
verify_claim(
    premise="The Prime Minister inaugurated the new bridge in Mumbai today.",
    hypothesis="Prime Minister inaugurated the bridge in Mumbai today."
)

# Test Case 2: Direct Contradiction in English
verify_claim(
    premise="The Prime Minister inaugurated the new bridge in Mumbai today.",
    hypothesis="The Prime Minister fell on the bridge in Mumbai today."
)

# Test Case 3: Vernacular Devanagari Hindi (Jo Satya-Check ka base format hai)
verify_claim(
    premise="The Prime Minister inaugurated the new bridge in Mumbai today.",
    hypothesis="प्रधानमंत्री आज मुंबई में पुल पर गिर गए।"
)

# Test Case 4: Romanized Hinglish
verify_claim(
    premise="The Prime Minister inaugurated the new bridge in Mumbai today.",
    hypothesis="Prime Minister bridge par gir gaye aaj Mumbai mein."
)