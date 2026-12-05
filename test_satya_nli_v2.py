import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from google.transliteration import transliterate_text

model_path = "./satya_nli_final_weights"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()
id2label = model.config.id2label

def verify_hinglish(premise, hinglish_claim):
    # Neural transliteration instead of broken ITRANS rules
    devanagari_claim = transliterate_text(hinglish_claim, lang_code="hi")
    
    inputs = tokenizer(premise, devanagari_claim, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        probs = torch.nn.functional.softmax(model(**inputs).logits, dim=1).squeeze().tolist()
    pred = id2label[probs.index(max(probs))]
    
    print(f"Original:     {hinglish_claim}")
    print(f"Neural Hindi: {devanagari_claim}")
    print(f">> Verdict:   {pred.upper()} | E: {probs[0]:.2%} | N: {probs[1]:.2%} | C: {probs[2]:.2%}\n")

premise = "The Prime Minister inaugurated the new bridge in Mumbai today."

verify_hinglish(premise, "Prime Minister ne aaj Mumbai mein naye bridge ka udghatan kiya.")
verify_hinglish(premise, "Prime Minister bridge par gir gaye aaj Mumbai mein.")