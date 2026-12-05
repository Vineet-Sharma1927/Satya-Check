# Satya-Check: Cross-Lingual NLI & Multimodal Architecture for Vernacular Disinformation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20fp16-EE4C2C.svg)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-XLM--RoBERTa-FFD21E.svg)](https://huggingface.co/xlm-roberta-base)
[![Dataset](https://img.shields.io/badge/Dataset-Meta%20XNLI%20(392k)-green.svg)](https://huggingface.co/datasets/facebook/xnli)

**Satya-Check** is an empirically validated, FEVER-aligned fact-verification pipeline designed to detect deceptive **Romanized Hinglish** claims and out-of-context media forwards circulating on encrypted Indian messaging platforms (such as WhatsApp).

Built at the **Cluster Innovation Centre (CIC), University of Delhi**, this project replaces brittle cosine-similarity heuristics and noisy synthetic code-mixed training with a **decoupled verification architecture** that separates runtime script normalization from formal three-class Natural Language Inference (NLI).

---

## The Problem

Automated fact-checking systems trained on clean English news corpora fail in the Indian messaging ecosystem for three core reasons:

1. **Entity-Inversion Hoaxes Break Similarity Models:** Earlier baselines using bag-of-words or embedding cosine similarity cannot distinguish logical direction. A fabricated forward (*"The Prime Minister fell off the bridge"*) shares almost identical vocabulary with a real report (*"The Prime Minister inaugurated the bridge"*), causing similarity models to falsely approve misinformation.
2. **Subword Token Fragmentation on Romanized Hinglish:** Everyday Indian forwards use unstandardized Romanized Hindi mixed with English loanwords (e.g., *"PM Modi ne aaj Mumbai mein naye bridge ka udghatan kiya"*). Feeding raw Romanized Indic text into multilingual transformers shatters words into low-information character fragments inside SentencePiece tokenizers.
3. **Rule-Based Transliteration Corrupts Named Entities & Loanwords:** Deterministic transliteration libraries (such as ITRANS) treat uppercase Latin letters as Sanskrit diacritics and map English loanwords letter-by-letter—turning *"PM Modi"* into gibberish and flipping true claims into high-confidence false contradictions.

---

## System Architecture

Rather than polluting model weights with machine-generated synthetic Hinglish training data, **Satya-Check** decouples script normalization from logical reasoning across three modular stages:

```text
[WhatsApp Hinglish Claim] ──▶ Stage 1: Neural Script-Normalization Bridge (Roman ──▶ Devanagari)
                                            │
                                            ▼
[Verified News Premise]   ──▶ Stage 2: Cross-Lingual NLI Engine (Fine-Tuned xlm-roberta-base)
 (English or Hindi)                         │
                                            ├──▶ 3-Class Softmax Verdict (Entailment / Neutral / Contradiction)
                                            │
[Attached Forward Image]  ──▶ Stage 3: Bidirectional Multimodal Cross-Attention (CLIP ViT-B/32 + XLM-R) [Phase 2]
```

* **Stage 1 — Runtime Neural Script-Normalization Bridge:** Converts incoming Romanized Hinglish into clean phonetic Devanagari at inference time (`google-transliteration-api`, with offline **AI4Bharat IndicXlit** migration scheduled for Phase 2), preserving proper nouns and English loanwords.
* **Stage 2 — Cross-Lingual NLI Reasoning Engine:** Fine-tuned `xlm-roberta-base` (278M parameters) on Meta's complete **392,702-row Hindi XNLI** `translate-train` corpus to classify `(Premise, Claim)` pairs into `Entailment (0)`, `Neutral (1)`, or `Contradiction (2)`.
* **Stage 3 — Multimodal Cross-Attention Blueprint (Phase 2):** Exposes 768-dimensional contextual token states $T$ and 3-class NLI logits from Stage 2 to fuse with **CLIP ViT-B/32** visual patch embeddings $V$ via bidirectional scaled dot-product cross-attention for out-of-context image-caption detection.

---

## Empirical Results & Benchmarks

### 1. Full-Scale Training Convergence (`xlm-roberta-base`)
Early 25,000-row pilot runs underfit severely (validation loss stalled at `0.85`). Scaling to the full **392,702-row** Hindi XNLI training split on an NVIDIA Tesla T4 GPU (`fp16`, Arrow memory-mapped datasets) achieved smooth convergence. Training was halted at Epoch 3 (`load_best_model_at_end=True`) to prevent overfitting as the generalization gap widened.

| Epoch | Training Loss (392,702 rows) | Validation Loss (2,490 rows) | Generalization Gap ($\Delta$) |
| :---: | :---: | :---: | :---: |
| **1** | `0.717050` | `0.737044` | `0.019994` |
| **2** | `0.648827` | `0.708264` | `0.059437` |
| **3 (Best)** | **`0.574076`** | **`0.690367`** | **`0.116291`** |

---

### 2. Zero-Drop Cross-Lingual Verification (`HI -> HI` vs. `EN -> HI`)
In Indian newsrooms, authoritative wire reports are often published in **English** while viral forwards circulate in **Hindi/Hinglish**. We evaluated our Hindi-tuned weights on **5,010 unseen, professionally human-translated Meta XNLI test pairs** (1,670 per class) in both monolingual (`HI -> HI`) and zero-shot cross-lingual (`EN -> HI`) modes without retraining on English pairs.

| Evaluation Metric ($N = 5{,}010$) | Monolingual (`HI -> HI`) | Cross-Lingual (`EN -> HI`) | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | **72.20%** | **72.18%** | `-0.02%` |
| **Macro F1-Score** | **0.7210** | **0.7209** | `-0.0001` |
| **Entailment Recall (True Claims)** | 62.75% | **68.44%** | **`+5.69%`** |
| **Contradiction Recall (Fake Claims)** | **79.88%** | **79.34%** | `-0.54%` |
| **Contradiction F1-Score** | 0.7582 | 0.7505 | `-0.0077` |

**Key Takeaway:** Fine-tuning exclusively on Hindi preserves XLM-R's shared cross-lingual space with virtually zero degradation (`-0.02%`). Cross-lingual pairing actually **boosted Entailment Recall by +5.69%** by preventing shallow Hindi surface word-matching shortcuts, while catching **~79.3%–79.9%** of contradictions.

---

### 3. Script-Normalization Ablation (Rule-Based ITRANS vs. Neural Bridge)
Tested against the verified English premise: *"The Prime Minister inaugurated the new bridge in Mumbai today."*

| Hinglish Input & Condition | Normalization Method | Generated Devanagari Output | Verdict & Softmax Confidence | Status |
| :--- | :--- | :--- | :--- | :---: |
| **True Claim (Raw Case)**<br>`PM Modi ne aaj Mumbai mein naye bridge ka udghatan kiya.` | Rule-Based ITRANS | `Pं ंओदि ने आज् ंउम्बै मेइन् नये ब्रिद्गे क उद्घतन् किय।` | **NEUTRAL** (`34.39%`) | Fail |
| **True Claim (Lowercased)**<br>`Prime Minister ne aaj Mumbai mein naye bridge ka udghatan kiya.` | Rule-Based ITRANS | `प्रिमे मिनिस्तेर् ने आज् मुम्बै मेइन् नये ब्रिद्गे क उद्घतन् किय।` | **CONTRADICTION** (`74.69%`) | Fail |
| **True Claim (Proposed)**<br>`Prime Minister ne aaj Mumbai mein naye bridge ka udghatan kiya.` | **Neural Bridge** | `प्राइम मिनिस्टर ने आज मुंबई में नए ब्रिज का उद्घाटन किया.` | **ENTAILMENT (`80.58%`)** | **Pass** |
| **True Claim (Ceiling)**<br>*(Direct Devanagari)* | Gold Devanagari | `प्रधानमंत्री ने आज मुंबई में नए ब्रिज का उद्घाटन किया।` | **ENTAILMENT (`97.99%`)** | Pass |
| **Entity-Inversion Hoax**<br>`Prime Minister bridge par gir gaye aaj Mumbai mein.` | **Neural Bridge** | `प्राइम मिनिस्टर ब्रिज पर गिर गए आज मुंबई में.` | **CONTRADICTION (`85.04%`)** | **Pass** |

**Key Takeaway:** Switching from rule-based ITRANS to neural transliteration jumped true-claim Entailment confidence by **+68.37 percentage points** (`12.21% -> 80.58%`) while holding **85.04% Contradiction** on entity-inversion hoaxes.

---

### 4. Diagnostic Error Analysis & Corpus Auditing
* **Lexical Substitution Bias on Loanwords:** In monolingual Hindi (`HI -> HI`), swapping the native word `पुल` for its exact English loanword `ब्रिज` in two otherwise identical sentences triggered a **90.20% false Contradiction**. Pairing that exact same `ब्रिज` claim with an **English premise** flipped the verdict cleanly to **97.99% Entailment**.
* **External Fact-Check Corpus Audit:** Auditing a public 1,000-row PolitiFact/Deutsche Welle dataset exposed **zero-class imbalance (1,000 False / 0 True)** and **verbatim-claim leakage** (~100-word debunking essays repeating the fake claim word-for-word in sentence 1, triggering 398 false Entailments). The dataset was excluded and used to define a strict 4-column, 50/50 balanced, 1–2 sentence premise schema (`hinglish_benchmark.csv`) for Phase 2.

---

## Tech Stack & Hyperparameters

* **Core ML:** Python 3.10+, PyTorch (CUDA), Hugging Face `transformers`, `datasets` (Apache Arrow), `accelerate`, `scikit-learn`
* **Transliteration:** `google-transliteration-api` (neural), `indic-transliteration` (ITRANS ablation baseline)
* **Hardware:** Google Colab NVIDIA Tesla T4 GPU (15 GB VRAM, ~3 hrs training) & AMD Ryzen 7 (local diagnostics)
* **Locked Hyperparameters:** `xlm-roberta-base` | Optimizer: `AdamW` (`lr=2e-5`, `weight_decay=0.01`) | Batch Size: `32` | `max_length=128` | Mixed Precision: `fp16=True` | Epochs: `3`

---

## Quickstart (Inference Example)

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from google.transliteration import transliterate_text

# 1. Load fine-tuned Satya-Check NLI weights
model_path = "./satya_nli_final_weights"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

# 2. Stage 1: Normalize Romanized Hinglish claim to Devanagari
premise_en = "The Prime Minister inaugurated the new bridge in Mumbai today."
hinglish_claim = "Prime Minister ne aaj Mumbai mein naye bridge ka udghatan kiya."
devanagari_claim = transliterate_text(hinglish_claim, lang_code="hi")

# 3. Stage 2: Cross-Lingual NLI Inference (EN -> HI)
inputs = tokenizer(premise_en, devanagari_claim, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    probs = torch.softmax(model(**inputs).logits, dim=-1)[0]

labels = ["Entailment (True)", "Neutral (Unverified)", "Contradiction (Fake)"]
for label, score in zip(labels, probs):
    print(f"{label}: {score.item() * 100:.2f}%")
```

---

## Roadmap (Phase 2 / Semester VIII)

- [ ] **Balanced Indian Hinglish Benchmark:** Curate 100+ verified Indian fact-checks (50% True / 50% False) from Alt News, BOOM Live, and PIB Fact Check using our leakage-free schema.
- [ ] **Offline Neural Transliteration:** Migrate Stage 1 from `google-transliteration-api` to a locally hosted, Dockerized **AI4Bharat IndicXlit** model to eliminate API rate limits and latency.
- [ ] **Live Evidence Retrieval:** Integrate a Stage 1 retriever querying trusted Indian news wires with concise 1–2 sentence premise summarization.
- [ ] **Multimodal Cross-Attention Training:** Train and benchmark the **CLIP ViT-B/32 + XLM-RoBERTa** bidirectional cross-attention fusion layer for out-of-context image-caption detection and deploy an interactive web/WhatsApp-bot prototype.

---

## Team & Attribution

Developed as a B.Tech. (Information Technology & Mathematical Innovations) Capstone Project at the **Cluster Innovation Centre (CIC), University of Delhi** under the supervision of **Dr. Anjani Kumar**.

* **Vineet Sharma** — Cross-Lingual NLI Backbone Training (`xlm-roberta-base`), 5,010-Row Monolingual & Cross-Lingual Benchmarking, and Lexical Substitution Bias Analysis.
* **Harsh Parashar** — Hinglish Script-Normalization Ablation (ITRANS vs. Neural Bridge) and Multimodal Cross-Attention Architecture Design.
* **Jatin Sheoran** — Fact-Checker Outreach, 52-Source Literature Audit, Corpus Quality Auditing (IFND & PolitiFact/DW), and Benchmark Schema Design.