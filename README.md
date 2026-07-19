
## 🧠 Overview
The main challenges in predicting Arabic punctuation are the extreme length of formal texts and the severe sparsity of specific classes (like `!` and `؛`). 
To address this, my pipeline was built around fine-tuning an **XLM-RoBERTa-Large** backbone ([`MostafaMaroof/Naqta`](https://huggingface.co/MostafaMaroof/Naqta)), heavily penalizing the model for missing rare classes using a custom Focal Loss, and optimizing classification thresholds using Out-Of-Fold (OOF) predictions.

---

## 🛠️ Methodology

### 1. Data Preprocessing & Alignment
* **Overlapping Windows:** To bypass the 512-token limit without losing boundary context, I chunked the long texts into overlapping windows of max `280` words with a stride of `140` words. 
* **Robust Alignment:** Mapping the raw text to the gold (punctuated) text is tricky due to invisible Unicode characters. I used `difflib.SequenceMatcher` and applied a regex filter to strip Bidi invisible characters (e.g., `\u200b`, `\u200e`) before alignment, ensuring highly accurate token-to-label mapping.

### 2. Model Architecture
* **Backbone:** `MostafaMaroof/Naqta` (24-layer XLM-R Large architecture).
* **Custom Head:** I replaced the standard classification head with a custom sequential block: `Linear -> Tanh -> Dropout(0.2) -> Linear(NUM_LABELS)`. The `Tanh` activation and dropout helped regularize the representations and prevent overfitting on the dominant classes.

### 3. Training Strategy
This was the most critical part of the pipeline:
* **Layer-wise Learning Rate Decay (LLRD):** 
Applying a single learning rate to a 24-layer model often destroys the pre-trained linguistic weights in the lower layers. I implemented LLRD with a decay factor of `0.95`. The custom classification head received the highest LR (`1e-4`), scaling down progressively to the bottom embedding layers.
* **Tackling Class Imbalance (Focal Loss + Clipped Weights):**
Instead of standard Cross-Entropy, I used `BCEWithLogitsLoss` wrapped in a **Focal Loss** (`gamma=2.0`). To give the model an extra push on rare classes, I calculated dynamic positive weights based on inverse class frequencies, clipped them (min `1.0`, max `8.0`), and applied a square-root scaling to prevent gradient explosion.

### 4. Validation & Inference
* **Out-Of-Fold (OOF) Threshold Optimization:**
Using a static `0.5` threshold destroys the Macro-F1 score because rare classes rarely reach that confidence level. I saved the OOF predictions for all 5 folds and ran a search algorithm to find the optimal threshold (between `0.2` and `0.75`) for *each punctuation mark independently*.
* **5-Fold Ensemble:**
During inference, I generated predictions across all 5 folds, averaged the raw probabilities per word, and then applied the globally optimized OOF thresholds (`smart_punct_picker`).
* **Safe Heuristics:**
I applied very minimal, high-confidence rule-based heuristics at the very end (e.g., forcing a colon `:` after speaking verbs like "قال" or "أضاف" if the model missed it, and ensuring a terminal period `.` at the end of the text).
