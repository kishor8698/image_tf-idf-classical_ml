<<<<<<< HEAD
# image_tf-idf-classical_ml
 The objective is to extract meaningful text features from Marathi news articles using TF-IDF and train the following Machine Learning algorithms:  1. Support Vector Machine (SVM) 2. Random Forest 3. Decision Tree 4. Logistic Regression 5. XGBoost
=======
# Marathi-Only Fake News Detection from Images (OCR + TF-IDF + Traditional ML)

A clean, reproducible, leakage-free research pipeline that extracts text from Marathi news images using Tesseract OCR, filters strictly to **Marathi / Devanagari-only text** (removing ALL English/Latin text, URLs, digits, and punctuation), transforms text with a Devanagari-safe **TF-IDF** vectorizer inside scikit-learn `Pipeline`s, and trains/evaluates five traditional machine learning classifiers:

1. **Support Vector Machine (SVM)** — `CalibratedClassifierCV(LinearSVC)`
2. **Random Forest** — `RandomForestClassifier`
3. **Decision Tree** — `DecisionTreeClassifier`
4. **Logistic Regression** — `LogisticRegression`
5. **XGBoost** — `XGBClassifier`

---

## Class Label Convention

Used consistently across every CSV/Excel file, model, metric, classification report, and figure:

| Numeric Label | Class Name | Role in Binary Metrics & ROC-AUC |
| :---: | :--- | :--- |
| **`0`** | **Real News (`REAL`)** | Negative class |
| **`1`** | **Fake News (`FAKE`)** | **Positive class** (Precision, Recall, F1, ROC-AUC computed with `pos_label=1`) |

---

## Marathi-Only Text Guarantee

In `src/text_preprocessing.py`:
- Applies Unicode NFC normalization.
- Retains **strictly Devanagari script** characters (`U+0900–U+0963`, `U+0970–U+097F`) and whitespace, stripping:
  - ALL English/Latin letters (`A–Z`, `a–z`)
  - URLs & `@mentions`
  - ASCII (`0–9`) and Devanagari (`०–९`) digits
  - Dandas (`।`, `॥`), punctuation, and invisible control characters
- Drops stray tokens without a real Devanagari vowel/consonant and requires at least **`2` Marathi words** per article (`MIN_MARATHI_WORDS = 2`) to eliminate 1-glyph photo OCR noise.
- `raw_text` is preserved alongside `clean_text_raw` (Marathi-only) and `clean_text_debiased` (Marathi-only with Marathi watermark/verdict terms removed) for full audit traceability.
- `src/train_models.py` runs an automated assertion verifying **0 English/ASCII letters** exist in every fitted `TfidfVectorizer` vocabulary.

---

## Project Structure

```text
visual/
├── Data/                                   # Original datasets (READ-ONLY, untouched)
│   ├── Marathi_FakeNews_dataset/Media/     # 3,065 article folders (3,043 non-empty, 7,888 images)
│   └── Marathi_RealNews_dataset/Media/     # 4,851 news thumbnail images (1 image = 1 article)
├── tessdata/                               # Local Tesseract traineddata (mar.traineddata, eng.traineddata)
├── src/
│   ├── config.py                           # Central paths, labels, seeds, OCR & Marathi watermark config
│   ├── text_preprocessing.py               # Strictly Marathi/Devanagari-only Unicode cleaning
│   ├── extract_ocr.py                      # Parallel, cached/resumable OCR extraction + aggregation
│   ├── prepare_splits.py                   # Stratified 70% / 15% / 15% article-level splits
│   ├── train_models.py                     # Leak-free TF-IDF Pipelines + 5-fold Stratified CV tuning
│   ├── evaluate_models.py                  # Untouched test evaluation, plots & research_summary.xlsx
│   └── run_pipeline.py                     # End-to-end runner
├── outputs/
│   ├── dataset_summary/                    # dataset_audit.json, dataset_audit_summary.csv, empty_ocr_articles.csv
│   ├── splits/                             # train/val/test (.csv & .xlsx) + split_summary.csv
│   ├── features/                           # ocr_per_image.csv (cache) & articles_extracted.csv
│   ├── models/                             # Saved joblib Pipelines (Exp A) + debiased/ (Exp B)
│   ├── results/                            # Metrics CSVs, classification_reports.txt, top_tfidf_features.csv,
│   │                                       #   watermark_ablation_results.csv & research_summary.xlsx
│   └── figures/                            # 300-DPI confusion matrices, ROC curves, comparison & ablation charts
├── requirements.txt
├── README.md
└── venv/                                   # Existing Python 3.14 virtual environment
```

> **Note on Excel files:** No original `.xlsx` files were present inside the workspace `Data/` folders; all derived Excel workbooks (`train.xlsx`, `val.xlsx`, `test.xlsx`, and `research_summary.xlsx`) are saved separately inside `outputs/`.

---

## Anti-Leakage Methodology & Splits

1. **Article-Level Splitting:** Each Fake news folder is concatenated into **one article document** *before* splitting so images from the same article never leak across splits.
2. **Stratified 70 / 15 / 15 Split (`random_state=42`):**
   - **Train (70%):** `2,177` articles (`591` Real [27.15%] / `1,586` Fake [72.85%])
   - **Validation (15%):** `466` articles (`126` Real [27.04%] / `340` Fake [72.96%])
   - **Test (15%):** `467` articles (`127` Real [27.19%] / `340` Fake [72.81%]) — **untouched until final evaluation**
3. **TF-IDF Strictly Inside Cross-Validation:** Every model is wrapped in `Pipeline([("tfidf", TfidfVectorizer(...)), ("clf", estimator)])`. During 5-fold `StratifiedKFold` `GridSearchCV` on the training split only, TF-IDF is fit independently inside each training fold.
4. **Devanagari-Safe Tokenization:** Uses `token_pattern=r"[^\s]+"` on pre-cleaned Marathi text so combining vowel signs / matras (`ा`, `ि`, `ी`, `ु`, `ू`, `े`, `ं`, `्`) stay attached to Marathi words.
5. **Two-Experiment Ablation:**
   - **Experiment A (`Exp_A_Marathi_Only`):** Strictly Marathi/Devanagari-only OCR text.
   - **Experiment B (`Exp_B_Marathi_Debiased`):** Marathi-only text with Marathi fact-check verdict terms (`खोटा`, `खोटी`, `खोटे`, `खोटं`, `अफवा`, `चुकीचे`, `भ्रामक`, `फॅक्ट चेक`, `विश्वास न्यूज`) and portal names (`लोकमत`, `देशदूत`, `सार्वमत`, `सकाळ`, `लोकसत्ता`, `पुढारी`, `शिल्पकार विकासाचा`) removed.

---

## Dataset & OCR Audit Summary

- **Total images discovered:** `12,739` (`7,888` Fake + `4,851` Real)
- **OCR succeeded:** `12,561` | **Skipped tiny icons/emojis (<100px):** `177` | **Unreadable corrupt image:** `1` | **Empty fake folders:** `22`
- **Valid Marathi-only articles (≥ 2 Marathi words):**
  - **Experiment A (`Exp_A_Marathi_Only`):** `3,110` (`844` Real | `2,266` Fake)
  - **Experiment B (`Exp_B_Marathi_Debiased`):** `3,109` (`843` Real | `2,266` Fake)
- **Marathi watermark/verdict hit rates:** `Real = 2.73%` | `Fake = 12.05%` (sharply lower than when English stamps like `FACT CHECK`, `FALSE`, and `lokmat.com` were included).
- **ASCII letters/digits remaining in `clean_text_raw` & `clean_text_debiased`:** **`0` rows** (`devanagari_ratio = 1.00`).

---

## Final Results — Held-Out Test Set (N = 467)

### Experiment A — Primary (`Exp_A_Marathi_Only`, 0 English tokens)

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.9143** | 0.9573 | 0.9235 | 0.9401 | **0.8949** | **0.9688** | 113 | 14 | 26 | 314 |
| **Support Vector Machine (SVM)** | **0.9143** | 0.9213 | **0.9647** | **0.9425** | 0.8872 | 0.9684 | 99 | 28 | 12 | 328 |
| **Random Forest** | 0.9015 | 0.9804 | 0.8824 | 0.9288 | 0.8845 | 0.9673 | 121 | 6 | 40 | 300 |
| **XGBoost** | 0.8758 | **0.9829** | 0.8441 | 0.9082 | 0.8581 | 0.9436 | 122 | 5 | 53 | 287 |
| **Decision Tree** | 0.8672 | 0.9603 | 0.8529 | 0.9034 | 0.8455 | 0.8716 | 115 | 12 | 50 | 290 |

### Experiment B — Marathi Watermark/Verdict Scrubbed (`Exp_B_Marathi_Debiased`, N = 467)

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.9079** | 0.9806 | 0.8912 | 0.9337 | **0.8914** | 0.9655 | 121 | 6 | 37 | 303 |
| **Logistic Regression** | **0.9079** | 0.9626 | 0.9088 | 0.9349 | 0.8887 | **0.9676** | 115 | 12 | 31 | 309 |
| **Support Vector Machine (SVM)** | **0.9122** | 0.9259 | **0.9559** | **0.9407** | 0.8860 | 0.9668 | 101 | 26 | 15 | 325 |
| **XGBoost** | 0.8801 | **0.9830** | 0.8500 | 0.9117 | 0.8625 | 0.9457 | 122 | 5 | 51 | 289 |
| **Decision Tree** | 0.8672 | 0.9572 | 0.8559 | 0.9037 | 0.8450 | 0.8705 | 114 | 13 | 49 | 291 |

---

## Key Research Notes to Discuss with Your Ph.D. Guide

1. **Impact of Removing English Leakage:** Filtering strictly to Marathi/Devanagari lowered Logistic Regression's Macro-F1 from `0.9426` (mixed English+Marathi with `fact check`, `false`, `lokmat.com`) to a more realistic **`0.8949`** (`ROC-AUC = 0.9688`) — removing artificial English stamp/watermark shortcuts.
2. **Embedded Hindi in Devanagari Script:** In `outputs/figures/top_tfidf_terms.png`, top Fake-class terms include genuine claim cues (`व्हिडिओ`, `व्हायरल`) alongside Hindi function words (`के`, `में`, `है`, `से`, `को`) because many Fake-news fact-check folders contain Hindi Devanagari social-media posts. Filtering strictly to Marathi-language sentences (via language ID) is a strong next-step refinement for your thesis.
3. **Document-Length Asymmetry:** Real news thumbnails average ~7 Marathi words, whereas Fake news multi-image fact-check screenshots average ~63.5 Marathi words.

---

## How to Re-Run Every Step

```powershell
# Re-run end-to-end (OCR is automatically cached in outputs/features/ocr_per_image.csv)
venv\Scripts\python.exe -X utf8 src\run_pipeline.py

# Or run individual steps
venv\Scripts\python.exe -X utf8 src\extract_ocr.py --workers 8
venv\Scripts\python.exe -X utf8 src\prepare_splits.py
venv\Scripts\python.exe -X utf8 src\train_models.py
venv\Scripts\python.exe -X utf8 src\evaluate_models.py
```

Key deliverable to present to your Ph.D. research guide: **`outputs\results\research_summary.xlsx`** and figures inside **`outputs\figures\`**.
>>>>>>> e77bbb1 (Initial commit: add TF-IDF and classical ML project)
