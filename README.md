# Part 3 — NLP and Sequence Modeling Mini Project

A complete NLP pipeline on a **customer-support text classification** dataset, comparing
**traditional text vectorization + classical ML** against a **sequence-based deep
learning model (LSTM)**.

---

## Dataset

- **Task:** Multi-class sentiment classification of customer support messages.
- **Target:** `sentiment_label` ∈ {`positive`, `neutral`, `negative`}
- **Input text:** `customer_message`
- **Size:** 1,500 records, balanced across the three classes, no missing values.
- **Source (Google Drive):**
  https://drive.google.com/drive/folders/16lHceA9Y0e3BMD6Ru3sOl7PP7yO2_s50

> Per the assignment rules, the dataset file is **not** committed to this repository.
> Download `customer_support_text_classification.csv` from the link above and place
> it in the repository root before running the notebook.

---

## Approach

The work is organised as the six required tasks inside `notebook.ipynb`:

| Task | What it does |
|------|--------------|
| **1. Dataset Understanding** | Record count, classes, sample records, average text length, class distribution (with plots). |
| **2. Text Preprocessing** | Lowercasing, URL/digit/symbol removal, tokenization, stop-word removal. |
| **3. Text Vectorization** | TF-IDF and Bag of Words built for the classical models; tokenizer sequences built for the LSTM. Includes an explanation of *why* text must be vectorized. |
| **4. Baseline Model** | Logistic Regression (TF-IDF) and Multinomial Naive Bayes (BoW), evaluated with accuracy + macro precision/recall/F1. |
| **5. Sequence Model** | A trained **Bidirectional LSTM** (Embedding → BiLSTM → GlobalMaxPool → Dense → Softmax), with the architecture and data flow explained. |
| **6. Reflection** | Short written analysis of RNN long-term dependency issues, LSTM memory, attention, and transformers. |

### Key design decisions

- **Stop-words / tokenizer:** scikit-learn's built-in English stop-word list and a
  regex tokenizer are used instead of NLTK, so the notebook runs with **no external
  data downloads** and is fully reproducible.
- **Stratified 80/20 split** keeps class proportions identical in train and test.
- **Vectorizers are fit on the training set only**, then applied to the test set, to
  avoid data leakage.
- **EarlyStopping** on validation loss prevents the LSTM from over-training.

---

## How to run

```bash
pip install -r requirements.txt
# place customer_support_text_classification.csv in this folder, then:
jupyter notebook notebook.ipynb     # or: jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

---

## Results

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|-------|:--------:|:-----------------:|:--------------:|:----------:|
| Logistic Regression (TF-IDF) | 1.00 | 1.00 | 1.00 | 1.00 |
| Naive Bayes (Bag of Words)   | 1.00 | 1.00 | 1.00 | 1.00 |
| LSTM (Tokenizer sequences)   | 1.00 | 1.00 | 1.00 | 1.00 |

Artefacts are written to `results/`:

- `model_evaluation.csv` — the metrics table above
- `model_evaluation.png` — confusion matrices (Logistic Regression vs LSTM)
- `sample_predictions.txt` — 20 example LSTM predictions vs ground truth

---

## Observations

- The dataset is **clean and balanced**, so accuracy is a meaningful metric and no
  imbalance handling was needed.
- Messages are **short and template-generated** (recurring phrasings around refunds,
  payments, account updates). As a result the classes are **highly separable** and
  every properly-trained model reaches near-perfect scores — including a simple linear
  model on TF-IDF. This high score is therefore *expected* and is reported honestly
  rather than treated as a difficult achievement.
- The value of the exercise is the **methodology and the concepts**: how text becomes
  numbers, why order-preserving sequence representations differ from bag-of-words, and
  what RNN/LSTM/attention/transformer architectures contribute.
- **Practical takeaway:** for a dataset like this, **TF-IDF + Logistic Regression** is
  the most sensible choice — near-perfect, instant to train, and interpretable. The
  LSTM is included to demonstrate the sequence-modeling concepts that matter on harder,
  order-sensitive problems.

---

## Repository structure

```
part-3-nlp-sequence-modeling/
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── model_evaluation.csv
    ├── model_evaluation.png
    └── sample_predictions.txt
```
