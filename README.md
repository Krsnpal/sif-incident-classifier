# 🛡️ SIF Precursor Detector

A production-quality supervised learning system and interactive safety dashboard that classifies workplace incident narratives from the **OSHA Severe Injury Reports (2015–2025)** to detect **Serious Injury / Fatality (SIF) Precursors**.

Safety oversight teams use this tool to prioritize manual audits on high-hazard narratives and catch fatal risk patterns before recurring incidents cause loss of life or catastrophic injury.

---

## 🌟 Key Highlights & Engineering Design Choices

1. **High-Recall Objective (Asymmetric Safety Risk):**
   - In safety engineering, missing a true SIF precursor (**False Negative**) can cost a worker's life.
   - Conversely, a false alarm (**False Positive**) simply means a safety officer reviews a near-miss report that had high kinetic energy.
   - We explicitly optimized the decision threshold on the validation set to guarantee **Recall &ge; 95%** on unseen test data.

2. **Strict Anti-Leakage Feature Engineering:**
   - Raw OSHA narratives contain explicit outcome descriptions (e.g., *"employee amputated finger"*, *"fractured skull"*).
   - Training on outcome words allows a model to cheat by reading structured hospital answers rather than learning the actual causal mechanism.
   - We trained our primary production models on `narrative_masked`, where all outcome keywords are removed.
   - We ran a side-by-side **Label Leakage Experiment** comparing masked vs. leaky inputs to demonstrate why proper masking prevents deceptive over-optimism.

3. **Sublinear TF-IDF + Logistic Regression & Calibrated Linear SVM:**
   - Evaluated 70,630 unigram and bigram n-gram features fitted strictly on the training set.
   - Logistic Regression tuned with balanced class weights and $C=2.0$.
   - Calibrated Linear SVM using Platt scaling to provide reliable posterior risk probabilities.

4. **Modern Dark-Themed Executive Dashboard:**
   - Built with Streamlit and Plotly using deep navy background (`#0B1220`), card surfaces (`#111A2E`), and safety hazard accents (`#EF4444`, `#F59E0B`, `#10B981`).
   - 7 comprehensive interactive sections: **Overview, Data Explorer, Model Performance, Threshold Tuning, Flagged Reports, Live Predictor, and About**.

---

## 📊 Summary of Final Test Split Results

Evaluated on the held-out test split (16,011 unseen reports):

| Model & Strategy | Threshold | Recall (&ge;95% Target) | Precision | F1-Score | ROC-AUC | PR-AUC | Review Workload |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **⭐ Tuned LogReg (High-Recall)** | **0.248** | **95.14%** | **74.20%** | **0.8337** | **0.9538** | **0.9361** | **52.36%** |
| Tuned LogReg (Default) | 0.500 | 87.34% | 86.49% | 0.8691 | 0.9538 | 0.9361 | 41.24% |
| Calibrated Linear SVM | 0.500 | 85.70% | 88.41% | 0.8703 | 0.9537 | 0.9356 | 39.59% |
| *⚠️ Leaky Model (Outcome Words)* | *0.500* | *91.44%* | *92.34%* | *0.9189* | *0.9792* | *0.9688* | *40.44%* |

> **Key Takeaway:** By shifting the operating threshold to **0.248**, the system captures **95.14% of all fatal/life-altering hazards**, reducing safety oversight workload by **47.6%** compared to inspecting 100% of reports manually.

---

## 🚀 Quickstart & How to Run

### 1. Environment Setup
```bash
# Activate your python virtual environment
.venv\Scripts\activate   # Windows
# or: source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Models (One Command)
```bash
python -m src.train_baseline
```
This fits the TF-IDF vectorizer, tunes Logistic Regression, trains Calibrated SVM, runs the leakage experiment, tunes the high-recall threshold, and generates all metric artifacts in `outputs/`.

### 3. Generate Explainability & Flagged Case Studies
```bash
python -m src.explain
```
Computes global top hazard terms, word-level token contributions, and exports the 10 representative test cases to `outputs/flagged_examples.csv`.

### 4. Launch the Interactive Safety Dashboard
```bash
streamlit run app/main.py
```
Open your browser at `http://localhost:8501`.

---

## 📁 Repository Structure

```text
sif-detector/
├── data/
│   └── sif_cleaned.csv               # Cleaned OSHA incident dataset (106,739 rows, train/val/test splits)
├── src/
│   ├── data_prep.py                  # Clean data loader and split extractor
│   ├── train_baseline.py             # TF-IDF, LogReg tuning, Calibrated SVM, Leakage experiment
│   ├── train_bert.py                 # DistilBERT fine-tuning script with offline/CPU fallback
│   ├── evaluate.py                   # Error analysis and test evaluation metrics
│   ├── threshold.py                  # High-recall threshold tuning and workload sweeps
│   └── explain.py                    # Word attribution scoring & 10 flagged test cases
├── models/
│   ├── tfidf_vectorizer.joblib       # Fitted n-gram vectorizer (train split only)
│   ├── baseline_logreg.joblib        # Tuned Logistic Regression model
│   ├── baseline_calibrated_svm.joblib# Calibrated Linear SVM model
│   ├── logreg_leaky.joblib           # Model trained with outcome leakage
│   └── tfidf_clean_vectorizer.joblib # Leaky vectorizer for comparison
├── outputs/
│   ├── metrics.json                  # All evaluated metrics across models and thresholds
│   ├── plots_data.json               # Precomputed PR and ROC curves for fast dashboard loading
│   ├── threshold_table.csv           # Operating curves for threshold vs recall vs workload
│   ├── flagged_examples.csv          # 10 flagged case studies with trigger words and explanations
│   ├── flagged_examples.json         # JSON structured case records
│   ├── global_terms.json             # Top positive and negative hazard n-grams
│   └── error_analysis.json           # Breakdown of False Positives & False Negatives
├── app/
│   ├── main.py                       # Main Streamlit application
│   ├── components.py                 # Reusable Plotly charts, risk gauges, and KPI cards
│   └── styles.css                    # Custom CSS dark theme (#0B1220, #111A2E)
├── notebooks/
│   └── eda_and_experiments.ipynb     # Jupyter EDA & Experimentation notebook
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## 🔍 Explainability & The 10 Flagged Reports

The system extracts word-level feature contributions $x_i \cdot w_i$ to highlight specific risk trigger tokens in each incident narrative.

### Top SIF Precursor Risk Predictors:
- **Mechanical Entrapment:** *conveyor, roller, rotating, pinch, pulley, chain, blade, press, auger*
- **Height & Gravity:** *roof, scaffold, ladder, elevated, fall height, beam*
- **Energy & Impact:** *crane, forklift, rigging, hydraulic, pressurized*

### 10 Flagged Case Studies (`outputs/flagged_examples.csv`):
Includes **7 True Positives** across diverse hazard categories (Caught-in/between, Falls from elevation, Struck-by, Forklifts, Chemical line spray) and **3 False Positives** (severe precursor mechanisms that had high energy but where hospital records recorded non-life-threatening outcomes).

---

## ⚖️ Ethics & Human-in-the-Loop AI
This system is an **automated prioritization and decision support tool**. It is designed to assist safety engineers in directing their limited review capacity to the most urgent incident narratives, **not to replace qualified human safety professionals**.
