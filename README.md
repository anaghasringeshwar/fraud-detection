# Fraud Detection System

An end-to-end machine learning pipeline to detect fraudulent financial transactions using XGBoost. Trained on a large-scale imbalanced dataset, the model achieves **95% recall** on fraudulent transactions while maintaining a **false positive rate of just 0.03%** on unseen data.

---

## Problem Statement

Financial fraud detection is a classic imbalanced classification problem — fraudulent transactions represent a tiny fraction of all activity. Missing a fraud (false negative) is far more costly than a false alarm. This project optimizes for **high recall** on the minority fraud class while keeping false positives low.

---

## Tech Stack

- **Language:** Python
- **Model:** XGBoost Classifier
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Joblib
- **Environment:** Jupyter Notebook

---

## Dataset

- Large-scale financial transaction dataset with severe class imbalance
- Scale positive weight of **773x** applied to handle fraud-to-legitimate ratio
- Features include transaction type, amount, origin/destination balances

---

## Feature Engineering

Custom domain-specific features engineered to improve fraud signal:

- `amt_over_oldbal` — transaction amount relative to origin balance
- `orig_balance_diff` — balance change at origin after transaction
- `hour` — time-of-day extracted from step
- `large_transfer_flag` — binary flag for high-value transfers
- `dest_is_merchant` — binary flag identifying merchant destinations

---

## Model Performance

Evaluated on a held-out test set of **1,272,524 transactions**:

| Metric | Score |
|---|---|
| Recall (Fraud) | **95%** |
| Precision (Fraud) | 78% |
| F1-Score (Fraud) | 86% |
| ROC-AUC | 0.9997 |
| Average Precision | 0.969 |
| False Positive Rate | 0.03% |

Confusion Matrix:
- Frauds correctly caught: **1,559 / 1,643**
- Frauds missed: 84
- Legitimate transactions flagged: 431

---

## Threshold Tuning

Applied precision-recall curve analysis to select an optimal classification threshold targeting ≥80% recall, balancing fraud detection sensitivity against false alarm rate.

---

## Project Structure

```
fraud-detection/
│
├── fraud_detection.ipynb     # Main notebook — EDA, features, training, evaluation
├── fraud_detection_model.pkl # Saved XGBoost pipeline (joblib)
└── README.md
```

---

## How to Run

```bash
pip install pandas numpy scikit-learn xgboost matplotlib joblib
jupyter notebook fraud_detection.ipynb
```

---

## Key Takeaways

- XGBoost with `scale_pos_weight` outperforms SMOTE-based resampling on this dataset
- Feature engineering contributed significantly to model performance over raw features alone
- Precision-recall threshold tuning is critical in fraud detection — accuracy alone is misleading on imbalanced data
