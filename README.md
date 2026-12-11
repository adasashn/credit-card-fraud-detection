# Credit Card Fraud Detection with Decision Trees

Machine learning course project (team of 3). We build a Decision Tree classifier for detecting fraudulent credit card transactions and compare several techniques for handling extreme class imbalance (about 577:1).

**Authors:** Ada Şahin, Tuğba Altınkaya, Azra Ocak

## Dataset

[Kaggle "Credit Card Fraud Detection"](https://www.kaggle.com/) dataset (ULB Machine Learning Group; search for *Credit Card Fraud Detection*).

- 284,807 transactions made by European cardholders over two days in September 2013
- 492 frauds (0.173%), 284,315 normal transactions
- 30 features: V1–V28 (PCA-transformed, anonymized), `Time`, `Amount`; target is `Class` (1 = fraud)

The dataset is about 150 MB and is **not included** in this repository. Download `creditcard.csv` from Kaggle and place it in the same folder as the script.

## What the project does

1. **Exploration:** class distribution, missing values, basic statistics.
2. **Preprocessing:** standardization of `Amount` and `Time`; stratified 80/20 train/test split.
3. **Baselines:** a dummy classifier (always predicts "normal") to show why accuracy is misleading, then a default Decision Tree.
4. **Overfitting analysis:** `max_depth` sweep comparing train vs. test F1 and recall.
5. **Splitting criterion:** Gini vs. Entropy at several depths.
6. **Imbalance handling:**
   - random oversampling (implemented from scratch with NumPy)
   - random undersampling (implemented from scratch with NumPy)
   - `class_weight="balanced"`
7. **Evaluation:** confusion matrices, ROC and precision-recall curves, decision threshold tuning.
8. **Validation:** 5-fold stratified cross-validation, with oversampling applied inside each training fold to avoid leakage.
9. **Interpretation:** feature importance.

## Results (held-out test set, 56,962 transactions, 98 frauds)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Base Decision Tree (no balancing) | 0.9991 | 0.7300 | 0.7449 | 0.7374 | 0.8722 |
| Oversampling (depth=10) | 0.9903 | 0.1269 | 0.7857 | 0.2184 | 0.8914 |
| Undersampling (depth=10) | 0.9174 | 0.0186 | 0.9082 | 0.0364 | 0.8942 |
| `class_weight="balanced"` (depth=10) | 0.9907 | 0.1318 | 0.7857 | 0.2258 | 0.8915 |
| Oversampling + threshold 0.90 | 0.9936 | 0.1820 | 0.7857 | 0.2956 | 0.8914 |

**5-fold stratified cross-validation (oversampling, depth=10):** recall 0.805 ± 0.026, F1 0.325 ± 0.092.

### Key findings

- A dummy classifier reaches 99.83% accuracy while detecting zero fraud, so recall and F1 (not accuracy) are the relevant metrics.
- Test performance stops improving after `max_depth` ≈ 6, while training F1 keeps rising to 1.0 (overfitting).
- Entropy gave higher recall and ROC-AUC than Gini at the deeper settings we tried.
- Undersampling catches the most fraud (recall 0.91) but raises about 4,700 false alarms. Oversampling and `class_weight="balanced"` behave almost identically.
- `V14` is by far the most important feature (about 75% of total importance); the transaction amount alone is a weak signal.

## Limitations

- **The decision threshold (0.90) was chosen using the test set**, so the reported F1 of 0.2956 is optimistic. A cleaner protocol would select the threshold on a validation split or inside cross-validation.
- `StandardScaler` was fit on the full dataset before the train/test split (a small leakage risk). It should be fit on the training data only.
- Only a single model family (Decision Trees) is evaluated; ensemble methods (e.g. Random Forest, gradient boosting) and SMOTE-style resampling are natural next steps.
- Test set contains only 98 fraud cases, so metric estimates have high variance.

## How to run

```bash
pip install pandas numpy matplotlib scikit-learn
# place creditcard.csv next to the script
python fraud_detection.py
```

The script prints all metrics and saves figures (`fig1_...png` to `fig9_...png`) to the working directory.

## Files

- `fraud_detection.py` — full pipeline (data loading to final comparison)
- `fraud_report.pdf` — detailed written report with all tables
- `fraud_presentation.pdf` — project presentation
