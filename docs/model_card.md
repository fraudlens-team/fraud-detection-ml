# Model card: FraudLens fraud-detection model

**Project:** FraudLens, Bachelor 3 student project · **Status:** academic demo, not for production use
**Authors:** Member 1 (data and preprocessing), Member 2 (supervised models), Member 3 (unsupervised learning, explainability, app)

## 1. Model summary
| Item | Value |
|---|---|
| Model | XGBoost classifier inside a scikit-learn / imbalanced-learn pipeline (`prep` then `clf`) |
| Calibration | Isotonic regression (`CalibratedClassifierCV` with a frozen model), fitted on validation block day 1-B |
| Class imbalance | No resampling (strategy "none" won the comparison on day 1-B) |
| Decision threshold | **0.51**, chosen on day 1-B by minimising the financial cost |
| Risk levels | High: p >= 0.51 · Medium: 0.255 <= p < 0.51 · Low: p < 0.255 |
| Inputs | `Time`, `V1`..`V28`, `Amount` (30 columns). `Time` is dropped inside the pipeline; `Amount` is not log-transformed |
| Output | Calibrated fraud probability, binary alert, risk level |
| Files | `models/best_model.joblib`, `models/model_config.json`, `src/supervised/predict.py` |
| Library versions | scikit-learn 1.10.0, xgboost 3.5.0, imbalanced-learn 0.14.2, shap 0.54.1 (pinned in `requirements.txt`) |

## 2. Intended use
- **Intended:** learning and demonstration of a fraud-detection workflow (chronological evaluation, cost-based threshold, calibration, explainability).
- **Not intended:** real decisions on real customers or money. The model has seen two days of data from one dataset only.
- A flagged transaction is a signal for human review, not a verdict.

## 3. Data
- ULB / Kaggle "Credit Card Fraud Detection": 284,807 transactions over two days, 492 frauds (0.17%).
- `V1`..`V28` are anonymous PCA components; `Time` is seconds since the first transaction; `Amount` is the transaction amount.
- 1,081 duplicate rows were kept (19 of them are frauds).
- The dataset is not stored in the repository.

## 4. Evaluation protocol
Chronological split at 86,400 s (the boundary is an assumption to confirm with the data owner):

| Block | Use | Rows | Frauds |
|---|---|---|---|
| Day 1-A (first 75% of day 1) | training and tuning | part of 144,786 | part of 281 |
| Day 1-B (last 25% of day 1) | calibration, threshold, model selection | part of 144,786 | part of 281 |
| Day 2 | final test, used once | 140,021 | 211 |

The model was not changed after the day-2 test. Cost convention: a missed fraud costs its `Amount`; a false alert costs a fixed amount (**assumption: 5.0**); correct decisions cost 0.

## 5. Results on day 2 (final test)
| Metric | Value |
|---|---|
| Precision | 0.539 |
| Recall | 0.782 |
| F1 | 0.638 |
| PR-AUC | 0.577 |
| ROC-AUC | 0.982 |
| Confusion matrix | TN 139,669 · FP 141 · FN 46 · TP 165 |
| Financial loss | 10,476.95 (26,889 with no detection, about 61% lower) |

Honest observations (all from `reports/day2_final.csv`):
- On day 2, Logistic Regression (loss 9,974) and SVM (9,944) cost slightly less than the chosen XGBoost. XGBoost was chosen on day 1-B, before day 2 was looked at, and was not swapped afterwards.
- KNN (PR-AUC 0.733) and LightGBM (0.727) have a higher PR-AUC than XGBoost (0.577).
- Precision fell from about 0.95 on the validation block to 0.54 on day 2, a sign of distribution shift. With only two days of data we cannot say how large it would be over time.

## 6. Explainability (SHAP)
- SHAP `TreeExplainer` on the inner XGBoost, 5,000 random day-2 rows plus all frauds. Notebook: `notebooks/04_explainability.ipynb`; figures in `reports/shap_*.png`.
- Most influential features by mean |SHAP|: V4 (0.97), V14 (0.74), V12 (0.47), Amount (0.29), V10 (0.29).
- **SHAP explains the raw XGBoost score (log-odds), not the isotonic-calibrated probability.** Calibration is monotonic, so the ranking of reasons is meaningful, but SHAP values are not probability points.
- V1..V28 are anonymous: we report which ones matter, never what they mean. SHAP shows model behaviour, not causes.
- Case studies: the costliest missed fraud (Amount 2,125.87, p = 0.0005) received a raw score close to the average transaction, so no strong fraud signal was present. A false alarm (p = 1.000) and a detected fraud were pushed by the same features (notably V14), so the model could not separate them on these inputs.

## 7. Unsupervised analysis (labels used only for evaluation)
Provisional split; day-2 test. Notebook: `notebooks/03_unsupervised_learning.ipynb`.
| Method | PR-AUC | ROC-AUC |
|---|---|---|
| Isolation Forest | 0.114 | 0.957 |
| One-Class SVM | 0.083 | 0.962 |
| Local Outlier Factor | 0.003 | 0.490 |

- Anomaly detectors are far weaker than the supervised model on PR-AUC (a random scorer has about 0.0015).
- K-means (K = 6): one small cluster concentrates fraud (day 1: 145 of 185 are frauds; day 2: 69 of 69). It was identified using day-1 labels, so it is a semi-supervised rule, not a label-free result. Clusters are never claimed to "be fraud".
- DBSCAN (20,000-row subsample, 31 frauds): noise points contain 9.7% to 23.2% frauds against a base rate of 0.155%; only one cluster is found.

## 8. Limitations and risks
- Two days of data from one dataset; the day boundary and the false-alert cost (5.0) are assumptions, and results depend on them (see `reports/sensitivity_c.csv`).
- Strong class imbalance: with 211 frauds in the test set, metrics have wide uncertainty.
- Distribution shift is visible between validation and test.
- Anonymised features prevent business interpretation and bias audits.
- False alerts (141 on 140,021 transactions) would burden reviewers; missed frauds cost money.
- The saved model requires the same library versions and the repository's `src/` package to load.

## 9. Pending
- Supervised vs unsupervised comparison with the cost metric.
- Confirmation of the day boundary, and re-running notebooks 03 and 04 if it changes.
- Evaluation over a longer period.

## 10. How to reproduce
1. `pip install -r requirements.txt`; put `creditcard.csv` in `data/` (never commit it).
2. Notebooks `01` to `04`, in order, in Colab or locally.
3. App: `python app/app.py` (needs `models/best_model.joblib`).
