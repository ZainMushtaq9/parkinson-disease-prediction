# Parkinson Disease Prediction from Voice Measurements
An ML notebook, with a full 30-cell EDA, model training and validation.
Training and results are identical to the checked baseline (same models, same split, same seed where the baseline sets one). Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed.
- **Dataset:** parkinsons.csv — 195 rows, target `status`
- **Notebook:** `parkinson-disease-prediction.ipynb` (94 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=39)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| K-Nearest Neighbor | **0.9487** | 0.9706 | 0.8571 | 0.9015 | 0.9821 |
| Random Forest | **0.9487** | 0.9706 | 0.8571 | 0.9015 | 0.9464 |
| Support Vector Machine (linear) | **0.8974** | 0.9444 | 0.7143 | 0.7706 | 0.7991 |
| Logistic Regression | **0.8974** | 0.9444 | 0.7143 | 0.7706 | 0.8527 |
| Decision Tree | **0.8974** | 0.8259 | 0.8259 | 0.8259 | 0.8259 |
| Neural Network (MLP) | **0.7692** | 0.4054 | 0.4688 | 0.4348 | 0.4107 |
## Graphs
![eda05 target balance](outputs/figures/eda05_target_balance.png)
![eda25 feature target corr](outputs/figures/eda25_feature_target_corr.png)
![confusion matrix](outputs/figures/confusion_matrix.png)
![feature importance](outputs/figures/feature_importance.png)
![roc curve](outputs/figures/roc_curve.png)
![learning curve rf](outputs/figures/learning_curve_rf.png)
## What's inside
- `parkinson-disease-prediction.ipynb` — clean notebook: 94 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), training and validation
- `data/parkinsons.csv` — dataset (195 rows)
- `outputs/figures/` — 35 PNG charts
- `outputs/tables/` — 30 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 30-parkinson-disease-prediction
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
parkinson-disease-prediction.ipynb \
--output parkinson-disease-prediction.ipynb \
--ExecutePreprocessor.timeout=1800
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.
