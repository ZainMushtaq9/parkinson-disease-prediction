# Parkinson's Disease Prediction from Voice Measurements

Predict Parkinson's disease status from 195 sustained-vowel voice recordings, using 22 acoustic measurements — fundamental frequency, jitter, shimmer, noise ratios and nonlinear dynamics.

## Results

| Model | Train accuracy | CV accuracy (5-fold) | Test accuracy | Precision (Parkinson's) | Recall (Parkinson's) | F1 (Parkinson's) | ROC-AUC |
|---|---|---|---|---|---|---|---|
| MLP | 1.0000 | 0.9038 | **0.9487** | 0.9655 | 0.9655 | 0.9655 | 0.9862 |
| XGBoost | 1.0000 | 0.8976 | **0.9487** | 0.9655 | 0.9655 | 0.9655 | 0.9793 |
| Random Forest | 1.0000 | 0.8976 | 0.9231 | 0.9333 | 0.9655 | 0.9492 | 0.9707 |
| SVM (RBF) | 0.8910 | 0.8528 | 0.9231 | 0.9062 | 1.0000 | 0.9508 | 0.9552 |
| Logistic Regression | 0.8654 | 0.8208 | 0.9231 | 0.9333 | 0.9655 | 0.9492 | 0.9241 |

- Test set: **39 held-out recordings** (29 Parkinson's), 37/39 correct for the MLP.
- Majority-class baseline: **0.7538** — the models are doing real work.
- The MLP and XGBoost tie on test accuracy; the MLP is best on ROC-AUC (0.9862 vs 0.9793) and CV accuracy (0.9038 vs 0.8976).
- Quality gate: CV accuracy (0.9038) sits below test accuracy, as expected on a 39-row test set where one row is 2.6%.
- Final live demo in the notebook: **2/3 CORRECT** — sample 1 is a genuine miss (a Parkinson's recording called healthy), not hidden.

## The honest reading — read this before quoting the 0.9487

The test set has 39 rows, so the gap between 0.9487 (37/39) and 0.9231 (36/39) is a single recording. The MLP–XGBoost tie is therefore broken by ROC-AUC and CV, not by accuracy. The three tree/neural models also reach train accuracy 1.0000 — a memorisation flag on 156 training rows — though test and CV stay high. And the split is by recording, not by person: the same subject contributes several recordings and can appear on both sides, so this measures new recordings, not strictly new people. Full discussion in `REPORT.md`.

## Data

195 sustained-vowel phonation recordings, 22 voice measurements in five groups: fundamental frequency (MDVP:Fo(Hz), MDVP:Fhi(Hz), MDVP:Flo(Hz)), jitter (MDVP:Jitter(%), MDVP:Jitter(Abs), MDVP:RAP, MDVP:PPQ, Jitter:DDP), shimmer (MDVP:Shimmer, MDVP:Shimmer(dB), Shimmer:APQ3, Shimmer:APQ5, MDVP:APQ, Shimmer:DDA), noise ratios (NHR, HNR), and nonlinear dynamics (RPDE, DFA, spread1, spread2, D2, PPE). Target `status`: 147 Parkinson's (75.4%), 48 healthy (24.6%). Missing values: 0; exact duplicates: 0. Shipped as the local file `parkinsons.csv`.

The nonlinear-dynamics features lead the signal: spread1 correlates 0.565 with status and PPE 0.531, and PPE is the most important Random Forest feature (0.1468), followed by spread1 (0.0987). Parkinson's voices average lower fundamental frequency (145.18 Hz vs 181.94 Hz) and lower HNR (20.974 vs 24.679).

![Distributions of jitter features (left) and shimmer features (right)](figures/jitter-shimmer-distributions.png)

![Correlation heatmap of voice features](figures/correlation-heatmap.png)

![Confusion matrix, MLP, test set](figures/confusion-matrix.png)

![ROC curves on the held-out test set](figures/roc-curves.png)

![Random Forest feature importance](figures/feature-importance.png)

![Learning curve — MLP (accuracy)](figures/learning-curve.png)

## Files

- `30-parkinson-disease-prediction-github.ipynb` — the full analysis, 30 code cells, executed with stored outputs (0 errors). Loads the local CSV, trains five models, validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: jitter/shimmer distributions, frequency/noise distributions, correlation heatmap, Fo/PPE boxplots, spread1/DFA boxplots, confusion matrix, ROC curves, feature importance, learning curve.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Place `parkinsons.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
