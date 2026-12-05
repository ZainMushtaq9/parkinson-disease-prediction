# Parkinson's Disease Prediction from Voice Measurements

## 1. Title

Parkinson's Disease Prediction from Voice Measurements: Jitter, Shimmer and Nonlinear Dynamics with a Neural Network

## 2. Abstract

This project predicts Parkinson's disease status from 195 sustained-vowel voice recordings, each described by 22 acoustic measurements — fundamental frequency, jitter, shimmer, noise ratios and nonlinear dynamical features. 147 recordings (75.4%) are from people with Parkinson's and 48 (24.6%) from healthy controls, so a majority-class classifier already scores 0.7538. Five models are trained and compared — Logistic Regression, SVM (RBF), Random Forest, XGBoost and a multilayer perceptron (MLP) — with standardisation inside the pipelines and 5-fold stratified cross-validation on the training set only.

The MLP is the best model: test accuracy **0.9487** (37/39 held-out recordings correct), precision, recall and F1 on Parkinson's all **0.9655** (28 of 29 Parkinson's recordings found), ROC-AUC **0.9862**, average precision **0.9958**, and 5-fold cross-validation accuracy **0.9038**. XGBoost ties the MLP on test accuracy and on precision/recall/F1, but loses on ROC-AUC (0.9793) and CV accuracy (0.8976), so the MLP is the best model. The nonlinear-dynamics features lead the signal: spread1 correlates 0.565 with status and PPE 0.531, and PPE is the most important Random Forest feature (0.1468).

## 3. Gap

Parkinson's disease changes the voice before it changes much else — vocal-fold control weakens, pitch varies, and the signal becomes noisier and less predictable. A voice recording is cheap and non-invasive, which makes it an attractive screening signal, but the standard dataset for this task is small: 195 recordings, and a test set of only 39 rows, where a single recording is 2.6% of accuracy. With so little data, a single train/test split can flatter a model, and accuracy alone hides whether the model is finding Parkinson's cases or just riding the 75.4% majority class.

What was missing was a comparison that ranks models on the Parkinson's class itself — recall on Parkinson's, ROC-AUC and average precision — backed by cross-validation on the training set, and an honest statement of what a 39-row test set can and cannot prove.

## 4. Innovation

The contribution is a careful five-model comparison on a small voice dataset, with the tie broken on evidence rather than on a headline number:

- **Five models, one protocol:** Logistic Regression, SVM (RBF), Random Forest, XGBoost and an MLP (hidden layers 32 and 16) are all trained on the same stratified 80/20 split and the same 5-fold cross-validation, so the comparison is apples-to-apples.
- **Scaling inside the pipeline:** standardisation sits inside the Logistic Regression, SVM and MLP pipelines, fitted on training folds only — no leakage from the test set.
- **Tie broken by ROC-AUC and CV, not by accuracy:** the MLP and XGBoost both score 0.9487 on the test set with identical precision/recall/F1. The MLP wins because its ROC-AUC is higher (0.9862 vs 0.9793) and its CV accuracy is higher (0.9038 vs 0.8976).
- **Nonlinear dynamics over raw pitch:** the strongest signals are not the pitch values but the nonlinear features — spread1, PPE, spread2 and D2 — which measure the irregularity of the voice signal, and the report shows this both in correlations and in Random Forest importance.
- **Honest small-data accounting:** every accuracy is reported with its test size (n = 39), the train/test gaps are shown for all five models, and the learning curve's final validation accuracy (0.9488) is reported alongside the test result.

## 5. Methodology

1. **Load** the local file `parkinsons.csv` (195 rows, 24 columns).
2. **Explore** the data: column list and dtypes, missing-value counts, exact duplicates, descriptive statistics, target distribution, feature means by status, and correlations with status.
3. **Clean:** drop the `name` column (a recording identifier, not a voice measurement), then drop exact duplicate rows (0 found, 0 removed). Missing values: 0 in total. Shape after cleaning: 195 rows × 23 columns.
4. **Target:** `status` (1 = Parkinson's, 0 = healthy). 147 Parkinson's (75.4%), 48 healthy (24.6%). Majority-class baseline accuracy: 0.7538.
5. **Explore relationships:** distributions of the jitter and shimmer feature groups; distributions of MDVP:Fo(Hz), MDVP:Fhi(Hz), NHR and HNR; correlation heatmap; boxplots of MDVP:Fo(Hz), PPE, spread1 and DFA by status; group means by status.
6. **Split:** stratified 80/20 train/test split, `random_state=42` — train 156 rows (118 Parkinson's), test 39 rows (29 Parkinson's).
7. **Train** five models: Logistic Regression (standardised, C=1.0), SVM (RBF, C=1.0, probability estimates on), Random Forest (300 trees), XGBoost (200 trees, depth 3, learning rate 0.05), MLP (standardised, hidden layers 32 and 16, `max_iter=2000`).
8. **Validate** with 5-fold stratified cross-validation on the training set only (accuracy, ROC-AUC, recall on Parkinson's), plus a learning curve (accuracy, 5-fold, 6 training sizes).
9. **Evaluate** on the 39 held-out test recordings: accuracy, precision, recall and F1 on Parkinson's, ROC-AUC, average precision, classification report, confusion matrix, ROC curves, Random Forest feature importance, train-vs-test accuracy gaps and a predicted-probability summary. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are 195 sustained-vowel phonation recordings, each described by 22 biomedical voice measurements in five groups: fundamental frequency (MDVP:Fo(Hz), MDVP:Fhi(Hz), MDVP:Flo(Hz)), jitter — frequency variation (MDVP:Jitter(%), MDVP:Jitter(Abs), MDVP:RAP, MDVP:PPQ, Jitter:DDP), shimmer — amplitude variation (MDVP:Shimmer, MDVP:Shimmer(dB), Shimmer:APQ3, Shimmer:APQ5, MDVP:APQ, Shimmer:DDA), noise ratios (NHR, HNR), and nonlinear dynamics (RPDE, DFA, spread1, spread2, D2, PPE).

| Item | Value |
|---|---|
| Recordings | 195 |
| Columns | 24 (22 voice features + `name` identifier + target `status`) |
| Target | `status`: 1 = Parkinson's (147, 75.4%), 0 = healthy (48, 24.6%) |
| Majority-class baseline accuracy | 0.7538 |
| Missing values (total) | 0 |
| Exact duplicate rows | 0 |
| Features after cleaning | 22 (identifier column dropped) |
| Train / test split | 156 / 39 (stratified, 80/20, `random_state=42`) |
| Train Parkinson's | 118 of 156 |
| Test Parkinson's | 29 of 39 |

Voice differences between the groups are large. Mean spread1 is −5.333 for Parkinson's vs −6.759 for healthy; mean PPE is 0.234 vs 0.123; mean fundamental frequency MDVP:Fo(Hz) is 145.18 Hz vs 181.94 Hz; mean HNR is 20.974 vs 24.679. The strongest correlations with status are spread1 (0.565), PPE (0.531), spread2 (0.455), MDVP:Fo(Hz) (−0.384), MDVP:Flo(Hz) (−0.380), MDVP:Shimmer (0.367), MDVP:APQ (0.364) and HNR (−0.362).

![Distributions of jitter features (left) and shimmer features (right)](figures/jitter-shimmer-distributions.png)

![Distributions of MDVP:Fo(Hz), MDVP:Fhi(Hz), NHR and HNR](figures/frequency-noise-distributions.png)

![Correlation heatmap of voice features](figures/correlation-heatmap.png)

![Fundamental frequency and PPE by status](figures/fo-ppe-boxplots.png)

![spread1 and DFA by status](figures/spread1-dfa-boxplots.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Model comparison (test set, n = 39, 29 Parkinson's)

| Model | Train accuracy | CV accuracy (5-fold, train only) | Test accuracy | Precision (Parkinson's) | Recall (Parkinson's) | F1 (Parkinson's) | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|---|---|
| MLP | 1.0000 | 0.9038 | **0.9487** | **0.9655** | **0.9655** | **0.9655** | **0.9862** | 0.9958 |
| XGBoost | 1.0000 | 0.8976 | **0.9487** | **0.9655** | **0.9655** | **0.9655** | 0.9793 | 0.9928 |
| Random Forest | 1.0000 | 0.8976 | 0.9231 | 0.9333 | 0.9655 | 0.9492 | 0.9707 | 0.9900 |
| SVM (RBF) | 0.8910 | 0.8528 | 0.9231 | 0.9062 | 1.0000 | 0.9508 | 0.9552 | 0.9830 |
| Logistic Regression | 0.8654 | 0.8208 | 0.9231 | 0.9333 | 0.9655 | 0.9492 | 0.9241 | 0.9720 |

Best model: **MLP** — it ties XGBoost on test accuracy (0.9487) and on precision/recall/F1, and wins on ROC-AUC (0.9862 vs 0.9793) and CV accuracy (0.9038 vs 0.8976). The most-frequent-class dummy baseline scores **0.7538**, so the models are doing real work. SVM (RBF) is the only model with perfect Parkinson's recall (1.0000, 29 of 29 found) but at the lowest precision (0.9062).

### Cross-validation (5-fold, training set only)

| Model | CV accuracy | CV ROC-AUC | CV recall (Parkinson's) |
|---|---|---|---|
| MLP | 0.9038 | 0.9643 | 0.9409 |
| XGBoost | 0.8976 | 0.9572 | 0.9572 |
| Random Forest | 0.8976 | 0.9565 | 0.9569 |
| Logistic Regression | 0.8208 | 0.8976 | 0.9239 |
| SVM (RBF) | 0.8528 | 0.8910 | 0.9913 |

### Classification report — MLP, test set (n = 39)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| healthy | 0.9000 | 0.9000 | 0.9000 | 10 |
| Parkinson's | 0.9655 | 0.9655 | 0.9655 | 29 |
| **Accuracy** | | | **0.9487** | **39** |
| Macro avg | 0.9328 | 0.9328 | 0.9328 | 39 |
| Weighted avg | 0.9487 | 0.9487 | 0.9487 | 39 |

The confusion matrix is 9 true healthy, 1 false Parkinson's, 1 false healthy and 28 true Parkinson's. Two test recordings are misclassified in total (37/39 correct).

![Confusion matrix, MLP, test set](figures/confusion-matrix.png)

![ROC curves on the held-out test set](figures/roc-curves.png)

### Feature importance (Random Forest, all 22 features)

| Feature | Importance |
|---|---|
| PPE | 0.1468 |
| spread1 | 0.0987 |
| MDVP:Fo(Hz) | 0.0651 |
| NHR | 0.0616 |
| Jitter:DDP | 0.0525 |
| MDVP:RAP | 0.0520 |
| MDVP:Fhi(Hz) | 0.0508 |
| MDVP:Flo(Hz) | 0.0486 |
| MDVP:APQ | 0.0413 |
| spread2 | 0.0390 |
| Shimmer:APQ5 | 0.0380 |
| D2 | 0.0336 |
| RPDE | 0.0330 |
| Shimmer:APQ3 | 0.0301 |
| MDVP:PPQ | 0.0287 |
| MDVP:Jitter(Abs) | 0.0269 |
| HNR | 0.0268 |
| MDVP:Jitter(%) | 0.0266 |
| MDVP:Shimmer | 0.0266 |
| Shimmer:DDA | 0.0265 |
| DFA | 0.0253 |
| MDVP:Shimmer(dB) | 0.0213 |

PPE and spread1 — both nonlinear-dynamics features — lead the ranking, matching their top correlations with status (0.531 and 0.565). No single feature dominates; the top two together carry 0.2455 of importance, and the remaining 20 features share the rest fairly evenly.

![Random Forest feature importance](figures/feature-importance.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 156 training rows only. The MLP leads with CV accuracy 0.9038 and CV ROC-AUC 0.9643; XGBoost and Random Forest tie at CV accuracy 0.8976. CV accuracy sits 0.045 below the MLP's test accuracy (0.9487), which is expected on a 39-row test set where one row is 2.6% — the CV number is the more stable estimate of generalisation.
- **Train/test gap:** MLP train 1.0000, test 0.9487, gap 0.0513. XGBoost gap 0.0513, Random Forest gap 0.0769, Logistic Regression gap −0.0577 (test above train), SVM (RBF) gap −0.0321. The three tree/neural models reach train accuracy 1.0000, which is a memorisation flag on 156 training rows — but their test and CV accuracies stay high, so the gap is modest rather than a collapse.
- **Overfit / underfit verdict:** mild overfitting for the MLP, XGBoost and Random Forest (train 1.0000 vs CV ~0.90), no underfitting anywhere — even Logistic Regression, the weakest model, reaches test accuracy 0.9231 and ROC-AUC 0.9241. The learning curve's final validation accuracy is 0.9488, close to the test accuracy of 0.9487, which supports the test result rather than contradicting it.
- **Honest reading of 0.9487:** the test set has 39 rows. One recording is 2.6% of test accuracy, so the difference between the MLP (37/39) and the three 0.9231 models (36/39) is a single recording. The ranking between the top two models is therefore decided by ROC-AUC and CV, not by a one-row accuracy gap — and the report says so. The 0.9487 is real under this protocol, but it is a 37-of-39 result, not a large-sample claim.
- **Recording-level split, not person-level:** the split is a stratified random split of recordings. The `name` column shows the same subject contributing several recordings (for example `phon_R01_S01_1` … `phon_R01_S01_6`), and the split does not group by subject, so recordings from the same person can appear on both sides. The reported accuracy therefore measures performance on new recordings, not strictly on new people; a subject-grouped split is listed in Section 10.
- **Predicted probabilities:** the best model's mean predicted probability of Parkinson's on the test set is 0.7447; 74.36% of test rows score at or above 0.50 and 66.67% score at or above 0.90, matching the 75.4% Parkinson's prevalence in the data.
- **Data quality:** 0 missing values and 0 exact duplicate rows; cleaning removed only the identifier column.

![Learning curve — MLP (accuracy)](figures/learning-curve.png)

## 9. Final prediction demo

The last notebook cell runs the best model (MLP, test accuracy 0.9487) live on 3 held-out test rows chosen at random with seed 42, with the true label next to each prediction:

| Row | Predicted | True | Verdict |
|---|---|---|---|
| 1 | healthy | Parkinson's | **WRONG** |
| 2 | Parkinson's | Parkinson's | CORRECT |
| 3 | healthy | healthy | CORRECT |

**Correct: 2 / 3.** Sample 1 is a miss: a Parkinson's recording the MLP called healthy. That is the honest result — the demo is not 3/3, and the single miss is exactly the kind of error the recall of 0.9655 (one Parkinson's recording missed out of 29 in the full test set) describes.

## 10. Future plan

1. **Subject-grouped split:** split by person (from the recording identifier) instead of by recording, so no subject appears on both sides, and report how much accuracy drops — that is the true unseen-person estimate.
2. **More recordings:** 195 rows is small; more speakers would narrow the wide uncertainty around every number here and let the MLP's capacity be used without the train-accuracy-1.0000 memorisation flag.
3. **Regularisation study:** for the MLP, try smaller hidden layers, stronger weight decay and early stopping, and compare CV accuracy against the current (32, 16) network.
4. **Threshold tuning:** SVM (RBF) already reaches Parkinson's recall 1.0000; tune the MLP's decision threshold on the training folds for a screening use-case where missing a case costs more than a false alarm.
5. **Feature pruning:** drop the lowest-importance features and re-check CV and test accuracy; the importance table is flat enough that a smaller feature set may perform the same.
6. **Calibration:** check whether the MLP's predicted probabilities are calibrated before using them as risk scores.

## 11. References

- Parkinson's voice measurements — 195 sustained-vowel recordings, 22 acoustic features, target `status` (data provenance; the file used here is shipped as the local CSV alongside the notebook).
- Scikit-learn — MLPClassifier, RandomForestClassifier, SVC, LogisticRegression, StratifiedKFold cross-validation, learning curves, classification metrics.
- XGBoost — gradient-boosted trees (XGBClassifier).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `30-parkinson-disease-prediction-github.ipynb` — 30 code cells, all executed with stored outputs (execution counts 1–30, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the data CSV.
- **File needed in the same folder:** `parkinsons.csv` (195 rows, 24 columns). The notebook loads the local file only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost. Random seeds are fixed (`random_state=42`) for the split, cross-validation folds, the forest, XGBoost, SVM and the MLP, and for the demo sampling, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 train/test split, `random_state=42`. Train 156 rows (118 Parkinson's), test 39 rows (29 Parkinson's).
- **Expected outputs:** MLP test accuracy 0.9487 with precision/recall/F1 0.9655, ROC-AUC 0.9862 and CV accuracy 0.9038; XGBoost test accuracy 0.9487; Random Forest, SVM (RBF) and Logistic Regression test accuracy 0.9231; final demo 2/3 CORRECT (sample 1 wrong).
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
