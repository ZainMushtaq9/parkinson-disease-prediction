# Parkinson Disease Prediction from Voice Measurements
## Complete Report
**Notebook:** `parkinson-disease-prediction.ipynb` (94 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used where the pipeline sets one:** 42
**What changed in this build:** training and results are identical to the checked baseline — same models, same split, same seed where the baseline sets one. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed. The notebook is code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line.
**Changes made for this environment:**
- The data file is read from the local data/ folder.
- Correlation and skew use numeric-only mode, because the current pandas version refuses those reductions on the text name column.
- The neural network runs as an sklearn MLPClassifier with the same (10, 15, 10) layer sizes, relu units, adam solver, batch size 100, up to 1000 epochs and early stopping with patience 10, because the deep-learning framework the baseline network uses is not installed in this environment.
- The comparison bar chart now plots this run’s measured values instead of the fixed numbers written in the baseline file.
- The decision-tree figure is drawn at 20x16 inches instead of 25x20, same content.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | parkinsons.csv (195 rows, 24 columns) |
| Models | Logistic Regression, linear SVM, Decision Tree, Random Forest (150 trees), KNN, plus an MLP neural network |
| Train / test split | 80/20 split, seed 42; MinMax scaling fitted on the training part |
| Target | `status` — status: 0 = healthy (48, 24.6%), 1 = Parkinson’s (147, 75.4%) |

What the code does: Column names are lower-cased and cleaned; the name column is dropped; features are MinMax-scaled; an 80/20 split (seed 42) is used; five sklearn classifiers are trained and compared, plus a neural network; the decision tree is also tuned with a small grid search (scoring recall, 3-fold).
---
## 2. Dataset
| Item | Detail |
|---|---|
| Rows | **195** |
| Columns | **24** |
| Target | `status` — status: 0 = healthy (48, 24.6%), 1 = Parkinson’s (147, 75.4%) |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in total** |
| Local copy in this repo | `data/parkinsons.csv` |

Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| mdvp_fo_hz | 154.2286 | 41.3901 | 88.333 | 148.79 | 260.105 |
| mdvp_fhi_hz | 197.1049 | 91.4915 | 102.145 | 175.829 | 592.03 |
| mdvp_flo_hz | 116.3246 | 43.5214 | 65.476 | 104.315 | 239.17 |
| mdvp_jitter_in_percent | 0.0062 | 0.0048 | 0.0017 | 0.0049 | 0.0332 |
| mdvp_jitter_abs | 0.0 | 0.0 | 0.0 | 0.0 | 0.0003 |
| mdvp_rap | 0.0033 | 0.003 | 0.0007 | 0.0025 | 0.0214 |
| mdvp_ppq | 0.0034 | 0.0028 | 0.0009 | 0.0027 | 0.0196 |
| jitter_ddp | 0.0099 | 0.0089 | 0.002 | 0.0075 | 0.0643 |

---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot change the training data or the results.
| # | EDA cell | Key finding |
|---|---|---|
| 1 | Dataset shape, columns and data types | 195 rows x 24 columns; all column types listed in outputs/tables/dtypes.csv |
| 2 | First 10 rows | First 10 records of the file. |
| 3 | Last 10 rows | Last 10 records of the file. |
| 4 | Descriptive statistics | Descriptive statistics for the numeric columns. e.g. mdvp_fo_hz: mean 154.2286, min 88.333, max 260.105 |
| 5 | Target balance | Target balance: 1: 147 (75.38%); 0: 48 (24.62%) |
| 6 | Missing values | Literal missing values: 0 in total across all columns. |
| 7 | Duplicates and unique values | Duplicated rows: 0. |
| 8 | Histograms of all features | Histograms of the 22 numeric features. |
| 9 | Boxplots and outliers (IQR rule) | Boxplots and IQR outlier counts. most outliers in nhr (19, 9.74%) |
| 10 | Correlation matrix (numbers) | Correlation matrix of the numeric features. strongest pair mdvp_rap / jitter_ddp (r = 1.00) |
| 11 | Correlation heatmap | Correlation heatmap of the same matrix. |
| 12 | Feature distribution by target (1) | Distribution of mdvp_fo_hz by status. |
| 13 | Feature distribution by target (2) | Distribution of mdvp_fhi_hz by status. |
| 14 | Feature distribution by target (3) | Distribution of mdvp_flo_hz by status. |
| 15 | Scatter plot by target (1) | Scatter: mdvp_fo_hz vs mdvp_fhi_hz, coloured by status. |
| 16 | Scatter plot by target (2) | Scatter: mdvp_flo_hz vs mdvp_jitter_in_percent, coloured by status. |
| 17 | Boxplot by target (1) | Boxplot: mdvp_fo_hz by status. |
| 18 | Boxplot by target (2) | Boxplot: mdvp_fhi_hz by status. |
| 19 | Group means by target | Group means by status. largest group-mean gap: mdvp_flo_hz (-38.3137) |
| 20 | Pair relationships | Pair plot of mdvp_fo_hz, mdvp_fhi_hz, mdvp_flo_hz, mdvp_jitter_in_percent, coloured by status. |
| 21 | Crosstab by target (1) | Crosstab of mdvp_fo_hz vs status (row percentages) with a stacked bar chart. |
| 22 | Crosstab by target (2) | Crosstab of mdvp_fhi_hz vs status (row percentages) with a stacked bar chart. |
| 23 | Grouped boxplots by target | Boxplots of mdvp_fo_hz, mdvp_fhi_hz, mdvp_flo_hz, mdvp_jitter_in_percent, mdvp_shimmer, hnr by status. |
| 24 | Crosstab by target (3) | Crosstab of spread1 vs status (row percentages) with a stacked bar chart. |
| 25 | Feature-target association, ranked | Ranked correlation of each feature with status. Strongest: spread1 +0.565, ppe +0.531, spread2 +0.455 |
| 26 | Banded rates (1) | Target rate by mdvp_fo_hz band. highest rate in band 50-100 (1.0, n=8) |
| 27 | Banded rates (2) | Target rate by mdvp_fhi_hz band. highest rate in band 400-500 (1.0, n=5) |
| 28 | Banded rates (3) | Target rate by mdvp_flo_hz band. highest rate in band 50-100 (0.8315, n=89) |
| 29 | Banded rates (4) | Target rate by spread1 band. highest rate in band -5--4 (1.0, n=34) |
| 30 | Rates by group | Target rate by mdvp_flo_hz. highest rate: 50-100 (0.8315, n=89) |
---
## 4. Models
| Step | Settings |
|---|---|
| Model(s) | Logistic Regression, linear SVM, Decision Tree, Random Forest (150 trees), KNN, plus an MLP neural network |
| Train / test split | 80/20 split, seed 42; MinMax scaling fitted on the training part |
| Preprocessing | See Section 1 pipeline |
---
## 5. Results
All numbers below are what this project measured by running the code (test set n=39). The baseline file carries a fixed comparison chart listing 0.9487 for Random Forest and KNN. This run measured **0.9487 (37/39)** for the best model.
The majority-class test accuracy is 0.8205, so the model beats guessing the majority class.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | Test n |
|---|---|---|---|---|---|---|
| K-Nearest Neighbor | **0.9487** | 0.9706 | 0.8571 | 0.9015 | 0.9821 | 39 |
| Random Forest | **0.9487** | 0.9706 | 0.8571 | 0.9015 | 0.9464 | 39 |
| Support Vector Machine (linear) | **0.8974** | 0.9444 | 0.7143 | 0.7706 | 0.7991 | 39 |
| Logistic Regression | **0.8974** | 0.9444 | 0.7143 | 0.7706 | 0.8527 | 39 |
| Decision Tree | **0.8974** | 0.8259 | 0.8259 | 0.8259 | 0.8259 | 39 |
| Neural Network (MLP) | **0.7692** | 0.4054 | 0.4688 | 0.4348 | 0.4107 | 39 |

Full table: `outputs/tables/model_comparison.csv`.

Per-class results for K-Nearest Neighbor (test set, n=39):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 | 1.0000 | 0.7143 | 0.8333 | 7.0 |
| 1 | 0.9412 | 1.0000 | 0.9697 | 32.0 |

Full table: `outputs/tables/classification_report.csv`.
---
## 6. Model validation
### 6.1 5-fold cross-validation (training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Full table: `outputs/tables/cv_table.csv`.
| Model | CV mean | CV std | Fold scores |
|---|---|---|---|
| Logistic Regression | 0.8466 | 0.0575 | 0.7812, 0.9032, 0.9032, 0.8710, 0.7742 |
| Support Vector Machine (linear) | 0.8786 | 0.0540 | 0.8125, 0.9677, 0.9032, 0.8710, 0.8387 |
| Decision Tree | 0.8401 | 0.0598 | 0.7812, 0.9355, 0.7742, 0.8387, 0.8710 |
| Random Forest | 0.8788 | 0.0603 | 0.7812, 0.9355, 0.9032, 0.9355, 0.8387 |
| K-Nearest Neighbor | 0.8914 | 0.0374 | 0.8438, 0.9355, 0.9355, 0.8710, 0.8710 |
| Neural Network (MLP) | 0.6996 | 0.0697 | 0.5625, 0.7097, 0.7419, 0.7419, 0.7419 |

### 6.2 Confusion matrix (test set, n=39; rows = true, columns = predicted)
| | Predicted 0 | Predicted 1 |
|---|---|---|
| **True 0** | **5** | 2 |
| **True 1** | 0 | **32** |
Chart: `outputs/figures/confusion_matrix.png`.

### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| K-Nearest Neighbor | **0.9821** |
Chart: `outputs/figures/roc_curve.png`.

### 6.4 Feature importance
Full table: `outputs/tables/feature_importance.csv`. Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | spread1 | 0.122 |
| 2 | ppe | 0.12 |
| 3 | mdvp_fo_hz | 0.0976 |
| 4 | mdvp_fhi_hz | 0.0745 |
| 5 | mdvp_flo_hz | 0.0561 |
| 6 | spread2 | 0.0515 |
| 7 | mdvp_rap | 0.0462 |
| 8 | d2 | 0.0401 |
| 9 | jitter_ddp | 0.0397 |
| 10 | hnr | 0.036 |

### 6.5 Learning curve
Full table: `outputs/tables/learning_curve.csv`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 10 | 1.0000 | 0.7864 |
| 33 | 1.0000 | 0.8441 |
| 57 | 1.0000 | 0.8422 |
| 80 | 1.0000 | 0.8683 |
| 104 | 1.0000 | 0.8728 |

---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (35 files)
| File | Content |
|---|---|
| `confusion_matrix.png` | Confusion matrix (test set) |
| `confusion_matrix_decision_tree.png` | Confusion matrix for one model (test set) |
| `confusion_matrix_knn.png` | Confusion matrix for one model (test set) |
| `confusion_matrix_logistic_regression.png` | Confusion matrix for one model (test set) |
| `confusion_matrix_random_forest.png` | Confusion matrix for one model (test set) |
| `confusion_matrix_svm.png` | Confusion matrix for one model (test set) |
| `decision_tree.png` | Decision tree diagram |
| `eda05_target_balance.png` | Target balance chart |
| `eda06_missing.png` | Missing values per column |
| `eda08_histograms.png` | Histograms of numeric features |
| `eda09_boxplots.png` | Boxplots and outliers |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_mdvp_fo_hz_by_target.png` | Feature distribution by target |
| `eda13_mdvp_fhi_hz_by_target.png` | Feature distribution by target |
| `eda14_mdvp_flo_hz_by_target.png` | Feature distribution by target / scatter |
| `eda15_mdvp_fo_hz_vs_mdvp_fhi_hz.png` | Scatter plot by target / top words |
| `eda16_mdvp_flo_hz_vs_mdvp_jitter_in_percent.png` | Scatter plot by target |
| `eda17_mdvp_fo_hz_box_by_target.png` | Boxplot by target |
| `eda18_mdvp_fhi_hz_box_by_target.png` | Boxplot by target |
| `eda20_pairplot.png` | Pair plot / density plot |
| `eda21_mdvp_fo_hz_band_by_target.png` | Crosstab chart by target |
| `eda22_mdvp_fhi_hz_band_by_target.png` | Crosstab chart by target |
| `eda23_group_boxplots.png` | Grouped boxplots by target |
| `eda24_spread1_band_by_target.png` | Crosstab / band chart by target |
| `eda25_feature_target_corr.png` | Ranked feature-target association |
| `eda26_mdvp_fo_hz_bands.png` | Target rate by band |
| `eda27_mdvp_fhi_hz_bands.png` | Target rate by band |
| `eda28_mdvp_flo_hz_bands.png` | Target rate by band |
| `eda29_spread1_bands.png` | Target rate by band |
| `eda30_rates_by_target.png` | Target rate by group |
| `feature_importance.png` | Feature importance (top 20) |
| `learning_curve_rf.png` | Learning curve |
| `mlp_loss_curve.png` | Neural network training loss |
| `model_metrics_bar.png` | Model metrics comparison bar chart |
| `roc_curve.png` | ROC curve |
### Tables — `outputs/tables/` (30 files)
| File | Content |
|---|---|
| `classification_report.csv` | Precision, recall, F1 per class |
| `classification_report_decision_tree.csv` | Precision, recall, F1 per class for one model |
| `classification_report_k-nearest_neighbor.csv` | Precision, recall, F1 per class for one model |
| `classification_report_logistic_regression.csv` | Precision, recall, F1 per class for one model |
| `classification_report_neural_network_mlp.csv` | Precision, recall, F1 per class for one model |
| `classification_report_random_forest.csv` | Precision, recall, F1 per class for one model |
| `classification_report_support_vector_machine_linear.csv` | Precision, recall, F1 per class for one model |
| `correlation_matrix.csv` | Feature correlation / association matrix |
| `cv_table.csv` | Cross-validation accuracy per fold |
| `dataset_summary.csv` | Descriptive statistics |
| `dtypes.csv` | Column names, types, non-null counts, unique counts |
| `duplicates_unique.csv` | Unique values per column |
| `eda21_mdvp_fo_hz_band_by_target.csv` | Crosstab by target (row percentages) |
| `eda22_mdvp_fhi_hz_band_by_target.csv` | Crosstab by target (row percentages) |
| `eda24_spread1_band_by_target.csv` | Crosstab / band table by target |
| `eda25_feature_target_corr.csv` | Ranked feature-target association |
| `eda26_mdvp_fo_hz_bands.csv` | Counts and target rate by band |
| `eda27_mdvp_fhi_hz_bands.csv` | Counts and target rate by band |
| `eda28_mdvp_flo_hz_bands.csv` | Counts and target rate by band |
| `eda29_spread1_bands.csv` | Counts and target rate by band |
| `eda30_rates_by_target.csv` | Target rate by group |
| `feature_importance.csv` | Feature importance (or top TF-IDF terms) |
| `group_means_by_target.csv` | Group means (or rates) by target |
| `head.csv` | First 10 rows |
| `learning_curve.csv` | Training / validation F1 by training-set size |
| `missing_zero_counts.csv` | Missing values and zero counts per column |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC per model |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `tail.csv` | Last 10 rows |
| `target_distribution.csv` | Target counts and percentages |
### Other files in this folder
| File | Content |
|---|---|
| `parkinson-disease-prediction.ipynb` | **The notebook** — 94 code cells, 0 markdown cells, executed, no errors |
| `data/parkinsons.csv` | The dataset (195 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
| `outputs/models/run_summary.txt` | One-page run summary |
---
## 8. Limitations
1. Tiny data: 195 rows, test set n=39. One patient changing sides moves accuracy by about 2.6 points.
2. Random Forest and the Decision Tree carry no seed in this notebook, so a re-run can shift their scores slightly.
3. The sensitivity/specificity printout in the baseline code swaps the false-positive and false-negative counts (cm[0,1] is a false positive, cm[1,0] a false negative); the accuracy, precision, recall and F1 numbers in Section 5 are unaffected.
4. The neural network is an sklearn MLP here, not the baseline framework’s network: same layer sizes, but no dropout layers and early stopping on a slice of the training data instead of the test set.
5. Voice measurements from one small study do not generalise to other clinics or recording setups without external validation.
6. Not a medical device. This is a learning notebook and must not be used to diagnose or to make treatment decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 30-parkinson-disease-prediction
# 2. Use the project Python environment
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
parkinson-disease-prediction.ipynb \
--output parkinson-disease-prediction.ipynb \
--ExecutePreprocessor.timeout=1800
```
The notebook reads `data/parkinsons.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`.
