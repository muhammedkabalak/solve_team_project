# Breast Cancer Diagnostic Profiling: Methodological Benchmarking of Neural Architectures

## Project Objective

This project is developed as a strict methodological comparison of linear and non-linear classification algorithms. The core objective is to mathematically benchmark **Logistic Regression** against varying capacities of **Multi-Layer Perceptrons (MLPs)** on the same isolated data foundation.

Our focus is entirely on:
- Exploring **Multicollinearity** impacts on non-regularized deep architectures
- Visualizing **Overfitting Gaps** and resolving them via Weight Decay and Early Stopping
- Investigating **Optimization Dynamics** — adaptive optimizers, weight initialization strategies, and learning rate schedules
- Utilizing threshold-agnostic evaluation metrics (**ROC Curve, AUC, Recall/F1-Score**) to address class imbalance

---

## Dataset

- **Name:** Breast Cancer Wisconsin (Diagnostic)
- **Dimensions:** 569 samples | 30 continuous numerical features
- **Class Distribution:** 357 Benign (63%) | 212 Malignant (37%)
- **Target:** Binary classification — Malignant detection with False Negative minimization as clinical priority

---

## Curriculum Mapping

| Step | Model / Experiment | Week |
|---|---|---|
| Step 1 | Data Understanding, EDA, Stratified Split | — |
| Step 2 | Logistic Regression (Baseline) | Week 2 |
| Step 3 | Plain MLP — Overfitting Demonstration | Week 3 |
| Step 4 | MLP + L2 Regularization + Early Stopping | Week 4 |
| Step 5 | Optimizer Comparison, Initialization, LR Scheduling | Week 5 |
| Step 6 | Final Evaluation and Cross-Step Comparison | — |

---

## Execution Order

Execute the notebooks in this exact order. `StandardScaler` is fitted only on the training set — no data leakage.

1. `notebooks/step1_data_understanding.ipynb` — EDA, correlation heatmaps, stratified split
2. `notebooks/step2_logistic_regression.ipynb` — Baseline logistic regression
3. `notebooks/step3_mlp.ipynb` — Plain MLP, overfitting visualization
4. `notebooks/step4_regularization_experiments.ipynb` — L2 weight decay, early stopping
5. `notebooks/step5_optimization.ipynb` — Adam vs SGD+Momentum, He/Xavier init, cosine annealing
6. `notebooks/step6_evaluation_and_comparison.ipynb` — Final metric aggregation, ROC/AUC

---

## Key Findings

**The Overfitting Paradox (Week 3):** Despite its larger parameter count, the Plain MLP failed to generalize compared to Logistic Regression. Unconstrained weights over-relied on multicollinear features (correlations up to 0.99), causing divergence in training vs. validation loss curves.

**Regularization (Week 4):** L2 Weight Decay (`alpha=0.1`) and Early Stopping both closed the overfitting gap, restoring Recall to the baseline level established by Logistic Regression.

**Optimization (Week 5):** Adam outperformed SGD+Momentum due to the feature gradient asymmetry identified in Step 1 (correlation range: 0.01–0.82). He initialization converged faster than Xavier for this ReLU network. Cosine Annealing produced the smoothest convergence among the three LR schedules tested.

**ROC/AUC:** All regularized models produced AUC ≈ 0.999, confirming that the dataset's geometric simplicity is captured adequately by the linear baseline — and that optimization choices affect training dynamics more than final discriminative power on this dataset.

---

## Repository Structure

```
Solve-Team/
│
├── notebooks/
│   ├── step1_data_understanding.ipynb
│   ├── step2_logistic_regression.ipynb
│   ├── step3_mlp.ipynb
│   ├── step4_regularization_experiments.ipynb
│   ├── step5_optimization.ipynb
│   └── step6_evaluation_and_comparison.ipynb
│
├── outputs/
│   ├── figures/
│   │   ├── step1/     (class distribution, correlation heatmap, feature distributions)
│   │   ├── step2/     (linear separability check, confusion matrix)
│   │   ├── step3/     (loss curves, confusion matrix)
│   │   ├── step4/     (regularized loss curves)
│   │   └── step5/     (optimizer comparison, initialization, LR schedule charts)
│   └── tables/        (CSV metric aggregations per step)
│
├── responsibilities/   (per-student contribution documentation)
│
├── Labs/               (weekly lab reference notebooks)
│
├── data_utils.py       (seed-locked stratified splitter, StandardScaler wrapper)
├── project_config.py   (shared paths and constants)
├── requirements.txt    (environment dependencies)
└── README.md
```

---

## Requirements

```
scikit-learn
pandas
numpy
matplotlib
seaborn
torch
```

Install with:
```bash
pip install -r requirements.txt
```
