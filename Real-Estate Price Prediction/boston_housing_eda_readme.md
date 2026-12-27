# Boston Housing Data Audit & Exploratory Analysis

[![Scope: EDA & Data Audit](https://img.shields.io/badge/scope-EDA%20%26%20data%20audit-0f9d58)](#)
[![Environment: Colab / Jupyter](https://img.shields.io/badge/environment-Colab%20%2F%20Jupyter-4285f4)](#)
[![Status: Archived Snapshot](https://img.shields.io/badge/status-archived%20snapshot-5f6368)](#)

An exploratory data analysis and data-quality audit notebook (`Boston_Housing_EDA.ipynb`) examining feature distributions, cardinality, missingness, and linear correlation structure in the Boston Housing dataset (`506 × 14`, all `float64`).

> **Engineering & Scope Note:** This repository preserves the notebook as a **read-only EDA artifact**. Modeling imports (`train_test_split`, `LinearRegression`, and regression metrics) appear in the setup cells, while training and evaluation are intentionally out of scope for this snapshot.

## Key Analytical Takeaways

* **Completeness & Schema:** Verified `0` null values across all `13` predictors and `PRICE`; confirmed consistent `float64` typing.

* **Target Censoring & Skew:** `PRICE` averages `~22.53` with an upper ceiling at `50.0` (indicating right-censoring that would distort naive MSE objectives); `CRIM` and `ZN` exhibit strong right-skew (`0.0` medians).

* **Cardinality Signals:** Mixed feature granularity—from binary (`CHAS`, `2` unique values) and ordinal/discrete (`RAD`, `9`) to near-continuous (`CRIM`, `504`).

* **Multivariate Diagnostics:** Correlation heatmap (`cmap='Greens'`, `10×10`) and pairwise scatter matrix (`sns.pairplot`) surface collinearity and non-linear relationships prior to feature selection.

## Responsible AI & Reproducibility Notes

* **Dataset Governance:** `sklearn.datasets.load_boston` was removed in `scikit-learn` 1.2+ due to ethical and methodological concerns (including the `B` demographic proxy). For production or benchmark work, migrate to an actively maintained alternative such as `fetch_california_housing` and document fairness constraints explicitly.

* **Reproducibility Debt (Documented, Unmodified):** Because this file is kept as an authentic snapshot, it retains a few legacy artifacts—an uncalled `df.corr` reference prior to plotting, deprecated `pairplot(size=5)` in favor of `height=5`, unused imports, and an unnecessary GPU accelerator flag in Colab metadata.

## How to Inspect

1. Open `Boston_Housing_EDA.ipynb` in Jupyter or Google Colab.

2. Review outputs directly for the archived run, or pin a legacy `scikit-learn` environment / swap the loader before re-executing.

## Next Engineering Steps (If Extended)

* Split with **group/stratified awareness** and evaluate baseline vs. regularized models using cross-validated `RMSE`, `MAE`, and residual diagnostics.

* Add automated schema/range assertions (e.g., non-negativity, censoring checks) and pin dependencies in a lockfile.