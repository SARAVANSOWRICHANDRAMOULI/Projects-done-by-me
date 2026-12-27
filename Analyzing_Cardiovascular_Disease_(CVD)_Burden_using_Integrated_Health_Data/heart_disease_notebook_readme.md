# Heart Disease Data Ingestion & Modeling Setup

A Google Colab / Jupyter notebook starter for loading `heart_disease_data.csv`, importing classification and preprocessing utilities, and falling back to a synthetic surveillance-style DataFrame when the source file is unavailable.

## Current Scope

This notebook currently covers **setup and ingestion only**:

- **Imports:** `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn` modules for splitting (`train_test_split`), hyperparameter search (`GridSearchCV`), scaling/encoding (`StandardScaler`, `MinMaxScaler`, `LabelEncoder`), feature selection (`SelectKBest`), classification models (`LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`), and evaluation metrics.
- **Data Loading:** Attempts to read `heart_disease_data.csv` from the working directory.
- **Fallback Fixture:** If `FileNotFoundError` is raised, generates a 500-row dummy DataFrame with public-health/surveillance columns (`Year`, `LocationAbbr`, `Category`, `Topic`, `Indicator`, `Data_Value`, confidence limits, breakout demographics, IDs, and `GeoLocation`).

## Setup & Usage

1. Place `heart_disease_data.csv` in the same directory as the notebook.
2. Open the notebook in Jupyter or Google Colab and run the import and loading cells.
3. If the CSV is missing, inspect the printed warning and decide whether to halt execution instead of proceeding on synthetic data.

## Caveats & Notes

- **Synthetic Fallback Risk:** The fallback generator creates 500 rows with surveillance/CDC-style columns rather than matching a clinical heart-disease feature schema. In production or evaluation runs, fail fast (`raise`) instead of silently continuing with dummy data.
- **Unused Imports:** Most `scikit-learn` estimators, scalers, selectors, and metric helpers are imported ahead of time and not yet wired into training or evaluation cells.
- **Reproducibility:** `np.random` calls in the fallback block do not set a fixed seed.