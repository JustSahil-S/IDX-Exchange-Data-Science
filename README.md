# IDX Exchange — California home sale price prediction

Machine-learning pipeline that predicts **close price** for California **single-family** homes sold through **CRMLS** (California Regional Multiple Listing Service). The production app uses a tuned **XGBoost** model on feature-engineered data (`xgb_fe`).

## Dataset source

- **Records:** Monthly CRMLS sold-listing exports (`CRMLSSold{YYYYMM}.csv`, `GeneratedCRMLSSold{YYYYMM}.csv`, or `CRMLSSold{YYYYMM}_filled.csv`), placed under `data/raw/csv/`.
- **Geography:** California (`StateOrProvince` filter; coordinates bounded roughly to the state).
- **Property type:** `SingleFamilyResidence` only.
- **Target:** `ClosePrice` (sale price in dollars).
- **Auxiliary geodata (feature engineering):** California school district boundaries (`DistrictAreas2425.shp` and `California_School_District_Areas_2024-25.csv`) under `data/raw/csv/`.
- **Time split (notebook 02):**
  - **Train:** September 2024 through August 2026 (`202409`–`202608`), 24 months.
  - **Test:** September 2026 (`202609`), held out for final evaluation.
- **Exploration window:** Notebook `01_exploration.ipynb` summarizes distributions across roughly February 2024–April 2026.

Raw and processed data are **not** in git (see `.gitignore`). Point the pipeline at your data directory with `IDX_DATA_DIR` (default: `data/`).

## Preprocessing

Workflow is driven by `02_preprocessing.ipynb`, `02_copy.ipynb`, and `scripts/build_feature_engineered_sales.py`. Run notebooks from the **repository root** so relative paths resolve.

| Step | Artifact | What it does |
|------|----------|----------------|
| `02_preprocessing.ipynb` | `data/processed/sales_preprocessed_2.csv` | Concatenate monthly CRMLS files; train/test split; filter to CA single-family; keep modeling features; trim numeric outliers using **train-only** 1st–99th percentiles; impute/encode categoricals (top cities/ZIPs/districts, one-hot county and flooring, binary amenities, month index). |
| `02_copy.ipynb` | `data/processed/sales_preprocessed_1_target_encoded.csv` | Same sold feed and split as above, with **smoothed mean target encoding** for City, PostalCode, and HighSchoolDistrict (instead of one-hot for those fields). |
| `scripts/build_feature_engineered_sales.py` | `data/processed/sales_preprocessed_feature_engineered.csv` | Builds on the target-encoded table: bed/bath ratio, property age, elementary/secondary district assignment via spatial join, district price encodings, **out-of-fold** target encodings for location and $/sq ft, and **k=10** haversine neighbor features (median log price, median $/sq ft, distance to farthest neighbor). |

Notebook `03_baseline_model.ipynb` also references `sales_preprocessed.csv` (1-year train window) for legacy linear baselines. If that file is missing, run the 2-year and feature-engineered paths above; only the `linreg_1yr_*` cells need the 1-year file.

## Models tested

All models predict **log(close price)** unless noted; predictions are exponentiated back to dollars for metrics and the app.

| Notebook | Models saved (`data/models/`) | Feature set |
|----------|-------------------------------|-------------|
| `03_baseline_model.ipynb` | `linreg_1yr_raw`, `linreg_1yr_log`, `linreg_2yr_raw`, `linreg_2yr_log` | One-hot (`sales_preprocessed.csv` / `sales_preprocessed_2.csv`) |
| `04_model_comparison.ipynb` | `tree_2yr`, `rf_2yr`, `tree_te`, `rf_te`, `split_rf_te`, `split_rf_te_grid`, `split_rf_fe_grid`, `split_rf_v2_grid` | One-hot, target-encoded, and feature-engineered tables; includes **two-stage** random forests (classifier at ~$2M + separate regressors) with optional grid search |
| `05_advanced_models.ipynb` | `xgb_fe`, `lgbm_fe` | Feature-engineered table; hyperparameters tuned with 15% validation split and early stopping |
| `06_evaluation.ipynb` | — | Loads all `data/predictions/*.csv`, computes leaderboard, writes `metrics_summary.csv` |

Trained models and test-set predictions are written by `model_store.save_model()` to `data/models/` and `data/predictions/`.

## Best results

Held-out **September 2026** test set (~9,827–10,158 homes depending on preprocessing). Primary ranking metric: **MdAPE** (median absolute percentage error — typical home). Full breakdown by price band is in [`metrics_summary.csv`](metrics_summary.csv); figures and discussion are in `06_evaluation.ipynb`.

**Overall leaderboard (MdAPE, lower is better):**

| Rank | Model | R² | MAPE | MdAPE | RMSE |
|------|-------|-----|------|-------|------|
| 1 | **XGBoost** (`xgb_fe`) | 0.919 | 10.2% | **7.3%** | $239k |
| 2 | LightGBM (`lgbm_fe`) | 0.919 | 10.3% | 7.4% | $239k |
| 3 | Random forest, 2-year one-hot (`rf_2yr`) | 0.868 | 12.3% | 8.3% | $306k |
| 4 | Two-stage RF + engineered features (`split_rf_v2_grid`) | 0.876 | 12.7% | 8.4% | $295k |

**XGBoost (`xgb_fe`) by price band (MdAPE):**

| Band | MdAPE |
|------|-------|
| $500k–$750k | 6.0% |
| $750k–$1M | 6.1% |
| $1M–$1.5M | 7.7% |
| &lt;$500k | 7.4% |
| $1.5M–$2M | 8.8% |
| $2M–$3M | 10.7% |
| &gt;$3M | 13.1% |

The Streamlit app ships with **`xgb_fe`**. Gradient boosting on the feature-engineered dataset clearly beats tree ensembles and linear models; XGBoost and LightGBM are effectively tied on this data.

## Re-running the pipeline

### Prerequisites

- Python 3.10+ recommended
- CRMLS monthly sold CSVs and school-district files under `data/raw/csv/` (layout above)

### Setup

```bash
cd /path/to/IDX-Exchange-Data-Science
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional: custom data root

```bash
export IDX_DATA_DIR=/absolute/path/to/data
```

### Execution order

1. **Explore (optional):** Run all cells in `01_exploration.ipynb`.
2. **Preprocess:** Run `02_preprocessing.ipynb`, then `02_copy.ipynb`.
3. **Feature engineering:**
   ```bash
   python scripts/build_feature_engineered_sales.py
   ```
4. **Train and save models:** Run all cells in `03_baseline_model.ipynb`, `04_model_comparison.ipynb`, and `05_advanced_models.ipynb` (creates `data/models/` and `data/predictions/`).
5. **Evaluate:** Run `06_evaluation.ipynb` to refresh plots and `metrics_summary.csv`.

Jupyter must use the same virtualenv where dependencies are installed (`ipykernel` is listed in `requirements.txt`).

## Launching the app

The app needs:

- `data/models/xgb_fe.joblib` (from notebook 05)
- `data/processed/sales_preprocessed_feature_engineered.csv`
- Raw CRMLS CSVs under `data/raw/csv/` (for ZIP-code centroids when the user does not enter lat/lon)

```bash
source .venv/bin/activate
streamlit run app.py
```

Open the URL Streamlit prints (default `http://localhost:8501`). Enter location (ZIP or coordinates), home attributes, and amenities; the app reconstructs location/neighbor features from training data, runs `xgb_fe`, and shows the predicted sale price plus local comparables context.

## Repository layout

| Path | Purpose |
|------|---------|
| `01_exploration.ipynb` | EDA on price and home attributes over time |
| `02_preprocessing.ipynb` | CRMLS → one-hot `sales_preprocessed_2.csv` |
| `02_copy.ipynb` | Target-encoded `sales_preprocessed_1_target_encoded.csv` |
| `03_baseline_model.ipynb` | Linear regression baselines |
| `04_model_comparison.ipynb` | Decision tree, RF, two-stage RF variants |
| `05_advanced_models.ipynb` | Tuned XGBoost and LightGBM |
| `06_evaluation.ipynb` | Cross-model metrics and charts |
| `scripts/build_feature_engineered_sales.py` | Offline build of feature-engineered CSV |
| `model_store.py` | Save/load models and prediction files |
| `app.py` | Streamlit price predictor |
| `metrics_summary.csv` | Exported evaluation table |