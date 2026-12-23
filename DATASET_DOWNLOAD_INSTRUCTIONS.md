# Dataset Download Instructions

## Active Dataset: Corporación Favorita Grocery Sales Forecasting

KiranaSathi uses the **train split** (`train.csv`) from the **Corporación Favorita Grocery Sales Forecasting** dataset on Kaggle, renamed locally to `data/favorita_train.csv`.

> **Note:** You do **not** need to download `favorita_train.csv` just to run the Streamlit app or verification scripts (`test_artifacts.py`, `test_weekly.py`, `verify_stats.py`), because the pre-trained model artifacts and aggregated `daily_history.parquet` file are already included inside `models/`. You only need the raw CSV if you want to retrain the models via `python src/train_models.py`.

## Dataset Details

- **Source:** Kaggle — Store Sales - Time Series Forecasting / Corporación Favorita Grocery Sales (`train.csv`)
- **Expected local path:** `data/favorita_train.csv`
- **File size (verified local copy):** `121,800,373` bytes (~116.2 MiB / 121.8 MB)
- **Raw rows:** `3,000,888`
- **Date range:** `2013-01-01` to `2017-08-15`
- **Stores:** `54` (`store_nbr` 1–54)
- **Product families in raw file:** `33` (filtered down to **16 grocery families** by `src/train_models.py`)
- **Columns:** `id`, `date`, `store_nbr`, `family`, `sales`, `onpromotion`
- **Git status:** Excluded from ordinary Git tracking via `.gitignore` because it exceeds GitHub's 100 MB per-file limit.

## Placement Steps

### Option 1: Manual Download
1. Sign in to Kaggle and download `train.csv` from the **Store Sales - Time Series Forecasting** (Corporación Favorita) competition:
   - Competition page: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
   - Data page: https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data
2. Extract `train.csv` if zipped.
3. Place the file in your project folder as:
   ```text
   KiranaSathi/
   └── data/
       └── favorita_train.csv
   ```

### Option 2: Kaggle CLI (if configured)
```bash
pip install kaggle
# Place your kaggle.json API token in ~/.kaggle/kaggle.json (or %USERPROFILE%\.kaggle\kaggle.json)
kaggle competitions download -c store-sales-time-series-forecasting -f train.csv -p data
# Extract and rename train.csv -> data/favorita_train.csv
```

## Retraining After Placement

Once `data/favorita_train.csv` is in place, run:
```bash
python src/train_models.py
```
This regenerates all 10 artifacts inside `models/`.
