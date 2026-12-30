# utils

Data handling, anomaly detection and evaluation code shared by the models.

| File | What it does | Run directly |
| :--- | :--- | :---: |
| `load_kienstock.py` | Downloads four sources and merges them into one daily Parquet file | yes |
| `process_kienstock.py` | Validates, cleans and builds features and the climatology | yes |
| `anomaly_autoencoder.py` | Trains a window autoencoder and flags unusual days | yes |
| `scoring.py` | Forecast metrics (MAE, RMSE, NSE, KGE, skill scores, events) | no |
| `viz.py` | Common predictions table, fair comparison, evaluation plots | no |

## Usage

From the repository root:

```bash
uv run --locked python utils/load_kienstock.py build
uv run --locked python utils/process_kienstock.py build --raw data/clean/kienstock_daily.parquet --out data/processed
uv run --locked python utils/anomaly_autoencoder.py
```

Each file's header lists all options.

## Loading

- For each day and column the first available source wins: eHYD, DanubeAlert, NOE CSV, snapshot. The `*_src` columns record which one was used.
- Where sources overlap, a seam check prints the differences, so a datum or unit problem shows up.
- Today's row is marked `provisional`, because its mean is not complete yet.
- `snapshot` readings cannot be downloaded again later, so that store is append-only.

## Processing

- The series starts on 1978-01-01, the first day with flow data.
- Gaps of up to 3 days are interpolated and flagged in `level_imputed`. Longer gaps stay empty.
- Levels outside 0 to 1500 cm are removed and flagged. Large jumps are only reported, because floods are real.
- The climatology is fitted on 1978 to 2023. Backtests refit it per fold (`viz.fold_climatology`), so a fold never sees its own target.

## Anomaly detection

The autoencoder is trained on the whole series and flags the days with the highest reconstruction error (default: above the 0.99 quantile). The flags are mostly real flood peaks, so they are used for analysis and for scoring with and without them, not to delete data. They are not causal, so do not use them as model inputs in a backtest.
