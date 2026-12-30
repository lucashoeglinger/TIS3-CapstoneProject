# data

| Folder | Content | Written by |
| :--- | :--- | :--- |
| `raw/` | downloads as received (eHYD, DanubeAlert, NOE) | `utils/load_kienstock.py` |
| `clean/` | merged daily series and collected snapshots | `utils/load_kienstock.py` |
| `processed/` | cleaned series, features, climatology, quality report | `utils/process_kienstock.py` |
| `processed/kienstock_anomalies.*` | anomaly flags and plot | `utils/anomaly_autoencoder.py` |
| `processed/weather/` | one file per weather station | `misc/notebooks/01-weather.ipynb` |
| `processed/weather.parquet` | weather input of the neural models | no script in the repository |
| `predictions/` | one folder per forecast or backtest run | files in `models/` |

## Main columns

`clean/kienstock_daily.parquet`: `level_cm`, `flow_m3s`, their sources `level_cm_src` and
`flow_m3s_src`, and `provisional`.

`processed/kienstock_clean.parquet`: `level_cm`, `level_imputed`, `level_masked`,
`level_provisional_cm`, `provisional`, `level_src`, `flow_m3s`, `flow_m3s_src`.

The index is the date, one row per day.

## Notes

- The committed series ends on 15 December 2026. Re-run the loader before forecasting.
- `clean/snapshots.parquet` cannot be downloaded again. Do not delete it.
- eHYD downloads are cached in `raw/`. Delete them to force a new download.
- A run folder holds `predictions.parquet` and, depending on the script, `scores.csv`,
  `run.json` and `january.csv`. Neural runs only have the predictions.
