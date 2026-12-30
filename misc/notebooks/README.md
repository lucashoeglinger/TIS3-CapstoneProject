# Notebooks

| Notebook | Content |
| :--- | :--- |
| `00-data-loading.ipynb` | checks the merged and processed data |
| `01-weather.ipynb` | downloads the weather of the four stations |
| `02-anomaly_detection.ipynb` | runs and inspects the autoencoder |
| `03-feature_extraction.ipynb` | exploratory analysis and feature engineering |
| `04-neural-models.ipynb` | Chronos-3 and neural models |
| `05-statistical-models.ipynb` | ARIMA and SARIMAX |
| `06_classical_ml.ipynb` | classical ML, features and backtests |
| `07_meta_learner.ipynb` | stacking and the January 2027 forecast |
| `viz_demo.ipynb` | tour of `utils/viz.py` |
| `window_ae.py` | experimental autoencoder with hyper-parameter search |

## Usage

Jupyter is not a project dependency, so add it for the session:

```bash
uv sync --locked
uv run --locked --with jupyterlab jupyter lab misc/notebooks
```

Or open the notebooks in VS Code and select the `.venv` kernel.

## Notes

- `00`, `01`, `02` and `04` use paths that expect `misc/notebooks` as the working directory.
- `03` writes `data/features/` and caches anomaly scores `data/processed/kienstock_anomaly_scores.parquet`.
- `04` uses a saved GRU temperature model in `models/weather_model_files/`, which is not in Git.
- The notebook versions of some steps are experiments. The scripts in `utils/` and `models/` are
  the reference.
