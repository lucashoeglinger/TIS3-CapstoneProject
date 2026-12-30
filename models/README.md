# models

All forecasts of the January water level. Every model family writes the same long table
(`date`, `issue_date`, `target_year`, `model`, `model_class`, `y_pred`), so `utils/viz.py` can
score them on the same days.

| File | Models | Command line |
| :--- | :--- | :---: |
| `baselines.py` | Naive, seasonal naive, mean, moving average, drift, structural | no |
| `statistical.py` | ARIMA, Decomposition + AR, SARIMAX, SARIMAX local | yes |
| `classical_ml.py` | Random Forest, XGBoost, LightGBM, SVM, Ridge | yes |
| `neural.py` | Chronos-3, DLinear, NBEATS, NHITS, PatchTST, TFT, TiDE, ensemble | yes (see below) |
| `neural_backtest.py` | Chronos-3, DLinear, TiDE, PatchTST with the shared folds | no |
| `meta_learner.py` | Stacks the two best models of each family | yes |

## Usage

From the repository root:

```bash
# statistical
uv run --locked python -m models.statistical backtest --years 2017 2026
uv run --locked python -m models.statistical backtest --origins winter --years 2000 2016

# classical ML
uv run --locked python models/classical_ml.py backtest --years 2017 2026
uv run --locked python models/classical_ml.py backtest --origins winter --years 2000 2016 --models LightGBM XGBoost Ridge

# meta-learner (one run folder per family)
uv run --locked python -m models.meta_learner --validation STAT_VAL ML_VAL NEURAL_VAL --test STAT_TEST ML_TEST NEURAL_TEST
```

`neural.py` uses paths relative to the current folder:

```bash
cd misc
PYTHONPATH=.. uv run --locked python -m models.neural
```

It needs `amazon/chronos-3-large` from Hugging Face (copy `.env.example` to `.env` and set `HF_TOKEN`) and, in practice, a CUDA GPU. `neural_backtest.py` is called from Python, see its file header.

## Shared rules

| Term | Meaning |
| :--- | :--- |
| Issue date | Last day of data a forecast may use. For the real forecast: 30 December |
| `january` backtest | One forecast per year from 30 December |
| `winter` backtest | 8 issue dates per winter (1st and 15th of Nov, Dec, Jan, Feb), leads 2 to 32 |
| Validation | Januaries 2007 to 2016, winters 2000 to 2016 |
| Test | 2017 to 2026 |

Settings and model choices are made on validation data only.

## Saved runs

Every command writes a new folder in `data/predictions/` and never overwrites one. The classical forecast picks its model from the run named in `VALIDATION_RUN` in `classical_ml.py`, so keep that folder.

## Notebooks

The experiments behind these files are in [misc/notebooks](../misc/notebooks/README.md).
