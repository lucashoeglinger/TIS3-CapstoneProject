# tests

Unit and end-to-end tests, run with pytest. All 189 tests passed on Linux with Python 3.14 on 29 December 2026.

## Usage

From the repository root:

```bash
uv run --locked pytest tests/ -v                     # everything, about 1.5 minutes on one CPU core
uv run --locked pytest tests/test_scoring.py -v      # one file
uv run --locked pytest tests/ -k leak                # by name
```

| File | Covers |
| :--- | :--- |
| `test_load_kienstock.py` | parsers, caching, snapshots, source merging (HTTP is faked) |
| `test_process_kienstock.py` | loading, validation, gap filling, climatology, features |
| `test_anomaly_autoencoder.py` | windowing, error assignment, flags, events |
| `test_scoring.py` | metrics and edge cases |
| `test_viz.py` | lead times, leakage, common cases, plot smoke tests |
| `test_baselines.py` | baseline forecasts |
| `test_statistical.py` | leakage, model selection, data refresh |
| `test_classical_ml.py` | leakage, submission guards, CSV format |
| `test_pipeline.py` | config parsing and parts of `models/neural.py` |

`conftest.py` works around an OpenMP clash between torch and LightGBM on macOS. `test_classical_ml.py` needs the files in `data/processed/`. `test_pipeline.py` does not run the pipeline itself, only its configuration functions.

The same suite runs in GitHub Actions on pushes and pull requests to `main`.
