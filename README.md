[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25862144.svg)](https://doi.org/10.5281/zenodo.25862144)

# Time Series Analysis and Forecasing for the Danube

Welcome to our capstone project for course Time Series Analysis (TIS3IL) at FH OÖ Hagenberg.

We forecast the **daily mean water level (cm) of the Danube at the Kienstock gauge** (HZB 207357) for every day from **1 to 31 January 2027**. The level limits how deep an inland barge can be loaded, so a forecast helps to plan cargo and capacity. The real forecast uses data up to 30 December 2026 and is submitted on 31 December.

## How it works

```mermaid
flowchart LR
    A[eHYD, DanubeAlert,<br>NOE, pegel_aktuell] --> B[utils/load_kienstock.py]
    B --> C[utils/process_kienstock.py<br>clean + features]
    W[Weather stations] --> M
    W --> N
    C --> S[Statistical models]
    C --> M[Classical ML]
    C --> N[Chronos-3 + neural models]
    S --> T[Meta-learner]
    M --> T
    N --> T
    T --> F[january.csv]
    C --> AE[Anomaly autoencoder<br>analysis and scoring]
```

Weather is optional for the classical models (the default uses the water level only).


## Repository structure

```text
.
├── utils/            data loading, cleaning, anomaly detection, scoring, plots
├── models/           baselines, statistical, classical ML, neural, meta-learner
├── src/              YAML-driven pipeline entry point
├── tests/            pytest suite
├── misc/             notebooks, config, pitch, design diagram
├── data/             raw, merged and processed data, saved forecast runs
├── scripts/          container start-up script
├── docs/             submission runbook and known issues
├── .github/          test workflow (runs on pushes and pull requests to main)
├── Dockerfile.example
├── pyproject.toml    dependencies (locked in uv.lock)
├── CITATION.cff
└── LICENSE
```

Each main folder has its own README.

## Quick start

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.14 and the locked dependencies.
The full install takes several GB because of PyTorch.

```bash
git clone https://github.com/lucashoeglinger/TIS3-CapstoneProject
cd TIS3-CapstoneProject
uv sync --locked
uv run --locked pytest tests/ -v
```

The data is already in the repository, so the model can be run right away. To refresh the data and run everything step by step, from the repository root:

```bash
# 1. download and merge (needs internet)
uv run --locked python utils/load_kienstock.py build

# 2. clean and build features
uv run --locked python utils/process_kienstock.py build \
    --raw data/clean/kienstock_daily.parquet --out data/processed

# 3. anomaly detection
uv run --locked python utils/anomaly_autoencoder.py

# 4. backtests
uv run --locked python -m models.statistical backtest --years 2017 2026
uv run --locked python models/classical_ml.py backtest --years 2017 2026
```

The neural models need Hugging Face access and are best run on a GPU, see
[models/README.md](models/README.md). For the real forecast on 31 December, follow
[docs/submission_runbook.md](docs/submission_runbook.md).

`src/pipeline.py` does not yet run end to end, see [docs/known_issues.md](docs/known_issues.md).

## Data sources

| Source | Used for |
| :--- | :--- |
| [eHYD](https://ehyd.gv.at) | official level and flow history up to the end of 2023 |
| [DanubeAlert API](https://danubealert.com) | daily water level from 2024 |
| [NOE water level service](https://www.noel.gv.at/wasserstand/) | daily flow from 2024 (unchecked raw data) |
| [pegel_aktuell (data.gv.at)](https://www.data.gv.at/datasets/6a67faa7-3ad7-4faf-91e9-17a518d10685) | current readings, collected as snapshots |

Weather comes from four stations (Kienstock, Innsbruck, Bad Ischl, Liezen) through the
`smn_weather_prediction` package from an earlier course project.

## Team

| Member | Focus | Main files |
| :--- | :--- | :--- |
| **Lucas Höglinger** | Neural models, meta-learner, configuration, Git, MLOps, software architecture | `models/neural.py`, `models/neural_backtest.py`, `models/meta_learner.py`, `src/pipeline.py`, `misc/configs.yaml` |
| **Moritz Aichinger** | Classical machine learning, data visualisation | `models/classical_ml.py`, `utils/viz.py` |
| **Daniel Sander Gassner** | Statistical models, project slide deck | `models/statistical.py` |
| **Levente László Pocsay** | Anomaly detection, data cleaning, feature engineering | `utils/load_kienstock.py`, `utils/process_kienstock.py`, `utils/anomaly_autoencoder.py` |

## AI use

This project was completed with the use of different LLM models, using mostly Google Gemini and Claude 5.5/5.6 models. These models have helped with keeping some sanity for January, in order to survive this semester.


## License

See [LICENSE](LICENSE) (Polyform Noncommercial). To cite the project, see
[CITATION.cff](CITATION.cff).
