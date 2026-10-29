# Time Series Analysis & Forecasting Pipeline

Welcome to our Time Series Analysis & Forecasting project! This repository houses an end-to-end framework built to ingest real-world temporal data, clean up messy gauge/sensor inputs, generate features, and run an ensemble of diverse models (from classical statistics to deep learning) to produce reliable forecasts.

---

## What Is the Goal?

In real-world time-series tasks (like river flow, hydrologic monitoring, and environmental modeling), sensor data is rarely clean. Missing values, sudden spikes, and environmental noise are standard. 

This system handles those challenges through a structured, modular pipeline:
1. **Ingest & Clean:** Pulls raw data from river gauges and weather forecast feeds, running automated anomaly checks to handle missing or extreme values.
2. **Transform & Engineer:** Prepares the data using rolling windows, lag features, and domain-specific transformations (**AltX**).
3. **Multi-Model Ensemble:** Trains classical ML models, neural networks, and statistical methods in parallel.
4. **Meta-Learner Stacking:** Combines individual predictions through a meta-learner/stacking layer to output a single, refined 31-day horizon forecast.

---

## System Architecture

The pipeline follows a two-tier logical flow:

![Some very descriptive alt text](./misc/architecturediagramm.png)

### Flow Breakdowns
* **Data Sources:** Ingests raw historical river gauge levels and weather forecast data.
* **Data Quality Check:** Evaluates raw sensor data. If values are clean, they pass directly to feature engineering. If gaps or corrupted spikes exist, the system automatically runs imputation and outlier correction routines.
* **Feature Engineering:** Generates auto-correlated lag terms, rolling window metrics, and exogenous weather alignments.
* **Modeling Zoo:** Runs LightGBM/XGBoost, LSTM neural nets, and Statsmodels (ARIMA/SARIMAX) concurrently.
* **Ensembling:** A meta-learner layer blends sub-model outputs into a final stacked forecast.

---

## Special Focus: AltX (Adaptive Law-Based Transformation)

Located in `utils/altx.py`, **AltX** is an integration wrapper for the open-source `altx` Python library (`dcintlab/altx`). It leverages adaptive law-based feature representation for high-precision **Time Series Classification (TSC)** (But could also theoretically be used for **Anomaly Detection**) and non-linear feature extraction in physical and environmental dynamics.

Unlike standard static transformations or fixed-window embeddings, AltX converts raw time series data into a linearly separable feature space using variable-length shifted time windows:

* **Variable-Length Shifted Windows:** Parameters $R$ (window length), $L$ (embedding dimension), and $K$ (shift step) map local temporal dynamics across multiple scales simultaneously.
* **Flexible Extraction Operators:** Computes specialized statistical features per partition—such as local row-wise percentiles ($p$), mean partition values (`mean_all`), variance (`var`), excess kurtosis, and $n$-th order moments.
* **PyTorch & GPU Acceleration:** Native CUDA execution through PyTorch tensors ensures minimal computational overhead during large-scale training and dataset transformations.
* **Production Integration:** Includes built-in model serialization (`save`/`load`), missing-length padding routines, and formatted dataset exports (`CSV` appending) for seamless pipeline integration.

## 📜 References

1. M. T. Kurbucz, B. Hajós, B. P. Halmos, V. Á. Molnár, and A. Jakovác, *"Adaptive law-based feature representation for time series classification,"* **Scientific Reports**, vol. 15, no. 1, p. 41775, 2025. [DOI: 10.1038/s41598-025-25667-0](https://doi.org/10.1038/s41598-025-25667-0)
2. B. P. Halmos, B. Hajós, V. Á. Molnár, M. T. Kurbucz, and A. Jakovác, *"altx: a python package for adaptive law-based transformation in time series classification,"* **Machine Learning: Science and Technology**, vol. 7, no. 1, p. 015034, 2026. [DOI: 10.1088/2632-2153/ae3e4f](https://doi.org/10.1088/2632-2153/ae3e4f)

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@article{kurbucz2025adaptive,
  title     = {Adaptive law-based feature representation for time series classification},
  author    = {Kurbucz, Marcell T and Haj{\'o}s, Bal{\'a}zs and Halmos, Bal{\'a}zs P and Moln{\'a}r, Vince {\'A} and Jakov{\'a}c, Antal},
  journal   = {Scientific Reports},
  volume    = {15},
  number    = {1},
  pages     = {41775},
  year      = {2025},
  publisher = {Nature Publishing Group UK London},
  doi       = {10.1038/s41598-025-25667-0}
}

@article{halmos2026altx,
  title     = {altx: a python package for adaptive law-based transformation in time series classification},
  author    = {Halmos, Bal{\'a}zs P and Haj{\'o}s, Bal{\'a}zs and Moln{\'a}r, Vince {\'A} and Kurbucz, Marcell T and Jakov{\'a}c, Antal},
  journal   = {Machine Learning: Science and Technology},
  volume    = {7},
  number    = {1},
  pages     = {015034},
  year      = {2026},
  month     = {feb},
  publisher = {IOP Publishing},
  doi       = {10.1088/2632-2153/ae3e4f}
}
```
</details>

---

## Repository Structure

The project is organized into four core directories to keep code modular and readable:

```text
.
├── src/                        # Core application code
│   ├── ingestion.py            # Connectors for River Gauges & Weather data
│   ├── features.py             # Lags, rolling windows, and temporal embeddings
│   └── pipeline.py             # Pipeline execution and orchestration
│
├── utils/                      # Helper & Transformation Utilities
│   ├── altx.py                 # Adaptive Law-Based Transformation (AltX) module
│   ├── data_cleaning.py        # Anomaly detection, gap-filling, and outlier removal
│   └── metrics.py              # Loss functions and evaluation metrics (MAE, RMSE, MAPE)
│
├── models/                     # Model architectures & Ensembling
│   ├── classical_ml.py         # LightGBM / XGBoost regressors
│   ├── neural.py               # Deep learning architectures (LSTM)
│   ├── statistical.py          # Statsmodels routines (ARIMA / SARIMAX)
│   └── meta_learner.py         # Stacking ensembler & weighted blending layer
│
├── misc/                       # Notebooks, assets, and configs
│   ├── docs/                   # Documentation (e.g., Pitch document, final slide deck)
│   ├── architecture_diagram.png# High-level architecture visuals
│   ├── configs.yaml            # Project parameters and hyperparameter options
│   └── notebooks/              # Prototyping and exploratory notebooks
│
├── scripts/                       # Notebooks, assets, and configs
│   ├── docs/                   # Documentation (e.g., Pitch document, final slide deck)
│   └── startup.sh              # Shell script to start home server training
│ 
├── Dokerfile                   # Dockerfile for server config management
├── Citation.cff                # Citation Requirements
├── LICENSE                     # Modified MIT and Common Clause License
└── README.md                   # Project documentation
```
---

## Quick Start

### 1. Installation
Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/lucashoeglinger/TIS3IL-Capstone-Project
cd TIS3IL-Capstone-Project

# Install dependencies
uv sync --frozen
```

### 2. Configuration
Adjust data paths, feature parameters, and model toggles in `misc/configs.yaml`.

### 3. Run the Pipeline
Execute the main entry point to run the data checks, feature generation, model training, and ensembling:

```bash
python src/pipeline.py --config misc/configs.yaml
```

---

## Team Worksplit & Ownership

To ensure smooth collaboration, responsibilities across our 4-person team are allocated as follows:

| Team Member | Core Focus & Responsibilities | Assigned Repository Scope |
| :--- | :--- | :--- |
| **Lucas Höglinger** | Neural Models (LSTM), Meta-Learner / Stacking Layer, Configuration Management, Git Setup, Dev/MLOps Pipeline, Software Architecture| `models/neural.py`, `models/meta_learner.py`, `misc/configs.yaml`, repository infrastructure, `misc/architecturediagramm.png`, `src/pipeline.py`|
| **Moritz Aichinger** | Classical Machine Learning (LightGBm / XGBoost) & Data Visualizations | `models/statistical.py`, `misc/notebooks/`, evaluation charts |
| **Daniel Sander Gassner** | Statistical Modles (Statsmodels, decomposition, ARIMA, SARIMAX) & Project Slide Deck | `models/classical_ml.py`, `misc/docs/` (slide deck) |
| **Levente Lázló Pocsay** | Anomaly Detection, Data Cleaning Routines & Feature Engineering | `utils/altx.py`, `utils/data_cleaning.py`, `src/features.py`, `src/ingestion.py` |

## 📄 License
Distributed under the MIT License. See `LICENSE` for more information.