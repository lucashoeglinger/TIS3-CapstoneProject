# Utils

This folder contains the codes used during data processing.

- `load_kienstock.py`: downloads the data and merges them into one parquet file.
- `process_kienstock.py`: loads & processes the data.
- `anomaly_autoencoder.py`: trains an autoencoder on the processed data to detect anomalies.

Usage (from repository root):
~~~bash
uv run utils/load_kienstock.py build
uv run python utils/process_kienstock.py build --raw data/clean/kienstock_daily.parquet
uv run python utils/anomaly_autoencoder.py
~~~