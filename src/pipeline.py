"""Pipeline entry point: load -> preprocess -> (optional) neural models, driven by a YAML file.

Usage
-----
The script resolves the repository root two levels above the current folder, so run
it from ``misc/notebooks``:

    cd misc/notebooks
    PYTHONPATH=../.. uv run --locked python ../../src/pipeline.py --config ../configs.yaml
    PYTHONPATH=../.. uv run --locked python ../../src/pipeline.py --config ../configs.yaml --load-cmd snapshot

Known issue: the end-to-end run currently stops at the preprocessing step, because it
expects ``kienstock_raw.parquet`` while the loader writes
``data/clean/kienstock_daily.parquet``. See ``docs/known_issues.md``. Until that is
fixed, run the scripts one by one as described in the root README.
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from models.neural import Config
from models.neural import main as neural_main

import yaml


# ----------------------------------------------------------------------------
# Configuration loading
# ----------------------------------------------------------------------------
ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z0-9_]+)(?::([^}]*))?\}")


def _expand_env_vars(value: Any) -> Any:
    """Recursively expand ${VAR:default} placeholders in parsed YAML."""
    if isinstance(value, str):
        def replacer(match: re.Match) -> str:
            var_name, default = match.group(1), match.group(2)
            return os.environ.get(var_name, default if default is not None else "")
        return ENV_VAR_PATTERN.sub(replacer, value)
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(v) for v in value]
    return value


def load_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)
    return _expand_env_vars(raw_cfg)


def build_neural_config(cfg: dict[str, Any], data_dir: Path, output_dir: Path):
    """Build the frozen neural.Config dataclass directly from the YAML dict."""
    paths_cfg = cfg["paths"]
    n = cfg["models"]["neural"]

    return Config(
        data_path=data_dir / paths_cfg["clean_parquet"],
        out_path=output_dir / paths_cfg["summary_csv"],
        horizon_out_path=output_dir / paths_cfg["horizons_csv"],
        anomaly_path=data_dir / paths_cfg["anomaly_parquet"],
        target_col=cfg["project"]["target_column"],
        eval_horizons=tuple(int(h) for h in n.get("eval_horizons", (1, 3, 7, 14, 30))),
        train_ratio=float(n.get("train_ratio", 0.70)),
        val_ratio=float(n.get("val_ratio", 0.10)),
        horizon=int(n.get("horizon", 30)),
        step_size=int(n.get("step_size", 30)),
        input_size=int(n.get("input_size", 90)),
        max_steps=int(n.get("max_steps", 5000)),
        val_check_steps=int(n.get("val_check_steps", 100)),
        early_stop_patience_steps=int(n.get("early_stop_patience_steps", 5)),
        batch_size=int(n.get("batch_size", 32)),
        windows_batch_size=int(n.get("windows_batch_size", 256)),
        learning_rate=float(n.get("learning_rate", 1e-3)),
        precision=str(n.get("precision", "32-true")),
        chronos_id=str(n.get("chronos_id", "amazon/chronos-3-large")),
        chronos_batch_size=int(n.get("chronos_batch_size", 32)),
        device=str(n.get("device", "cuda")),
        quantiles=tuple(float(q) for q in n.get("quantiles", (0.1, 0.5, 0.9))),
        nf_models=tuple(n.get("nf_models", ("DLinear", "NBEATS", "NHITS", "PatchTST", "TFT", "TiDE"))),
        target_mode=str(n.get("target_mode", "damped")),
        nudge_note=str(n.get("nudge_note", "")),
        nudge_amp=float(n.get("nudge_amp", 0.0)),
        nudge_peak=int(n.get("nudge_peak", 15)),
        nudge_sigma=float(n.get("nudge_sigma", 5.0)),
        bedrock_id=str(n.get("bedrock_id", "us.anthropic.claude-opus-5-5")),
        aws_region=str(n.get("aws_region", "eu-central-1")),
    )


# ----------------------------------------------------------------------------
# Pipeline steps
# ----------------------------------------------------------------------------
def run_step(cmd: list[str], step_name: str) -> None:
    print(f"\n=== [{step_name}] ===")
    print(" ".join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hydro-forecasting pipeline")
    parser.add_argument("--config", "-c", required=True, help="Path to the YAML configuration file")
    parser.add_argument(
        "--load-cmd",
        choices=["build", "snapshot"],
        default="build",
        help="Command passed to load_kienstock.py",
    )
    args = parser.parse_args()

    ROOT = Path.cwd().resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    cfg = load_config(Path(args.config).resolve())

    data_dir = Path(cfg["project"]["data_dir"]).resolve()
    output_dir = Path(cfg["project"]["output_dir"]).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    load_script = ROOT / "utils" / "load_kienstock.py"
    run_step([sys.executable, str(load_script), args.load_cmd], "LOAD")

    raw_parquet = data_dir / "kienstock_raw.parquet" 
    processed_dir = data_dir / "processed"
    max_gap_hours = cfg.get("preprocessing", {}).get("max_gap_hours", 24)
    max_gap_days = max(1, round(max_gap_hours / 24)) if max_gap_hours > 0 else 0

    process_script = ROOT / "utils" / "process_kienstock.py"
    run_step(
        [
            sys.executable,
            str(process_script),
            "build",
            "--raw",
            str(raw_parquet),
            "--out",
            str(processed_dir),
            "--max-gap",
            str(max_gap_days),
        ],
        "PREPROCESS",
    )

    if cfg.get("models", {}).get("neural", {}).get("enabled", False):
        print("\n=== [NEURAL] ===")

        neural_cfg = build_neural_config(cfg, processed_dir, output_dir)
        summary, horizons = neural_main(neural_cfg)
    else:
        print("\n=== [NEURAL] skipped (disabled in config) ===")


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    main()
