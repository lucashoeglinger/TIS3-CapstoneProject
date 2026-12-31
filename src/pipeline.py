"""Pipeline entry point: load -> preprocess -> (optional) neural evaluation -> final forecast.

Usage, from the repository root::

    uv run --locked python src/pipeline.py --config misc/configs.yaml
    uv run --locked python src/pipeline.py --config misc/configs.yaml --load-cmd snapshot
    uv run --locked python src/pipeline.py --config misc/configs.yaml --skip-data

Relative paths in the YAML file are resolved against the current folder.

YAML section for the final forecast::

    final:
      enabled: true
      model: auto          # or e.g. SARIMAX, LightGBM, Chronos-3, Ensemble, Meta
      year: 2027
      validation:          # winter 2000-2016 run folders, only for auto and Meta
        - data/predictions/<statistical run>
        - data/predictions/<classical ML run>
        - data/predictions/<neural run>
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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
    from models.neural import Config

    paths_cfg = cfg["paths"]
    n = cfg["models"]["neural"]

    return Config(
        data_path=data_dir / paths_cfg["clean_parquet"],
        weather_path=data_dir / paths_cfg.get("weather_parquet", "weather.parquet"),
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
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        p for p in (str(ROOT), os.environ.get("PYTHONPATH")) if p)}
    subprocess.run([str(x) for x in cmd], check=True, env=env)


def run_final_step(cfg, processed_dir: Path, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from models import classical_ml as cm
    from models.final_pred import run_final
    from utils import viz

    final = cfg["final"]
    year = int(final.get("year", viz.TARGET_YEAR))
    validation = [Path(p).resolve() for p in final.get("validation", [])]
    clean = viz.load_processed(processed_dir)["clean"]
    neural_cfg = build_neural_config(cfg, processed_dir, output_dir)

    preds = run_final(clean, neural_cfg, final.get("model", "auto"), year, validation)
    selected = str(preds["model"].iloc[0])
    issue = cm.submission_issue_date(clean, year)

    run = cm.new_run_dir(output_dir, f"final_{year}_issued_{issue.date()}")
    preds.to_parquet(run / "predictions.parquet", index=False)
    cm.write_january_csv(preds, selected, run / "january.csv", year)
    (run / "run.json").write_text(json.dumps(
        {"selected": selected, "requested": final.get("model", "auto"),
         "issue_date": str(issue.date()), "validation": [p.name for p in validation]}, indent=2))

    history = viz.observed_level(clean).loc[:issue].tail(90)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(history.index, history, color="black", label="Observed")
    ax.plot(preds["date"], preds["y_pred"], label=f"Forecast: {selected}")
    ax.set_ylabel("Water level (cm)")
    ax.set_title(f"January {year}, issued {issue.date()}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(run / "forecast.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"{selected}: written to {run}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hydro-forecasting pipeline")
    parser.add_argument("--config", "-c", required=True, help="Path to the YAML configuration file")
    parser.add_argument("--load-cmd", choices=["build", "snapshot"], default="build",
                        help="Command passed to load_kienstock.py")
    parser.add_argument("--skip-data", action="store_true", help="Reuse the processed data")
    args = parser.parse_args()

    cfg = load_config(Path(args.config).resolve())

    data_dir = Path(cfg["project"]["data_dir"]).resolve()
    output_dir = Path(cfg["project"]["output_dir"]).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = data_dir / "processed"

    if not args.skip_data:
        run_step([sys.executable, ROOT / "utils" / "load_kienstock.py", args.load_cmd], "LOAD")

        # where the loader writes; override with paths.raw_parquet if yours differs
        raw_parquet = Path(cfg["paths"].get("raw_parquet", ROOT / "data" / "clean" / "kienstock_daily.parquet"))
        if not raw_parquet.exists():
            raise FileNotFoundError(f"loader output not found: {raw_parquet.resolve()}")
        max_gap_hours = cfg.get("preprocessing", {}).get("max_gap_hours", 24)
        max_gap_days = max(1, round(max_gap_hours / 24)) if max_gap_hours > 0 else 0
        run_step([sys.executable, ROOT / "utils" / "process_kienstock.py", "build",
                  "--raw", raw_parquet.resolve(), "--out", processed_dir,
                  "--max-gap", max_gap_days], "PREPROCESS")

    if cfg.get("models", {}).get("neural", {}).get("enabled", False):
        print("\n=== [NEURAL] ===")
        from models.neural import main as neural_main
        neural_main(build_neural_config(cfg, processed_dir, output_dir))
    else:
        print("\n=== [NEURAL] skipped (disabled in config) ===")

    if cfg.get("final", {}).get("enabled", False):
        print("\n=== [FINAL] ===")
        run_final_step(cfg, processed_dir, output_dir)
    else:
        print("\n=== [FINAL] skipped (disabled in config) ===")


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    main()
