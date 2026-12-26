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
    """Map YAML config values onto your neural module's Config class."""

    neural_cfg = cfg.get("models", {}).get("neural", {})

    c = Config()
    overrides = {
        "seed": cfg.get("project", {}).get("seed", 42),
        "target_col": cfg.get("project", {}).get("target_column", "water_level_m"),
        "data_dir": data_dir,
        "out_path": output_dir / "summary.csv",
        "horizon_out_path": output_dir / "horizons.csv",
        "hidden_dim": int(neural_cfg.get("hidden_dim", 64)),
        "num_layers": int(neural_cfg.get("num_layers", 2)),
        "epochs": int(neural_cfg.get("epochs", 50)),
        "batch_size": int(neural_cfg.get("batch_size", 32)),
    }

    for key, val in overrides.items():
        if hasattr(c, key):
            setattr(c, key, val)

    return c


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


if __name__ == "__main__":
    main()