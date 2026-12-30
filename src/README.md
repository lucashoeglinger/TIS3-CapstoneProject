# src

`pipeline.py` is the single entry point meant to chain the steps from a YAML file ([misc/configs.yaml](../misc/configs.yaml)):

1. `utils/load_kienstock.py` (download and merge)
2. `utils/process_kienstock.py` (clean and features)
3. `models/neural.py`, if `models.neural.enabled` is `true`

## Usage

The script looks for the repository root two levels above the current folder, so run it from `misc/notebooks`:

```bash
cd misc/notebooks
PYTHONPATH=../.. uv run --locked python ../../src/pipeline.py --config ../configs.yaml
```

| Option | Meaning |
| :--- | :--- |
| `--config`, `-c` | path to the YAML file (required) |
| `--load-cmd` | `build` (default) or `snapshot`, passed to the loader |

## Configuration

`${NAME:default}` in the YAML file is replaced by the environment variable `NAME`, or by the default. Only `project.data_dir`, `project.output_dir`, `project.target_column`, the four data and result file names under `paths`, and `models.neural` are read. The other keys have no effect.
