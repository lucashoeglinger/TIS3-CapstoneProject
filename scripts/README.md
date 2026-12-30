# scripts

`setup.sh` is the start-up script for a GPU container (for example on RunPod). It copies the notebooks from `/opt/notebooks` to `/workspace/notebooks`, registers a Jupyter kernel and starts JupyterLab on port 8888.

## Usage

Inside the container:

```bash
bash setup.sh bash
```

Set the environment variable `JUPYTER_PASSWORD` before starting. **Without it JupyterLab runs with no token and no password**, so anyone who can reach the port can run code.

[Dockerfile.example](../Dockerfile.example) is meant to use this script but copies `scripts/runpod-startup.sh`, which does not exist, see [docs/known_issues.md](../docs/known_issues.md).
