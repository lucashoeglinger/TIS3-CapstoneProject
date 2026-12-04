#!/bin/bash
set -e

mkdir -p /workspace/notebooks
cp -rn /opt/notebooks/* /workspace/notebooks/ 2>/dev/null || true

python -m ipykernel install --user --name="venv" --display-name="Python (uv)"

# 3. Start JupyterLab in the background
# Uses JUPYTER_PASSWORD if set in RunPod env vars; otherwise disables token auth
JUPYTER_AUTH_ARGS="--ServerApp.token='' --ServerApp.password=''"
if [ -n "$JUPYTER_PASSWORD" ]; then
    HASHED_PW=$(python -c "from jupyter_server.auth import passwd; print(passwd('$JUPYTER_PASSWORD'))")
    JUPYTER_AUTH_ARGS="--ServerApp.token='' --ServerApp.password='$HASHED_PW'"
fi

nohup jupyter lab \
    --ip=0.0.0.0 \
    --port=8888 \
    --no-browser \
    --allow-root \
    --ServerApp.root_dir=/workspace/notebooks \
    $JUPYTER_AUTH_ARGS \
    > /var/log/jupyter.log 2>&1 &

echo "JupyterLab started on port 8888 (logs: /var/log/jupyter.log)"

exec "$@"