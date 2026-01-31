#!/bin/bash
# Run the pl-predictor API with correct PYTHONPATH so the local api module is used
# (avoids conflict with other 'api' packages in the workspace)
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}:${PYTHONPATH}"
exec python -m uvicorn api.main_new:app --reload --host 127.0.0.1 --port 8000
