#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

if command -v python3 >/dev/null 2>&1; then
    PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
    PY_CMD="python"
else
    echo "[ERROR] Python 3.10+ not found. Please install Python 3 first."
    exit 1
fi

if ! "$PY_CMD" -c "import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in ('yaml','requests','openai','apscheduler','lark_oapi','akshare')) else 1)" >/dev/null 2>&1; then
    echo "[INFO] Installing dependencies from requirements.txt ..."
    "$PY_CMD" -m pip install -r requirements.txt || \
        "$PY_CMD" -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
fi

exec "$PY_CMD" -u main.py --interactive-start "$@"
