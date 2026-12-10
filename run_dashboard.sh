#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
elif [[ -x ../.venv/bin/python ]]; then
    python=../.venv/bin/python
else
    python=python3
fi

if ! "$python" -c 'import streamlit, plotly, pandas, numpy, pyarrow' >/dev/null 2>&1; then
    printf 'Dashboard libraries are not installed. Install them with:\n  %s -m pip install -r dashboard/requirements.txt\n' "$python" >&2
    exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
exec "$python" -m streamlit run dashboard/app.py --server.address=127.0.0.1 "$@"
