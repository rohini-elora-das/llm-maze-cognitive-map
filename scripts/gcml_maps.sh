#!/bin/bash
# Train the GCML maps for one split (finished maps are skipped).   gcml_maps.sh exploratory|confirmatory
set -euo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=src OMP_NUM_THREADS=1
PY=${PY:-${VENV:-.venv}/bin/python}
ids=$($PY -c "from llm_maze import config as c; print(*{'exploratory': c.EXPLORATORY, 'confirmatory': c.CONFIRMATORY}['$1'].maze_ids, sep=',')")
$PY -m llm_maze.gcml_maps "${WORKERS:-4}" "$ids"
