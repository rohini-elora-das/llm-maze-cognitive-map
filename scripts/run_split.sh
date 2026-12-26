#!/bin/bash
# One whole split, in order. Finished mazes are skipped, so it can be stopped and started again.
# run_split.sh exploratory|confirmatory        MODELS="..." limits the models, WORKERS sets the processes for the GCML part
set -euo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=src PYTHONWARNINGS=ignore
PY=${PY:-${VENV:-.venv}/bin/python}; split=$1
MODELS=${MODELS:-qwen2.5-3b llama-3.2-3b qwen2.5-1.5b llama-3.2-1b}
for what in record behave; do
  for m in $MODELS; do OMP_NUM_THREADS=${THREADS:-4} $PY -m llm_maze.cli "$what" "$m" "$split"; done
done
PY=$PY scripts/gcml_maps.sh "$split"
OMP_NUM_THREADS=1 $PY -m llm_maze.gcml_records "$split" "${WORKERS:-4}"
$PY -m llm_maze.analyze "$split"
