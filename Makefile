# make help            what each target does
SHELL := /bin/bash
PYTHON ?= python3
VENV ?= .venv
PY := $(VENV)/bin/python
MODEL ?= llama-3.2-1b
MAZE ?= 1000
WORKERS ?= 4
RUNS ?= artifacts/runs
export PYTHONPATH := src
export PYTHONWARNINGS := ignore
export OMP_NUM_THREADS ?= 4
export LLM_MAZE_RUNS := $(RUNS)

.PHONY: help setup setup-models test verify verify-maps app-test models check-model pilot main compare outputs all

help:            ## show this list
	@grep -E '^[a-z-]+: .*##' $(MAKEFILE_LIST) | sed -E 's/:[^#]*## /\t/' | expand -t 16

setup:           ## install what the quick check needs (about 1 minute)
	@$(PYTHON) -c "import sys; sys.exit(sys.version_info < (3, 12) and 'Python 3.12 or newer is needed, for example: make setup PYTHON=python3.13')"
	$(PYTHON) -m venv $(VENV) && $(VENV)/bin/pip install -q -r requirements/quick.txt

setup-models: setup ## also install what the language models need (several GB)
	$(VENV)/bin/pip install -q -r requirements/models.txt

test: ## unit and regression tests (no model weights)
	$(PY) -m pytest -q

verify: ## recompute the published numbers from the stored raw records (about 3 minutes)
	$(PY) -m llm_maze.verify

verify-maps: ## the same, and train the GCML maps again (about 20 minutes more)
	WORKERS=$(WORKERS) scripts/gcml_maps.sh exploratory
	WORKERS=$(WORKERS) scripts/gcml_maps.sh confirmatory
	$(PY) -m llm_maze.verify --gcml-maps

app-test: ## open every tab of the app in Chrome (needs Node; CHROME=/path/to/chrome)
	cd app && npm ci --silent && node tests/app.test.mjs

models: ## download and convert the four models (18 GB, checked by checksum)
	$(PY) scripts/fetch_models.py

check-model: ## run MODEL (llama-3.2-1b) on MAZE (1000) and compare with the stored records (about 4 minutes)
	$(PY) scripts/check_model.py $(MODEL) $(MAZE)

pilot: ## rerun the 3 pilot mazes (about 1.5 hours)
	scripts/run_split.sh exploratory
	$(PY) scripts/fit_probes.py
	-$(PY) -m llm_maze.compare exploratory

main: ## rerun the 10 test mazes (about 6 hours)
	scripts/run_split.sh confirmatory

compare: ## compare a finished rerun with the stored results
	-$(PY) -m llm_maze.compare exploratory
	-$(PY) -m llm_maze.compare confirmatory

outputs: ## write REPORT.md and the app page from RUNS (default: your rerun)
	$(PY) -m llm_maze.report && $(PY) -m llm_maze.bundle && $(PY) app/build.py

all: ## everything from nothing: setup, models, pilot, main run, comparison, report and app
	$(MAKE) setup-models && $(MAKE) test && $(MAKE) models && $(MAKE) pilot && $(MAKE) main && $(MAKE) compare && $(MAKE) outputs
