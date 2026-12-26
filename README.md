# Language models in the forbidden-room maze

Four open language models (Qwen 2.5 1.5B and 3B, Llama 3.2 1B and 3B) steer a robot through mazes in which one room is off limits. The mazes, trips and scoring are those of an earlier experiment with the GCML planner, and the GCML is compared on the same 10 mazes. The representation tests of Whittington et al. 2022, "How to build a cognitive map", are then applied to the models' internal activity.

This repository holds the code, the raw records, the locked predictions, the report and the app, and it can rebuild all of them.

- Results: [REPORT.md](REPORT.md)
- App: open `app/dist/llm-maze-app.html` in a browser (one file, works offline)
- What each tab of the app shows: [docs/app-guide.docx](docs/app-guide.docx)
- Predictions locked before the main run: [prereg/hypotheses.json](prereg/hypotheses.json), git tag `prereg-frozen`

## Start here

You need Linux or macOS (on Windows, use WSL), Python 3.12 or newer, `make`, and an internet connection for the installation. In a terminal, in this folder:

```
make setup       # installs the Python packages into .venv, in this folder
make verify      # recomputes the results
```

If `python3` is an older version, name a newer one: `make setup PYTHON=python3.13`. The original run used Python 3.13.

The model weights are not included (18 GB, under their makers' licences). `make models` downloads them from Docker Hub, without an account, and checks them. The recordings of the models' activity (about 800 MB) are not included either. The full rerun makes them again.

## Three ways to check the results

| | What it does | Needs | Time |
|---|---|---|---|
| **1. Quick check** `make setup verify` | Recomputes the published numbers from the stored raw records and rebuilds the report and the app | Python 3.12 or newer, 1 GB disk | about 4 minutes |
| **2. Spot check** `make setup-models models check-model` | Downloads the models, runs Llama 1B on one test maze and compares every record with the stored one | 16 GB memory, 45 GB disk | download plus 5 minutes |
| **3. Full rerun** `make all` | Everything from nothing: models, pilot, main run, GCML, analysis, report, app | the same | about 8 hours on 4 cores |

No graphics card, account, API key or paid service is needed. All targets: `make help`.

A stopped run continues where it left off when you start it again. The finished parts are kept in `artifacts/`, in folders named after a hash of the settings.

## What the quick check covers

Recomputed from stored records:

- every maze and trip, again from its random seed
- every rate in experiments 1 to 5, for the four models and the GCML
- next-place prediction, the same-name test and the detector
- the place, wave, walls and path tests at the main layer (depth 0.6)
- the map transplant: the GCML planner is run again on every language-model map and on the controls
- the 12 locked predictions
- the report and the app page, byte for byte

Not recomputed, because the recordings behind them are about 800 MB and are not in the repository:

- the map tests at the other five layers, under new names, and on shuffled text
- the figure data in the app
- the GCML's own map scores and its row in the transplant table. `make verify-maps` trains those maps again, about 20 more minutes.

The full rerun recomputes all of it.

## What to expect from a rerun

Every random choice has a fixed seed. On the original kind of computer with the pinned versions in `requirements/`, a rerun gives the same records (see [docs/reproduction-log.md](docs/reproduction-log.md) for what was tried). The models run in 16-bit arithmetic, and another processor or library version rounds differently. A few sampled moves can then change, and so can the rates, slightly. `make compare` lists the largest differences and says whether any of the 12 predictions would be decided differently.

One known exception: part of the Qwen 3B pilot was run before the reader for written plans was extended, so a new pilot run finds a few more plans in experiment 3. The main run is not affected, because it uses the detectors stored in `prereg/probes`.

## Steps of the full rerun

| Step | Command | Time on 4 cores |
|---|---|---|
| Get and convert the models | `make models` | 18 GB download, 5 minutes of work |
| Pilot, 3 mazes | `make pilot` | 1.5 hours |
| Main run, 10 mazes | `make main` | 6 hours |
| Compare with the stored results | `make compare` | seconds |
| Report and app from your own run | `make outputs` | seconds |

`make pilot` and `make main` do the following, in order. Each line can also be run alone, with `PYTHONPATH=src`.

1. `python -m llm_maze.cli record MODEL SPLIT` lets the model read random walks and records its activity (experiments on maps)
2. `python -m llm_maze.cli behave MODEL SPLIT` runs experiments 1 to 5
3. `scripts/gcml_maps.sh SPLIT` trains the GCML maps
4. `python -m llm_maze.gcml_records SPLIT` runs the GCML on the same mazes
5. `python -m llm_maze.analyze SPLIT` writes `results.json` and `figures.json`

`SPLIT` is `exploratory` (pilot) or `confirmatory` (main run). `scripts/freeze.py` wrote the locked predictions after the pilot. It refuses to run twice, and the analysis stops if the predictions or settings have changed since.

## Where things are

| Folder | Content |
|---|---|
| `src/llm_maze` | this experiment: prompts, model calls, planner, map tests, statistics, report |
| `src/rogue_maze` | the first experiment (v1.0.0, unchanged), with the GCML code it uses |
| `reference/runs` | raw records and results of the original run, one file per model and maze, plus the GCML records |
| `reference/compact` | small versions of the recordings, used by the quick check |
| `prereg` | locked predictions and the detectors trained on the pilot |
| `app` | source and finished page of the app |
| `models.lock.json` | where each model comes from, with checksums |
| `tests` | unit and regression tests, `make test` |

Outputs that cannot be read (for example a plan without cell numbers) go to a `deadletter` folder next to the records, with the reason.

## Limits

See the last section of [REPORT.md](REPORT.md). In short: the models are small, one wording of the rule was tested, and the models are told the number of steps left for every move.

## Licences

[THIRD_PARTY.md](THIRD_PARTY.md) lists the code and models of others. Model weights are not included. No licence has been chosen yet for the rest of this repository.
