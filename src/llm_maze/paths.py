"""Where things live. Two environment variables move the bulky parts:

LLM_MAZE_RUNS    run folder (default artifacts/runs; reference/runs holds the stored results of v1.0.0)
LLM_MAZE_MODELS  model weights (default models/)"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .config import LLMConfig, config_hash

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "reference"
PROBES = ROOT / "prereg" / "probes"          # frozen with the predictions; refits go to artifacts/probes
MODEL_DIR = Path(os.environ.get("LLM_MAZE_MODELS", ROOT / "models"))


def runs_root() -> Path:
    return Path(os.environ.get("LLM_MAZE_RUNS", ROOT / "artifacts" / "runs"))


def split_dir(cfg: LLMConfig) -> Path:
    return runs_root() / f"{cfg.split}-{config_hash(cfg)}"


def run_dir(cfg: LLMConfig, model: str) -> Path:
    return split_dir(cfg) / model


def model_sources() -> list[dict]:
    return json.loads((ROOT / "models.lock.json").read_text())["models"]
