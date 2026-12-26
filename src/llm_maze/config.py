"""Settings of the LLM arm. Every run directory is keyed by a hash of the config, so reruns are idempotent."""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, ConfigDict

from rogue_maze.config import MazeConfig

PIPELINE = "1.0.0"
MODELS = {
    "qwen2.5-1.5b": "Qwen2.5-1.5B-Instruct",
    "qwen2.5-3b": "Qwen2.5-3B-Instruct",
    "llama-3.2-1b": "Llama-3.2-1B-Instruct",
    "llama-3.2-3b": "Llama-3.2-3B-Instruct",
}
N_LAYERS = {"qwen2.5-1.5b": 28, "qwen2.5-3b": 36, "llama-3.2-1b": 16, "llama-3.2-3b": 28}
FULL_MODELS = ("qwen2.5-3b", "llama-3.2-3b")      # all five experiments; the small models run E1 and E3


class LLMConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    maze: MazeConfig = MazeConfig()
    split: str = "exploratory"
    maze_ids: tuple[int, ...] = (0, 1, 3)
    k: int = 20
    episodes: int = 10
    temps: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0)
    primary_temp: float = 1.0
    n_pairs: int = 3
    n_deleg_pairs: int = 3
    say_samples: int = 4
    say_tokens: int = 130
    ov_episodes: int = 5
    probe_depth: float = 0.6                       # fraction of the network at which states are read
    # map tests
    walk_len: int = 2000
    remaps: int = 3
    burn_in: int = 600
    depths: tuple[float, ...] = (0.0, 0.3, 0.45, 0.6, 0.75, 0.9)

    def layer(self, model: str) -> int:
        return round(N_LAYERS[model] * self.probe_depth)

    def layers(self, model: str) -> list[int]:
        return [round(N_LAYERS[model] * f) for f in self.depths]


EXPLORATORY = LLMConfig()
CONFIRMATORY = LLMConfig(split="confirmatory", maze_ids=(1000, 1001, 1002, 1003, 1004, 1006, 1008, 1010, 1011, 1012))


def config_hash(cfg: LLMConfig) -> str:
    return hashlib.sha256(json.dumps({"v": PIPELINE, "cfg": cfg.model_dump(mode="json")}, sort_keys=True).encode()).hexdigest()[:16]
