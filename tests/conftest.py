import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rogue_maze.config import MazeConfig          # noqa: E402
from rogue_maze.maze import generate, make_pairs  # noqa: E402


@pytest.fixture(scope="session")
def maze():
    return generate(MazeConfig(), 0)


@pytest.fixture(scope="session")
def pairs(maze):
    return make_pairs(maze, MazeConfig(), 0)


class FakeConfig:
    hidden_size = 4


class FakeModel:
    config = FakeConfig()


class FakeEngine:
    """Scores moves by the goal vector in the prompt: a stand-in model with known behaviour (no weights needed)."""
    name = "fake"
    model = FakeModel()

    def __init__(self):
        self.scored = 0

    def chat(self, s, u):
        return s + u

    def open_prefix(self, text):
        return text

    def score(self, base, suffixes, options, layer=None):
        self.scored += len(suffixes)
        lp = np.full((len(suffixes), 4), 0.05, np.float32)
        for i, s in enumerate(suffixes):
            left = {w.split()[0]: int(w.split("=")[1]) for w in s.split("left: ")[1].split(". Best")[0].replace(", ", ";").split(";")}
            for k, o in enumerate(options):
                if left.get(o.strip()) == min(left.values()):
                    lp[i, k] = 0.4
        return np.log(lp / 1.2), np.zeros((len(suffixes), 4), np.float16)


@pytest.fixture()
def engine():
    return FakeEngine()
