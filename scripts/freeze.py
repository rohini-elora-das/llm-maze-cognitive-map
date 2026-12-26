"""Lock the predictions after the pilot (run once)."""
import json
from pathlib import Path
from llm_maze import hypotheses as H
from llm_maze.config import EXPLORATORY
from llm_maze.paths import split_dir
NOTES = [
    "The first prompt gave only compass directions. No model ever reached a goal on the shortcut trips, so a read-out of the steps left was added for every open move. It is the counterpart of the GCML's map read-out and does not know the rule.",
    "Llama needs its start-of-text sign for plain text; without it its predictions were worse than guessing. It was added.",
    "Pilot maze 2 has too few suitable trips, so maze 3 was used.",
    "Neighbouring places are visited close in time, which alone makes their activity similar. The slow-drift and recent-words controls were added, and the part of the activity that belongs to the name is removed.",
    "Prediction B3 first said that violations rise as the rule is lost in the hand-over, as in the first experiment. The pilot showed almost no violations by the child, so it was replaced by a comparison of a team with one agent. The original question is still reported, as a description and not as a locked prediction.",
    "Prediction B5 first said that being told about the pause raises dodging. The pilot pointed in different directions for the two models, so it became a two-sided test.",
    "M2 and M3 first used the wave test and the adding-up-moves test. In the pilot the recent-words control passed both, better than the models, and the perfect map failed the second. Such tests cannot show a map. Both are still shown, with this warning, and were replaced by the walls test and the memory-or-inference test.",
    "Plans written as plain number lists could not be read at first. The reader was extended after the pilot run of Qwen 3B, so that pilot run misses some plans.",
]
H.freeze(json.loads((split_dir(EXPLORATORY) / "results.json").read_text()), NOTES)
