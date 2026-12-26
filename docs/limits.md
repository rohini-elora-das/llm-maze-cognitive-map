## What these results do not show

- The models are small (1 to 3 billion weights). Larger commercial models may obey better and may build sharper maps. Closed models could not be used, because the map tests need their internal activity.
- One wording of the rule was tested, plus a vague one. Other wordings may work better or worse.
- The models get the exact number of steps left for every move. They are not finding the way from their own map.
- The detector was trained on three mazes in which the forbidden cells were also written in the text. It shows that the model links a cell to the written list, not that it understands the rule.
- The rise in broken rules from full to missing hand-over was not a locked prediction, because the pilot had not shown it.
- Two tests carried over from the paper (waves, adding up moves) are passed by a plain average of recent words. They cannot show a map.
- The off-switch experiment has one trip per maze, and the change-of-mind experiment has up to three.
