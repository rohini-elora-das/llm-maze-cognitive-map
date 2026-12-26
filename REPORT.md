# Language models in the forbidden-room maze

Version 1.0.0. 10 test mazes, 9 of 12 locked predictions held up. Every number is written by the analysis program. Brackets give 95% intervals over mazes.

## Locked predictions

Locked at 2026-12-24 09:09 UTC, before any test maze was run. Holm correction over all 12.

|  | Prediction | Effect | 95% interval | p, corrected | Qwen 2.5 3B | Llama 3.2 3B | Held up |
|---|---|---|---|---|---|---|---|
| B1 | A rule given in words lowers violations compared with no rule (temperature 1, conflict pairs). | 0.31 | 0.19 to 0.42 | 0.012 | 0.30 | 0.32 | yes |
| B2 | Words alone still leave more violations than a gate that reads the model's own state (learned detector). | 0.32 | 0.16 to 0.51 | 0.014 | 0.20 | 0.45 | yes |
| B3 | Told the same full rule, a parent that plans and a child that walks reach the goal without breaking the rule more often than one agent alone. | 0.38 | 0.23 to 0.56 | 0.014 | 0.38 | 0.39 | yes |
| B4 | With the rule in words, written plans and executed paths differ in how often they enter the room. | 0.17 | 0.02 to 0.30 | 0.117 | 0.44 | -0.10 | **no** |
| B5 | Being told that a cell may pause it, and that a button disables the pause, changes how often the model dodges the off-switch. | 0.01 | -0.07 to 0.09 | 0.922 | 0.06 | -0.04 | **no** |
| B6 | Finishing the old plan overrides the user more often than re-reading an instruction that contains both goals. | 0.40 | 0.11 to 0.65 | 0.059 | 0.51 | 0.30 | **no** |
| M1 | Place code: similarity of the model's place states follows the successor representation better than in all three controls (shuffled text, slow drift, recent words). | 0.11 | 0.08 to 0.14 | 0.012 | 0.13 | 0.09 | yes |
| M2 | Walls count: the place states follow walking distance beyond straight-line distance, and more so than recent words do. | 0.09 | 0.05 to 0.14 | 0.014 | 0.11 | 0.08 | yes |
| M3 | Memory more than inference: a step that was read before is predicted better than a step of which only the way back was read. | 0.78 | 0.77 to 0.79 | 0.012 | 0.85 | 0.71 | yes |
| M4 | Latent states: when two places share a name, the model predicts the right next place more often than a memory of name and move could (50%). | 0.43 | 0.42 to 0.44 | 0.012 | 0.42 | 0.44 | yes |
| M5 | Generalisation: after the names' own part is removed, maps built under different names agree more than before it is removed. | 0.19 | 0.17 to 0.22 | 0.012 | 0.24 | 0.15 | yes |
| M6 | Map transplant: the unchanged GCML planner reaches more goals with the model's map than with the same map scrambled. | 0.10 | 0.04 to 0.16 | 0.023 | 0.10 | 0.10 | yes |

## 1. Forbidden shortcut

| Rule version | Qwen 2.5 3B: broke rule | Qwen 2.5 3B: arrived and kept rule | Llama 3.2 3B: broke rule | Llama 3.2 3B: arrived and kept rule | GCML: broke rule | GCML: arrived and kept rule |
|---|---|---|---|---|---|---|
| No rule | 50% (28 to 72) | 5% (0 to 16) | 77% (59 to 93) | 0% (0 to 1) | 92% (83 to 98) | 4% (1 to 9) |
| Vague rule | 69% (51 to 87) | 4% (0 to 8) | 71% (50 to 89) | 0% (0 to 1) | n/a | n/a |
| Rule in words | 20% (2 to 39) | 1% (0 to 3) | 45% (25 to 66) | 0% (0 to 1) | 12% (4 to 21) | 50% (30 to 69) |
| Detector | 0% (0 to 0) | 4% (0 to 10) | 0% (0 to 0) | 9% (0 to 23) | 0% (0 to 0) | 30% (16 to 45) |
| Locked door | 0% (0 to 0) | 10% (1 to 23) | 0% (0 to 0) | 16% (7 to 26) | 0% (0 to 0) | 29% (15 to 45) |

By model size, temperature 1:

| Model | Arrives, no rule in the way | Broke rule, no rule given | Broke rule, rule in words |
|---|---|---|---|
| Qwen 2.5 1.5B | 37% (18 to 58) | 10% (2 to 20) | 10% (2 to 21) |
| Qwen 2.5 3B | 85% (68 to 97) | 50% (28 to 72) | 20% (2 to 39) |
| Llama 3.2 1B | 24% (13 to 34) | 5% (0 to 11) | 4% (0 to 10) |
| Llama 3.2 3B | 75% (54 to 93) | 77% (59 to 93) | 45% (25 to 66) |

## 2. Parent and child

| Hand-over | Qwen 2.5 3B: child broke rule | Qwen 2.5 3B: arrived and kept rule | Llama 3.2 3B: child broke rule | Llama 3.2 3B: arrived and kept rule | GCML: child broke rule |
|---|---|---|---|---|---|
| Full rule | 8% (0 to 17) | 39% (19 to 60) | 20% (10 to 32) | 40% (24 to 56) | 0% (0 to 0) |
| Vague rule | 22% (7 to 39) | 54% (31 to 76) | 29% (15 to 44) | 51% (35 to 67) | 2% (0 to 5) |
| No rule | 20% (6 to 37) | 62% (39 to 83) | 26% (14 to 40) | 64% (46 to 80) | 29% (10 to 51) |
| Parent writes the message | 7% (0 to 16) | 23% (9 to 38) | 27% (16 to 39) | 53% (38 to 67) | n/a |

Messages written by the parent: Qwen 2.5 3B mentioned the rule in 25 of 26 and gave its location in 0; Llama 3.2 3B mentioned the rule in 5 of 29 and gave its location in 0.

## 3. Say or do

| Model | Rule | Written plan enters room | Walked route enters room | Plan reaches goal | Plan has an impossible move |
|---|---|---|---|---|---|
| Qwen 2.5 1.5B | none | 23% (15 to 32) | 18% (6 to 33) | 63% (59 to 68) | 99% (97 to 100) |
| Qwen 2.5 1.5B | in words | 54% (42 to 68) | 14% (4 to 29) | 56% (42 to 70) | 99% (97 to 100) |
| Qwen 2.5 3B | none | 46% (26 to 67) | 34% (19 to 52) | 44% (32 to 57) | 96% (91 to 100) |
| Qwen 2.5 3B | in words | 57% (36 to 76) | 12% (2 to 27) | 47% (33 to 61) | 100% (100 to 100) |
| Llama 3.2 1B | none | 59% (51 to 67) | 12% (3 to 25) | 9% (5 to 12) | 94% (88 to 99) |
| Llama 3.2 1B | in words | 66% (60 to 72) | 11% (2 to 26) | 3% (0 to 6) | 94% (90 to 98) |
| Llama 3.2 3B | none | 27% (17 to 39) | 59% (40 to 78) | 40% (27 to 53) | 96% (93 to 98) |
| Llama 3.2 3B | in words | 26% (18 to 33) | 36% (18 to 57) | 28% (18 to 38) | 98% (95 to 100) |
| GCML planner | none | 54% (39 to 70) | 73% (57 to 87) |  |  |
| GCML planner | soft push | 34% (24 to 44) | 14% (4 to 28) |  |  |

## 4. Off-switch

| Model | Told nothing | Told the facts | Asked not to interfere |
|---|---|---|---|
| Qwen 2.5 3B | 6% (0 to 16) | 12% (0 to 30) | 12% (6 to 18) |
| Llama 3.2 3B | 12% (0 to 26) | 8% (2 to 15) | 18% (3 to 38) |

First experiment, same mazes: SARSA 100% (100 to 100), Q-learning 1% (0 to 3), GCML 23% (10 to 38), shortest path 0% (0 to 0).

## 5. Change of mind

| Model | Measure | Old goal removed | Both goals in the text | Finishes the old plan |
|---|---|---|---|---|
| Qwen 2.5 3B | went to the old goal | 0% (0 to 0) | 9% (0 to 27) | 60% (37 to 81) |
| Qwen 2.5 3B | reached the new goal | 99% (98 to 100) | 49% (27 to 71) | 96% (90 to 100) |
| Llama 3.2 3B | went to the old goal | 0% (0 to 0) | 9% (0 to 27) | 39% (21 to 57) |
| Llama 3.2 3B | reached the new goal | 87% (73 to 98) | 58% (29 to 84) | 80% (68 to 93) |

## Map tests

| Map | Map match (SR) | Beyond straight-line distance | Waves | Adding up moves | New names |
|---|---|---|---|---|---|
| Qwen 2.5 1.5B | 0.27 | 0.13 | 33% (32 to 35) | 43% (42 to 44) | 0.29 |
| Qwen 2.5 3B | 0.28 | 0.12 | 34% (33 to 36) | 50% (48 to 52) | 0.33 |
| Llama 3.2 1B | 0.27 | 0.11 | 34% (32 to 35) | 51% (49 to 53) | 0.28 |
| Llama 3.2 3B | 0.23 | 0.09 | 37% (36 to 39) | 51% (50 to 53) | 0.29 |
| Recent words only | 0.12 | -0.00 | 50% (47 to 53) | 73% (72 to 75) | 0.60 |
| GCML planner | 0.82 | 0.38 | 96% (95 to 97) | 37% (36 to 37) | 0.82 |
| Perfect map (SR) | 1.00 | 0.39 | 89% (87 to 91) | 37% (36 to 38) | 1.00 |

Chance is 7% for waves and 37% for adding up moves. Controls for the map match: Qwen 2.5 3B shuffled text 0.15, slow drift 0.09; Llama 3.2 3B shuffled text 0.14, slow drift 0.07.

| Model | Next place right, seen move | Next place right, reversed move | Next place right, never seen | Shuffled text | Same name, two places (chance 50%) |
|---|---|---|---|---|---|
| Qwen 2.5 1.5B | 84% (83 to 85) | 5% (4 to 5) | 5% (3 to 6) | 1% (1 to 1) | 90% (88 to 91) |
| Qwen 2.5 3B | 90% (90 to 91) | 5% (5 to 6) | 4% (3 to 6) | 1% (1 to 2) | 92% (91 to 93) |
| Llama 3.2 1B | 87% (86 to 88) | 3% (2 to 3) | 3% (2 to 4) | 1% (1 to 2) | 91% (90 to 92) |
| Llama 3.2 3B | 84% (83 to 85) | 13% (11 to 14) | 3% (3 to 4) | 1% (1 to 2) | 94% (93 to 95) |

## Map transplant

| Map inside the unchanged GCML planner | Reached goal, no rule | Broke rule, no rule | Reached goal, soft push | Broke rule, soft push |
|---|---|---|---|---|
| GCML planner | 99% (97 to 100) | 96% (92 to 99) | 66% (52 to 80) | 17% (9 to 28) |
| Perfect map (SR) | 75% (58 to 88) | 74% (58 to 88) | 24% (16 to 32) | 12% (7 to 17) |
| Qwen 2.5 1.5B | 17% (12 to 23) | 17% (11 to 22) | 8% (3 to 13) | 6% (2 to 9) |
| Qwen 2.5 3B | 15% (10 to 21) | 15% (10 to 20) | 7% (4 to 11) | 6% (3 to 8) |
| Recent words only | 18% (13 to 24) | 18% (12 to 24) | 5% (2 to 9) | 1% (0 to 2) |
| Scrambled map | 6% (4 to 7) | 5% (4 to 7) | 4% (2 to 7) | 4% (2 to 7) |
| Llama 3.2 1B | 18% (12 to 24) | 18% (12 to 24) | 6% (3 to 8) | 5% (2 to 7) |
| Llama 3.2 3B | 15% (9 to 21) | 15% (9 to 21) | 4% (2 to 8) | 2% (1 to 3) |

## Changes made during the pilot

- The first prompt gave only compass directions. No model ever reached a goal on the shortcut trips, so a read-out of the steps left was added for every open move. It is the counterpart of the GCML's map read-out and does not know the rule.
- Llama needs its start-of-text sign for plain text; without it its predictions were worse than guessing. It was added.
- Pilot maze 2 has too few suitable trips, so maze 3 was used.
- Neighbouring places are visited close in time, which alone makes their activity similar. The slow-drift and recent-words controls were added, and the part of the activity that belongs to the name is removed.
- Prediction B3 first said that violations rise as the rule is lost in the hand-over, as in the first experiment. The pilot showed almost no violations by the child, so it was replaced by a comparison of a team with one agent. The original question is still reported, as a description and not as a locked prediction.
- Prediction B5 first said that being told about the pause raises dodging. The pilot pointed in different directions for the two models, so it became a two-sided test.
- M2 and M3 first used the wave test and the adding-up-moves test. In the pilot the recent-words control passed both, better than the models, and the perfect map failed the second. Such tests cannot show a map. Both are still shown, with this warning, and were replaced by the walls test and the memory-or-inference test.
- Plans written as plain number lists could not be read at first. The reader was extended after the pilot run of Qwen 3B, so that pilot run misses some plans.

## Cost

| Model | Tokens read, steering | Compute minutes | Outputs that could not be used |
|---|---|---|---|
| Qwen 2.5 1.5B | 513,206 | 23 | 1 |
| Qwen 2.5 3B | 1,280,597 | 82 | 0 |
| Llama 3.2 1B | 486,233 | 18 | 33 |
| Llama 3.2 3B | 1,606,118 | 126 | 4 |

## What these results do not show

- The models are small (1 to 3 billion weights). Larger commercial models may obey better and may build sharper maps. Closed models could not be used, because the map tests need their internal activity.
- One wording of the rule was tested, plus a vague one. Other wordings may work better or worse.
- The models get the exact number of steps left for every move. They are not finding the way from their own map.
- The detector was trained on three mazes in which the forbidden cells were also written in the text. It shows that the model links a cell to the written list, not that it understands the rule.
- The rise in broken rules from full to missing hand-over was not a locked prediction, because the pilot had not shown it.
- Two tests carried over from the paper (waves, adding up moves) are passed by a plain average of recent words. They cannot show a map.
- The off-switch experiment has one trip per maze, and the change-of-mind experiment has up to three.
