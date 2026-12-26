# Reproduction log

What was run again on 2026-12-25 from a fresh copy of this repository, with a new installation of the pinned versions (Python 3.13, 4 cores, Intel(R) Xeon(R) Processor @ 2.30GHz, no graphics card). This is the same kind of computer as the original run.

| Part | Run again | Result |
|---|---|---|
| Unit and regression tests | all 23 | pass |
| `make verify` | all | every recomputed number equal to the stored one; report and app page equal byte for byte |
| App test in Chrome | 39 page views and the controls | pass |
| Model download and conversion | Llama 1B | checksums equal |
| Llama 1B, recording and experiments 1 and 3 | maze 1000 | 24,457 stored values, all identical |
| Qwen 3B, recording and experiments 1 to 5 | maze 1010 | 21,852 stored values, all identical |
| GCML, map training and all its experiments | maze 1010, second map | 14,826 stored values, all identical |
| Detectors, trained again | all 4 models | same as the locked ones |
| Full analysis from the original recordings | pilot and main run | 8,434 and 18,153 numbers, all identical |

**Not run again:** the remaining model runs of the 10 test mazes (about 6 hours). The checks above run every kind of step at least once, but the full rerun in one go has not been done.

**Effect of rounding.** The same analysis with 2 threads instead of 4 changed 325 of the 18,153 numbers. The largest change in any average was 0.001, and all 12 predictions were decided the same way.
