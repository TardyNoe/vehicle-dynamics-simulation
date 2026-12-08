# Selected LSTM checkpoint and evaluation

`best.npz` is the frozen 64-unit, 19,781-parameter state-feedback LSTM selected
at epoch 275 using validation trajectory error. It includes normalization and
model configuration and is loaded with NumPy `allow_pickle=False`.

The dataset split is 420 train, 84 validation and 96 test episodes. The final
test trajectories use only the measured initial state followed by commands and
the model's own predicted states, without ground-truth resets.

| Test metric | Result |
|---|---:|
| Average displacement error | 0.358 m |
| Mean final displacement error | 1.062 m |
| Median final displacement error | 0.635 m |
| 95th-percentile final displacement error | 2.766 m |
| Worst final displacement error | 9.572 m |

Results apply to ten-second simulated BMW E90 runs from rest on one flat road.
Some runs still accumulate substantial drift. They do not establish longer-horizon,
new-vehicle or new-surface generalization.

- `metrics.json`: aggregate and per-family metrics, causality and streaming checks.
- `episode_metrics.json`: metrics for all 96 held-out runs.
- `split.json`: explicit file membership for train, validation and test.
- `history.json`: the selected training experiment's validation history.
- `model_card.json`: checkpoint hash, architecture and scope.
- `test_trajectories.png`: examples spanning the error distribution.
- `worst_episode_states.png`: state traces of the worst test case.
- `benchmark.json`: model-only CPU streaming benchmark.

The five state fields use radians, radians/second and metres/second. Axes are
X forward, Y left, Z up. Positive roll raises the left side; positive pitch lowers
the nose. The trajectory comparison uses identical flat-road integration on both
sides, not recorded world positions.

The frozen v1 weights were trained before a small horizontal tilt-projection
correction. Evaluation metrics were recomputed with the exact inversion and match
the comparison viewer. Current training code includes this correction.

See [the learning instructions](../README.md) to train, evaluate or predict, and
run `python viz/compare_lstm.py --examples learning/examples --autoplay` from the
repository root to inspect thirteen comparisons.
