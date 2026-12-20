# LSTM v2

The 64-unit LSTM was fine-tuned for 80 epochs from an earlier checkpoint trained on the first 600 runs. The combined dataset contains 770 training, 154 validation and 176 test episodes. The original episode assignments are preserved. Validation performance selected epoch 80.

The model receives one initial measurement followed by driver commands and its own predictions. We integrate both five-state trajectories with the same flat-road kinematics. Mean endpoint error measures how far apart the cars finish after ten seconds.

| Held-out runs | Original | Fine-tuned |
| --- | ---: | ---: |
| Original 96 | 1.06 m | 1.09 m |
| New 80 | 13.98 m | 3.06 m |
| All 176 | 6.94 m | 1.98 m |

Across all 176 runs, mean position error over the full trajectory fell from 2.04 m to 0.99 m. The largest remaining endpoint error was 14.63 m during trail braking. See [both models](comparison.json), [per-run errors](episode_metrics.json) and [trajectory plots](test_trajectories.png).

## Replay the five GIF examples

From the repository root, install the viewer dependencies and run

```sh
python -m pip install -r viz/requirements.txt
python viz/compare_lstm.py --examples learning/trained_v2/examples --autoplay --start-case 0
```

The [gallery](gallery/) uses the five matched CSV pairs in [examples](examples/). The viewer orders them by final position error. Use N and P to switch cases.

## Reproduce the training and comparison

Run from the repository root. The first checkpoint comes from training on `datasets/batch_600_20261208_01` as described in [learning/README.md](../README.md).

```sh
python -m pip install -r learning/requirements.txt
python learning/train_numpy.py --dataset datasets --output learning/runs/v2 --epochs 80 --hidden 64 --feedback --seed 42 --lr 0.0003 --resume path/to/first_checkpoint.npz
python learning/evaluate_numpy.py --dataset datasets --run learning/runs/v2
```
