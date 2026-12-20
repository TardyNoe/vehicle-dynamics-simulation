# Report experiments

Checkpoints and results behind the tables of the project report. Every model sees one measured initial state, then driver commands only. The final displacement error (FDE) is the distance between the predicted and true final positions, averaged over the test drives.

All BMW runs use the same fixed splits: 10 s and 30 s drives as in `train_mixed.py` (seed 42), and the two 40 s groups from the `split.json` shipped with each dataset (`data40.py`).

Run every command from the repository root. Training scripts write to the `--output` folder; the evaluation scripts read the checkpoints in this folder.

## Final results

Test FDE in meters, models trained on all four BMW groups (`experiments_40s.json`):

| Model | Folder | 10 s | 30 s | 40 s | 40 s comb. |
| --- | --- | ---: | ---: | ---: | ---: |
| LSTM, 64 units, mean of 3 seeds | `l64_40_s42`, `l64_40_s1`, `l64_40_s2` | 1.70 | 7.93 | 11.52 | 34.47 |
| LSTM, 128 units, mean of 3 seeds | `l128_40_s42`, `l128_40_s1`, `l128_40_s2` | 1.63 | 7.75 | 11.22 | 33.77 |
| Transformer, 200 epochs | `tf40_200` | 1.61 | 8.42 | 13.47 | 48.34 |
| LSTM 64, average of the 3 seeds' predictions | | 1.53 | 7.21 | 10.56 | 31.78 |

```sh
python learning/train_lstm40.py --output learning/runs/l64_40_s42 --seed 42      # also --seed 1 and 2
python learning/train_lstm40.py --output learning/runs/l128_40_s42 --hidden 128 --seed 42
python learning/train_tf40.py --output learning/runs/tf40_200 --epochs 200
python learning/eval40.py      # writes experiments_40s.json, with paired bootstrap tests
```

## Ablation: length of the training drives

`eval40.py` also evaluates the models trained without 40 s drives: `lstm_full` (LSTM, 10 s and 30 s, 80 epochs) and `plain_200` (transformer, 10 s and 30 s, 200 epochs). The 10 s-only models are `../trained_v2` and `../trained_transformer`.

```sh
python learning/train_mixed.py --model lstm --output learning/runs/lstm_full --epochs 80
python learning/train_crops.py --output learning/runs/plain_200 --epochs 200
```

## Other ablations (10 s and 30 s drives only)

Results in `lstm_experiments.json` and `final_comparison.json`.

| Variant | Folder | Command |
| --- | --- | --- |
| LSTM, 80 epochs (baseline) | `lstm_full` | see above |
| LSTM, 200 epochs | `lstm_200` | `train_lstm_exp.py --epochs 200` |
| LSTM, state noise 0.03 / 0.10 / 0.20 | `lstm_noise03`, `lstm_noise10`, `lstm_noise20` | `train_lstm_exp.py --noise 0.03` |
| LSTM, noise 0.10, 200 epochs | `lstm_noise10_200` | `train_lstm_exp.py --noise 0.10 --epochs 200` |
| LSTM, other seeds (ensemble of 5 with the baseline) | `lstm_s1` to `lstm_s4` | `train_lstm_exp.py --seed 1` |
| Transformer, 80 epochs | `plain` | `train_crops.py` |
| + random crops | `crop` | `train_crops.py --crop 0.5` |
| + left-right mirroring | `mirror` | `train_crops.py --mirror 0.5` |
| + crops and mirroring | `crop_mirror` | `train_crops.py --crop 0.5 --mirror 0.5` |
| Transformer, 200 epochs (+ crops) | `plain_200`, `crop_200` | `train_crops.py --epochs 200 [--crop 0.5]` |

```sh
python learning/eval_lstm_exp.py       # LSTM ablations, writes lstm_experiments.json
python learning/final_eval.py          # transformer ablations, writes final_comparison.json
python learning/evaluate_chunked.py    # transformer restarted from its own state every few seconds
```

## Loss ablation

32 epochs on all four BMW groups, with and without window terms on the heading and forward distance errors (`loss_ablation.json`). `loss_start_40s.npz` and `loss_start_mixed.npz` are the two starting checkpoints, from earlier exploratory runs.

| Variant | Folder | 10 s | 30 s | 40 s | 40 s comb. |
| --- | --- | ---: | ---: | ---: | ---: |
| Control | `loss_control` | 2.27 | 11.85 | 17.31 | 66.37 |
| Window terms (0.05 / 0.06) | `loss_heading_distance` | 2.33 | 12.33 | 18.88 | 62.36 |
| Stronger window terms (0.40 / 0.25) | `loss_stronger_window_loss` | 2.32 | 11.62 | 19.64 | 62.13 |
| Window terms, other start | `loss_heading_distance_mixed_start` | 2.30 | 11.22 | 17.38 | 66.09 |

```sh
python learning/train_loss_ablation.py control      # or heading_distance, stronger_window_loss, heading_distance_mixed_start
python learning/eval_loss_ablation.py
```

## Transfer to the UAZ bus

LSTM error in meters after 10, 20 and 30 s on the 20 bus test drives (`bus_transfer.json`). The selected model starts from `loss_stronger_window_loss` and is fine-tuned on the 70 training drives.

| Model | Folder | 10 s | 20 s | 30 s |
| --- | --- | ---: | ---: | ---: |
| BMW model, not adapted | `loss_heading_distance_mixed_start` | 39.15 | 97.52 | 135.87 |
| Bus only, from scratch | `bus_scratch` | 7.66 | 9.97 | 14.38 |
| Fine-tuned, earlier BMW model | `bus_previous_transfer` | 3.85 | 7.27 | 12.44 |
| Fine-tuned, original loss | `bus_original_loss` | 3.76 | 7.72 | 10.38 |
| Fine-tuned, window loss | `bus_window_loss` | 4.34 | 8.38 | 11.54 |
| **Fine-tuned, selected on validation** | `bus_alternate_bmw_start` | **4.65** | **6.74** | **9.14** |

```sh
python learning/train_bus_lstm.py alternate_bmw_start       # or original_loss, window_loss
python learning/train_bus_scratch.py --dataset Bus_dataset --output learning/runs/bus_scratch \
  --hidden 64 --feedback --lr 0.0015 --drift-weight 0.15 --epochs 150
python learning/eval_bus_lstm.py
```

`bus_previous_transfer` was fine-tuned from an earlier BMW checkpoint with the same trainer as `bus_scratch` (learning rate 0.0004). The transformer bus results in `../trained_bus` come from separate, shorter runs and are not part of the report.

## Maneuver families held out

`family_holdout` was trained without some maneuver families and `family_control` with all of them, under the same settings. `holdout.json` compares them on the reserved families and on the others. These two runs come from an earlier exploratory training script that is not included here; the reserved families are listed in `holdout.json`.

## Speed

See [`benchmark/`](../../benchmark/).
