# Causal transformer

These are the first transformer runs. The final transformer, trained for 200 epochs on all four BMW groups, is in [`../report_runs/tf40_200`](../report_runs/README.md).

A transformer counterpart of the LSTM, using the same protocol: one measured initial state, then driver commands only.

Each of the 4 layers (64 units, 4 heads) attends to the last 5 seconds of commands through a causal sliding window with rotary position embeddings. Each layer also corrects the state derivative. The integrated state is passed to the next layer, so all time steps are trained in parallel.

## Results

Mean endpoint error on held-out drives:

| Model | 10 s (176 drives) | 30 s (80 drives) |
| --- | ---: | ---: |
| LSTM v2 | 1.98 m | 47.3 m |
| Transformer, trained on 10 s drives | **1.61 m** | 139.3 m |
| LSTM, fine-tuned on 10 s + 30 s drives | 2.33 m | **15.8 m** |
| Transformer, fine-tuned on 10 s + 30 s drives | 2.11 m | 32.0 m |

- The transformer is more accurate at the trained length but drifts more on long drives.
- The mixed runs are preliminary and unequal: the LSTM checkpoint is from epoch 15 of a run planned for 80, and the transformer checkpoint is from a 2-epoch run.
- The transformer has 203,028 parameters and the LSTM 19,781, so this is not a pure architecture comparison.
- For the mixed runs, each 30 s family is split 35 / 7 / 8 into training, validation and test. Only those 80 test drives remain held out.

## Reproduce

From the repository root:

```sh
python -m pip install -r learning/requirements-transformer.txt
python -m unittest discover -s learning -p "test_*.py"
python learning/train_transformer.py --dataset datasets --output learning/runs/transformer --epochs 150
python learning/evaluate_transformer.py --run learning/runs/transformer
python learning/train_mixed.py --model lstm --output learning/runs/lstm_mixed --epochs 80
python learning/train_mixed.py --model transformer --output learning/runs/transformer_mixed --epochs 80
```

`evaluate_mixed.py` compares the checkpoints stored in this repository.
