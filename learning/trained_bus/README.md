# Transfer to the UAZ Bus

These are early transfer runs, started from short BMW checkpoints. The LSTM transfer reported in the project report is in [`../report_runs/`](../report_runs/README.md#transfer-to-the-uaz-bus).

Both models on the 20 held-out 30-second drives of `Bus_dataset/split.json` (70 training, 10 validation). Each rollout uses one measured initial state, then driver commands only.

| Model | Mean path error | Mean endpoint error |
| --- | ---: | ---: |
| LSTM, BMW only | 67.88 m | 135.89 m |
| LSTM, bus only | 8.37 m | 12.02 m |
| LSTM, BMW then fine-tuned on the bus | 4.26 m | 8.65 m |
| Transformer, BMW only | 69.46 m | 123.56 m |
| Transformer, bus only | 6.17 m | 8.70 m |
| Transformer, BMW then fine-tuned on the bus | **3.74 m** | **7.13 m** |

Every bus run used 150 epochs at learning rates 0.002 and 0.0005, with the rate and epoch chosen on validation. See [comparison.json](comparison.json) for confidence intervals and per-scenario errors, and [error_over_time.png](error_over_time.png).

## Limitations

- There are 20 test drives and one training seed. The gap between the two fine-tuned models is within the uncertainty.
- The BMW starting checkpoints come from short, unequal mixed 10 s / 30 s runs (LSTM 15 epochs, transformer 2).
- The transformer has about ten times more parameters than the LSTM.

## Reproduce

```sh
python learning/train_bus.py      # run again to resume after an interruption
python learning/evaluate_bus.py
```
