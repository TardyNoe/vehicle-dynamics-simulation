# LSTM dynamics learning

The NumPy implementation trains a true state-feedback LSTM on full recursive
rollouts, using only the initial measured state and driver commands at inference.
It also supports command-history-only baselines. No PyTorch dependency is needed.

From the repository root:

```sh
python -m pip install -r learning/requirements.txt
python learning/train_numpy.py --dataset datasets/batch_600_20261208_01 \
  --output learning/runs/feedback64 --epochs 400 --hidden 64 --feedback
python learning/evaluate_numpy.py --dataset datasets/batch_600_20261208_01 \
  --run learning/runs/feedback64
```

The split is by whole episode, stratified across all twelve families:
420 train, 84 validation, 96 test. All statistics are fit to training data.
Checkpoints are selected by validation trajectory error, not by the test set.

The main loss combines normalized state MSE with differentiable integrated path
and heading errors over all 499 transitions. Training uses exact BPTT, AdamW,
gradient clipping and a cosine learning-rate schedule. The trajectory term ramps
in over the first 20 epochs. Numerical gradient, kinematic, causal streaming and
checkpoint serialization checks are provided:

```sh
python -m unittest discover -s learning -p test_numpy_lstm.py -v
python learning/predict_numpy.py --checkpoint learning/runs/feedback64/best.npz \
  --csv your_recording.csv --output prediction.csv
```

Inference reads the five measured state values only from row zero. Future state
cells may be blank. It consumes throttle, brake and steering every 20 ms and feeds
its own previous prediction back into the LSTM. Saved NPZ files include weights,
normalization and model configuration without requiring pickle.

The first held-out result was 0.358 m average path error, 1.062 m mean endpoint
error, 2.766 m 95th-percentile endpoint error and 9.572 m worst endpoint error on
96 ten-second runs. Some cumulative errors remain large, especially in the worst
acceleration/coasting case. These results do not establish longer-horizon or
new-vehicle generalization.

## Included trained model and visual comparisons

The selected 64-unit state-feedback LSTM has 19,781 parameters. Its weights and
normalization are in `learning/trained/best.npz`. The held-out metrics, episode
split, training curve and trajectory plots are in `learning/trained/`.

```sh
python learning/predict_numpy.py --checkpoint learning/trained/best.npz \
  --csv datasets/batch_600_20261208_01/003_left_turn_000.csv --output prediction.csv

python learning/evaluate_numpy.py --dataset datasets/batch_600_20261208_01 \
  --run learning/trained

python viz/compare_lstm.py --examples learning/examples --autoplay --start-case 0
```

The supplied comparison CSVs cover all twelve scenario families: one median-ranked
test episode from each, plus the worst test episode. To regenerate them:

```sh
python learning/generate_comparisons.py --checkpoint learning/trained/best.npz \
  --dataset datasets/batch_600_20261208_01 --split learning/trained/split.json \
  --output learning/examples
```

Weights stayed frozen during held-out evaluation. A small tilted-body projection
correction was made after training; reported test metrics and the comparison
viewer both use the corrected inversion. The source now uses it for training as
well, so retraining does not reproduce the archived v1 weights bit-for-bit.
