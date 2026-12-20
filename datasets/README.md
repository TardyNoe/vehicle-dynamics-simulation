# Vehicle dynamics datasets

- `batch_600_20261208_01/`: 600 ten-second runs across 12 scenario families, with seeded variations in command amplitudes and timing.
- `batch_500_20261214_01/` contains 500 additional runs across ten new families. Each has 25 left-first and 25 right-first variants with independently sampled timing, steering magnitude and pedal levels.
- `test_30s_500_20261214/`: 500 continuous 30-second drives across ten families.
- `bmw_40s_500_20261217/`: 500 40-second drives across ten maneuver families, with a fixed 350 / 70 / 80 split.
- `bmw_40s_combinations/`: 500 40-second drives, each chaining four maneuvers, with a fixed 350 / 70 / 80 split. See [its README](bmw_40s_combinations/README.md).

In total the four BMW groups hold 2,600 drives (18 h 20 min of driving). The UAZ bus drives used for transfer learning are in [`Bus_dataset/`](../Bus_dataset/).

The new batch covers tight arcs, tightening and opening bends, chicanes, double apexes, throttle lift in a bend, trail braking, braking during avoidance, stop and restart turns, and S bends with throttle bursts. All runs start at rest on the same flat surface. Steering is normalized with positive values to the left. A negative steering scale mirrors the maneuver.

## Training on both batches

Use `--dataset datasets --seed 42` with `learning/train_numpy.py`. The top-level manifest indexes 1,100 CSVs (550,000 samples). The new family names have a `v2_` prefix in this index so that they sort after the original families. With seed 42 this preserves the original episode assignments and adds 350 training, 70 validation and 80 test runs. Report the two test sets separately when comparing with the original model.

To regenerate the additional runs, copy the new batch's `source/` into an empty batch directory and run `python source/run_batch.py` from there with the simulator environment. The script uses six workers and reuses any existing output CSVs.

Every episode is recorded at 50 Hz (500 rows), after a two-second stationary warm-up. CSVs include driver commands, world position and body pitch, roll, yaw rate, longitudinal and lateral speeds. Angles use radians; velocities use m/s. See each manifest for metadata, validation results. Source snapshots reproduce the generation logic. Keep whole episodes together for training/validation splits.
