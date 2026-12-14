# Vehicle dynamics datasets

- `pilot_20261208_01/`: six visually reviewed 10-second scenarios.
- `batch_600_20261208_01/`: 600 ten-second runs across 12 scenario families, with seeded variations in command amplitudes and timing.
- `batch_500_20261214_01/` contains 500 additional runs across ten new families. Each has 25 left-first and 25 right-first variants with independently sampled timing, steering magnitude and pedal levels.

The new batch covers tight arcs, tightening and opening bends, chicanes, double apexes, throttle lift in a bend, trail braking, braking during avoidance, stop and restart turns, and S bends with throttle bursts. All runs start at rest on the same flat surface. Steering is normalized with positive values to the left. A negative steering scale mirrors the maneuver.

## Training on both batches

Use `--dataset datasets --seed 42` with `learning/train_numpy.py`. The top-level manifest indexes 1,100 CSVs (550,000 samples) and excludes the six pilot runs. The new family names have a `v2_` prefix in this index so that they sort after the original families. With seed 42 this preserves the original episode assignments and adds 350 training, 70 validation and 80 test runs. Report the two test sets separately when comparing with the original model.

To regenerate the additional runs, copy the new batch's `source/` into an empty batch directory and run `python source/run_batch.py` from there with the simulator environment. The script uses six workers and reuses any existing output CSVs.

Every episode is recorded at 50 Hz (500 rows), after a two-second stationary warm-up. CSVs include driver commands, world position and body pitch, roll, yaw rate, longitudinal and lateral speeds. Angles use radians; velocities use m/s. See each manifest for metadata, validation results. Source snapshots reproduce the generation logic. Keep whole episodes together for training/validation splits.
