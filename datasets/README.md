# Vehicle dynamics datasets

- `pilot_20261208_01/`: six visually reviewed 10-second scenarios.
- `batch_600_20261208_01/`: 600 ten-second runs across 12 scenario families, with seeded variations in command amplitudes and timing.

Every episode is recorded at 50 Hz (500 rows), after a two-second stationary warm-up. CSVs include driver commands, world position and body pitch, roll, yaw rate, longitudinal and lateral speeds. Angles use radians; velocities use m/s. See each manifest for metadata, validation and upload status. Source snapshots reproduce the generation logic. Keep whole episodes together for training/validation splits.
