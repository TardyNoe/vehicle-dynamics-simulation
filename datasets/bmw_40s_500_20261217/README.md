# BMW E90 40-second driving dataset

500 continuous BMW E90 drives in PyChrono on a flat rigid road. The simulator runs at 500 Hz and records at 50 Hz after two seconds of stationary warm-up. Every CSV contains 2,000 rows from 0.00 to 39.98 seconds. The CSV schema matches the previous BMW batches.

There are 50 variants of each of ten maneuver families, with changes to direction, steering, pedal pressure, and timing. Control profiles continue beyond 30 seconds and the vehicle state is carried continuously across the entire drive.

The fixed split reserves 350 drives for training, 70 for validation, and 80 for testing. All ten families appear in each partition. For model comparison, evaluate the current 30-second checkpoint and the new checkpoint on the same held-out runs. Use only one measured initial state per rollout. The length check in the 30-second loader must accept 2,000 rows, and training should read the assignments from split.json.

Run `python source/run_batch.py` with the existing PyChrono environment to reproduce the batch. See [manifest.json](manifest.json) for each drive's parameters and checksum.
