# UAZ Bus transfer-learning dataset

100 continuous 30-second PyChrono drives of the UAZ Bus on flat rigid terrain, sampled at 50 Hz. Each CSV has 1,500 rows from 0.00 to 29.98 seconds after two seconds of warm-up. Ten maneuver families have ten variants each, with mirrored steering and seeded changes in command magnitude and timing.

The CSV columns match the BMW dataset. Inputs are throttle, brake, and steering. The learned state consists of body roll, pitch, yaw rate, and forward and lateral speeds. Positions are also recorded for evaluation. The bus uses the PAC02 tires bundled with PyChrono, which fall back to linear vertical stiffness when the tire file omits its load curve.

Use [split.json](split.json) for the transfer-learning comparison. It assigns 70 drives to training, 10 to validation and 20 to testing, with all ten maneuver families represented in each partition. Fine-tune the 30-second BMW checkpoint and train a bus-only baseline on the same training drives. Select checkpoints on validation and compare full 30-second rollouts on the held-out drives. Each rollout should use the measured state once at the start. The original 10-second trainer expects 500 rows, so use a 1,500-row loader and read these split assignments explicitly.

Run `python source/run_batch.py` from this folder in the PyChrono environment to regenerate the dataset. [manifest.json](manifest.json) records the parameters and checksums for every episode.
