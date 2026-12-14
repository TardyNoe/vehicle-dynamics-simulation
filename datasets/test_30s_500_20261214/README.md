# 30-second test drives

This standalone test set contains 500 continuous BMW E90 simulations with 1,500 rows per file (750,000 measurements). Each drive starts at rest after two seconds of suspension settling. The simulator advances at 500 Hz and records every tenth step. The first timestamp is 0.00 s and the last is 29.98 s. There is no state reset during a drive.

The ten families are long sweeps, repeated stops, linked hairpins, repeated avoidance, coasting and recovery, variable slalom, brake release into turns, lifting off in corners, stepped throttle, and complex bends. Each family has 50 variants with changes in steering direction, amplitude, timing and pedal pressure. These are variations of scripted maneuvers on a flat 3 km × 3 km surface with friction 0.9.

The CSV columns match the ten-second batches. Positive steering is left. Throttle and brake range from 0 to 1. Position is in metres, speed in m/s, roll and pitch in radians, and body yaw rate in rad/s. Body X points forward and Y points left.

Use the local manifest for this test set. The parent training manifest still indexes the original 1,100 ten-second drives. The existing NumPy training loader checks for 500 samples. For full-horizon evaluation use all 1,500 samples and initialize the model only once per drive.

To regenerate, copy the source directory into an empty folder and run `python source/run_batch.py` from there with the PyChrono simulator environment. The script runs eight workers and reuses existing CSVs. The manifest includes per-file SHA-256 checksums of the original bytes with CRLF line endings.
