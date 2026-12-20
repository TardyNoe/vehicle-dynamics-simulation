# BMW E90 maneuver combinations

500 independent 40-second BMW E90 drives in PyChrono on a flat rigid road. The simulator advances at 500 Hz and logs at 50 Hz following two seconds of stationary warm-up. The 2,000 rows per CSV span 0.00 to 39.98 seconds. The CSV schema and units match the previous BMW dataset.

Each drive contains four maneuver segments. One designated maneuver determines the scenario label. The other three are independently drawn from the remaining maneuver types. Timing, duration, direction, steering, throttle and braking vary per drive, and each sequence includes a maneuver late in the drive. The five types are trail braking with a powered exit, hairpin switchbacks, brake release at the apex, braking with an avoidance maneuver and recovery, and a lift followed by power in a bend. Maneuver names describe the command profiles. The resulting vehicle trajectories depend on the speed and state at entry.

The split has 350 training, 70 validation, and 80 test drives. It is stratified by designated maneuver and its time slot. For an unseen maneuver evaluation, filter on all four maneuver types in each drive. Filtering on the scenario label alone can leave a reserved type elsewhere in the sequence. Keep the existing BMW test sets for direct comparisons with previous models.

The manifest includes the exact command knots, maneuver timings, per-run seed, signal ranges, and checksums for all CSV files. To reproduce the batch, run `python source/run_batch.py` from the existing PyChrono environment. Use a fresh directory to regenerate all CSVs.
