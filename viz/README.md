# Pygame CSV visualization

This tool reconstructs vehicle motion and displays a stylized car in 3D. Pygame
is the only external dependency; no physics engine or external model assets are
needed. Use Python 3.10+.

Run these commands from `viz/`:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay_csv_3d.py --loop
```

The default is `data/body_signals_only.csv`. To load a recording:

```sh
python replay_csv_3d.py ../simulator/recordings/my_drive.csv
```

Or drop a CSV onto the window. Files are loaded as snapshots, not continuously
tailed while recording.

## Controls

| Key | Action |
|---|---|
| Space | Pause / resume |
| R | Restart |
| Left / right | Seek by five seconds |
| Up / down | Orbit camera |
| Mouse wheel or +/- | Zoom |
| Escape | Close |

CLI options: `--loop`, `--speed 0.5`, `--hz 50`. Use `--check` to integrate without
a window; this needs only the Python standard library.

## Five motion signals

| CSV column | Unit | Positive direction |
|---|---|---|
| `body_roll_rad` | rad | Left side up |
| `body_pitch_rad` | rad | Nose down |
| `yaw_rate_body_rad_s` | rad/s | Turn left |
| `v_longitudinal_m_s` | m/s | Forward |
| `v_lateral_m_s` | m/s | Left |

Chassis axes: X forward, Y left, Z up. Velocities are measured at the chassis
centre of mass. Only these five motion columns are read; recorded position,
heading, total speed and controls are ignored. Optional `time_s` supplies sample
timing. Without it, the default is 50 Hz (one row every 20 ms).

The sample contains exactly the five columns. The display converts angles and
angular rates to degrees and degrees/second; the CSV uses radians.

## Integration and limits

Roll/pitch are ZYX Euler angles. Heading is integrated from body yaw rate `r`:

```text
yaw_dot = (r + pitch_dot * sin(roll)) / (cos(roll) * cos(pitch))
```

Pitch derivatives come from successive samples. Under the flat-road assumption
(zero vertical velocity in world coordinates), the body X/Y velocity projections
determine world horizontal velocity. Midpoint integration produces the trajectory;
interpolation provides smooth playback.

Initial x/y and heading are arbitrary and set to zero. Height is fixed. Absolute
location, vertical bounce, exact wheel steering/spin and suspension motion cannot
be recovered from these signals. Integration can drift. Files near an Euler
singularity are rejected. The car is generated geometry with body pitch/roll,
rather than a vehicle dynamics simulation.

Tests cover analytic straight, circular and lateral motion, pitch/yaw coupling,
tilted velocity projections, invalid input, and independence from recorded
positions. The included 9.98-second sample's endpoint differs from the original
logged chassis reference point by about 0.40 m over roughly 71 m of motion.
That comparison is approximate: the replay integrates COM motion.

## Ground-truth vs LSTM comparison

From the repository root:

```sh
python viz/compare_lstm.py --examples learning/examples --autoplay --start-case 0
```

Green is the integrated ground-truth CSV. Orange is the integrated learned
prediction, drawn as a ghost by default. Both cars share world coordinates and
the same timeline; there is no artificial visual offset between them. The viewer
shows live position drift, pitch, roll, yaw rate, forward/lateral speeds, a shared
top-down map and the complete error curve.
An animated steering wheel and blue throttle / red brake gauges show the latest
recorded input commands shared by both cars. Pedals use percentages and steering
uses a signed normalized value (positive left). The wheel rotation is schematic.
State-only CSVs remain supported, with a commands-unavailable label.

The included comparisons contain one median-ranked held-out run per scenario
family plus the worst held-out endpoint error. This gives thirteen cases across
twelve families, rather than only favourable examples. The viewer sorts them
by final position error, ending with the worst run.

Comparison controls differ slightly from the single-car viewer:

| Key | Action |
|---|---|
| A | Toggle automatic case progression |
| N / P | Next / previous comparison |
| Space | Pause / resume |
| R | Restart current comparison |
| Left / right | Seek by one second |
| Up / down | Orbit the shared camera |
| Wheel or +/- | Zoom |
| T | Predicted car ghost / solid |
| Escape | Close |

Both sides integrate only the five state signals. Recorded world positions are
not used in this comparison. The prediction is generated from the initial measured
state and controls without later measured-state corrections.
