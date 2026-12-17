# Vehicle dynamics simulation

Tools for recording, learning and reconstructing vehicle motion:

- **[`simulator/`](simulator/)**: drive a BMW E90 with the keyboard in PyChrono
  and save commands and vehicle states to a CSV at **50 Hz**.
- **[`viz/`](viz/)**: a lightweight Pygame 3D viewer that reconstructs a car's
  trajectory using only pitch, roll, body yaw rate, and forward/lateral speeds.
  The viewer does not require PyChrono.
- **[`learning/`](learning/)**: a NumPy LSTM trained on full recursive rollouts,
  with the selected weights, evaluation results and comparison CSVs included.

## BMW E90 simulator

![BMW E90 driving a slalom in PyChrono with live steering, speed and body motion telemetry](docs/bmw_e90.gif)

Chase-camera view of an automated slalom in PyChrono. [Drive the BMW with the keyboard](#record-a-drive).

## LSTM v2 comparisons

Fine-tuning on the expanded dataset reduced mean endpoint drift from **6.94 m to 1.98 m** across the same 176 test runs. On the original 96 runs it rose slightly from 1.06 m to 1.09 m. [See the checkpoint, results and replay commands](learning/trained_v2/).

These five selected examples show different maneuvers from the 80 new test runs. Each clip shows a complete ten-second held-out run. The distances measure the gap at the end of each run.

**Green is the integrated ground-truth CSV; orange is the recursive LSTM
prediction.** The model starts from the first measured state and runs on the
driver commands and its own predictions. Both cars share the same world coordinates.
The steering wheel and the blue throttle / red brake gauges show the recorded
commands shared by both cars. Pedal values are percentages; steering is signed
and normalized, with positive values turning left. Wheel rotation is schematic.

<table>
<tr>
<td width="50%" align="center"><img src="learning/trained_v2/gallery/tight_arc.gif" width="100%" alt="127° right turn, ground truth and LSTM v2"><br><b>127° right turn</b> — 1.70 m</td>
<td width="50%" align="center"><img src="learning/trained_v2/gallery/brake_avoid.gif" width="100%" alt="Braking and avoidance, ground truth and LSTM v2"><br><b>Braking and avoidance</b> — 0.36 m</td>
</tr>
<tr>
<td width="50%" align="center"><img src="learning/trained_v2/gallery/power_s_bend.gif" width="100%" alt="S-bend with acceleration, ground truth and LSTM v2"><br><b>S-bend with acceleration</b> — 1.96 m</td>
<td width="50%" align="center"><img src="learning/trained_v2/gallery/stop_restart.gif" width="100%" alt="Stop, restart and turn, ground truth and LSTM v2"><br><b>Stop, restart and turn</b> — 1.39 m</td>
</tr>
<tr>
<td width="50%" align="center"><img src="learning/trained_v2/gallery/chicane.gif" width="100%" alt="Chicane, ground truth and LSTM v2"><br><b>Chicane</b> — 6.60 m</td>
</tr>
</table>

```text
simulator/
  simulation_sol_plat.py    Driving simulator and CSV recorder
  environment-sim.yml      Conda dependencies
  recordings/              Your recordings (created on use, ignored by Git)
viz/
  replay_csv_3d.py          CSV loading and motion integration
  replay_pygame.py          Pygame 3D viewer and telemetry
  requirements.txt         Pygame dependency
  data/                    Five-column sample CSV
  tests/                   Reconstruction tests
  compare_lstm.py           Synchronized ground-truth / prediction comparison
learning/
  train_numpy.py            LSTM training with cumulative trajectory loss
  predict_numpy.py          Streaming prediction from the initial state + commands
  trained/                  Original checkpoint, metrics, split and plots
  trained_v2/               Fine-tuned checkpoint, comparisons and five replays
  examples/                 Thirteen held-out ground-truth / prediction pairs
record_and_replay.py        Record a drive, then open its CSV in the viewer
```

## Try the viewer

```sh
cd viz
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay_csv_3d.py --loop
```

On Windows, activate with `.venv\Scripts\activate`. Drop a CSV onto the viewer to
load another drive. See [viewer instructions](viz/README.md) for controls and format.

## Record a drive

From the repository root, with Conda installed:

```sh
conda env create -f simulator/environment-sim.yml
conda activate vehicle-sim
python simulator/simulation_sol_plat.py --keyboard
```

Click the simulator window. **W** accelerates, **S** brakes, and **A/D** steer.
Close the window to finish and save your CSV in `simulator/recordings/`.
See [simulator instructions](simulator/README.md) for field definitions and options.

## Record, close, then replay automatically

After creating both environments above, activate the simulation environment and
run this from the repository root:

```sh
conda activate vehicle-sim
python record_and_replay.py
```

The driving window opens first. When you close it, the exact new recording is
validated and opened in the Pygame viewer. The current Python runs PyChrono;
`viz/.venv` runs Pygame. Override these with `--sim-python` and `--viewer-python`.

## Verification

```sh
python -m unittest discover -s viz/tests -v
python viz/replay_csv_3d.py --check
```

Tested on macOS Apple Silicon. Viewer: Python 3.13 and Pygame 2.6.1.
Simulator: Python 3.12 and PyChrono 10.0.0.

## Compare the trained LSTM against ground truth

Install the viewer requirements, then run from the repository root:

```sh
python -m pip install -r viz/requirements.txt
python viz/compare_lstm.py --examples learning/examples --autoplay --start-case 0
```

The green car follows the integrated ground-truth CSV; the orange car follows
the LSTM prediction. Both share the same coordinates, initial pose and clock.
The sidebar shows live position error, the state values and a shared XY map.
Thirteen cases cover all twelve scenario families and the worst held-out run.
The sequence advances automatically; A toggles autoplay, N/P switches cases,
Space pauses, and T switches the predicted car between ghost and solid.

The original model uses only one initial measured state followed by driver
commands and its own predictions. On 96 held-out ten-second runs, average path
error is 0.358 m and mean endpoint drift is 1.062 m, with a 2.766 m 95th percentile
and a 9.572 m worst case. Some cumulative errors remain large.
See [training, inference and reproduction instructions](learning/README.md).

## Drive the LSTM in your browser

**[Drive the LSTM in your browser →](https://tardynoe.github.io/vehicle-dynamics-simulation/)**

Use the arrow keys or touch controls to drive, or select a replay to compare the LSTM prediction with a recorded PyChrono run.

[![Open the live simulator showing the LSTM and PyChrono cars on a hairpin turn](docs/live-demo.jpg)](https://tardynoe.github.io/vehicle-dynamics-simulation/)

## BMW E90 comparisons with heading and distance loss

These three held-out 40-second drives compare the retrained LSTM with PyChrono. The steering wheel and pedal gauges show the recorded commands shared by both cars. Each clip plays at 2× speed.

| Lift and power through a bend | Brake, avoid and recover | Release the brake near the apex |
| --- | --- | --- |
| [![Lift and power through a bend](docs/comparisons/heading-distance/lower-drift-lift-power-bend.webp)](docs/comparisons/heading-distance/lower-drift-lift-power-bend.gif) | [![Brake, avoid and recover](docs/comparisons/heading-distance/typical-drift-brake-avoid-recover.webp)](docs/comparisons/heading-distance/typical-drift-brake-avoid-recover.gif) | [![Brake release near the apex](docs/comparisons/heading-distance/higher-drift-brake-release-apex.webp)](docs/comparisons/heading-distance/higher-drift-brake-release-apex.gif) |
| 36.2 m final drift | 60.2 m final drift | 104.5 m final drift |

The examples show lower, typical, and higher final drift on the new maneuver combinations. Click a preview to play the GIF. [See the gallery and case details](docs/comparisons/heading-distance/README.md).
