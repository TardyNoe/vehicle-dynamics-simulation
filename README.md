# Vehicle dynamics simulation

Two tools for recording and reconstructing vehicle motion:

- **[`simulator/`](simulator/)**: drive a BMW E90 with the keyboard in PyChrono
  and save commands and vehicle states to a CSV at **50 Hz**.
- **[`viz/`](viz/)**: a lightweight Pygame 3D viewer that reconstructs a car's
  trajectory using only pitch, roll, body yaw rate, and forward/lateral speeds.
  The viewer does not require PyChrono.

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
