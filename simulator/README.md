# Keyboard simulator and CSV recorder

Drive a BMW E90 on flat terrain in PyChrono and record its commands and states.
PyChrono provides the car model and assets through its installed package.

From the repository root:

```sh
conda env create -f simulator/environment-sim.yml
conda activate vehicle-sim
python simulator/simulation_sol_plat.py --keyboard
```

Click the 3D window for keyboard focus:

- W: accelerate
- S: brake
- A/D: steer left/right
- Arrow keys: camera
- Close window: stop and save the CSV

Pedals release and steering recentres progressively after releasing the keys.
The window displays live pitch, roll, body yaw rate and longitudinal/lateral speeds.

## Recording

CSV files are created under `simulator/recordings/`, ignored by Git. Each keyboard
session gets a unique filename. Override with `--output path/to/drive.csv`.

Physics advances at **500 Hz** (2 ms); recording occurs every ten physics steps:
**50 Hz**, one row every **20 ms of simulation time**. Commands and states in a
row correspond to `time_s`, before the next physics step.

| Column | Meaning |
|---|---|
| `time_s` | Simulation time, seconds |
| `throttle`, `brake` | Normalized commands, 0 to 1 |
| `steering` | Normalized command, -1 to +1, positive left |
| `x_m`, `y_m`, `z_m` | Chassis reference point in world coordinates, metres |
| `speed_m_s` | Native Chrono `GetSpeed()` output |
| `body_roll_rad` | ZYX roll, radians; positive left side up |
| `body_pitch_rad` | ZYX pitch, radians; positive nose down |
| `yaw_rate_body_rad_s` | Body Z angular velocity, rad/s; positive left |
| `v_longitudinal_m_s` | COM velocity along chassis X, m/s; positive forward |
| `v_lateral_m_s` | COM velocity along chassis Y, m/s; positive left |

The chassis convention is X forward, Y left, Z up. Body yaw rate is not the
derivative of Euler heading when the car has nonzero pitch/roll. The dashboard
shows degrees; recorded angles are in radians.

## Other modes

```sh
# Ten-second scripted test without rendering
python simulator/simulation_sol_plat.py

# Scripted drive with a 3D window
python simulator/simulation_sol_plat.py --3d

# Keyboard recording with an automatic duration limit
python simulator/simulation_sol_plat.py --keyboard --duration 30
```

The native renderer uses a macOS Irrlicht/SWIG cleanup workaround: after CSV files
are closed, native objects are kept alive until process exit to avoid an observed
destructor crash. The separate Pygame viewer uses normal shutdown.
