PILOT VEHICLE DYNAMICS DATASET

Six ten-second BMW E90 episodes on flat terrain.
50 Hz recording: 500 rows per episode, 3,000 rows total.
Two-second suspension settling is excluded from recorded time.
Samples are at t=0.00, 0.02, ..., 9.98 s; physics continues to t=10.00 s.

Scenarios: accelerate/coast, accelerate/brake, left turn, right turn,
slalom, lane-change steering manoeuvre. Smooth scripted controls, no keyboard input.

Each CSV includes throttle, brake, steering, position, native speed,
body pitch/roll (rad), body yaw rate (rad/s), and longitudinal/lateral
COM velocities in chassis axes (m/s). X forward, Y left, Z up.
Positive roll: left side up; positive pitch: nose down; positive yaw: left.

manifest.json contains scenario settings and ranges; summary.json contains
speed/yaw summaries. This pilot uses one car, one surface and a rest start.
Keep whole episodes together when splitting future training/validation data.
