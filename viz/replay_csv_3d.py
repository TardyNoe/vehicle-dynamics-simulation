"""Reconstruct and render flat-road motion from five body-state CSV signals.

No recorded positions, heading, controls, or total speed are used.
Requires Pygame for display; --check needs only the Python standard library.
"""
import argparse
import bisect
import csv
import math
from pathlib import Path

FIELDS = ('body_roll_rad', 'body_pitch_rad', 'yaw_rate_body_rad_s',
          'v_longitudinal_m_s', 'v_lateral_m_s')


def load_csv(path, hz=50.0):
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError('Sampling frequency must be positive.')
    samples = []
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError('Missing CSV columns: ' + ', '.join(sorted(missing)))
        has_time = 'time_s' in reader.fieldnames
        for index, row in enumerate(reader):
            try:
                t = float(row['time_s']) if has_time else index / hz
                values = tuple(float(row[name]) for name in FIELDS)
            except (TypeError, ValueError) as error:
                raise ValueError(f'Invalid or incomplete CSV row {index + 2}.') from error
            if not all(math.isfinite(x) for x in (t, *values)):
                raise ValueError(f'Non-finite value on row {index + 2}.')
            if samples and t <= samples[-1][0]:
                raise ValueError('CSV times must be strictly increasing.')
            if abs(math.cos(values[0]) * math.cos(values[1])) < 0.1:
                raise ValueError('Vehicle too close to a roll/pitch singularity for flat-road replay.')
            samples.append((t, *values))
    if len(samples) < 2:
        raise ValueError('At least two complete samples are required.')
    origin = samples[0][0]
    return [(t - origin, *values) for t, *values in samples]


def world_xy_velocity(roll, pitch, yaw, u, v):
    """Solve body X/Y projections with world vertical velocity constrained to zero."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    fx, fy = cy * cp, sy * cp
    lx, ly = cy * sp * sr - sy * cr, sy * sp * sr + cy * cr
    determinant = fx * ly - fy * lx
    return (u * ly - fy * v) / determinant, (fx * v - u * lx) / determinant


def reconstruct(samples):
    """Midpoint integration; output tuples are (time, COM x, COM y, heading)."""
    x = y = yaw = 0.0
    poses = [(samples[0][0], x, y, yaw)]
    for a, b in zip(samples, samples[1:]):
        dt = b[0] - a[0]
        roll, pitch, rate, u, v = [(a[k] + b[k]) * 0.5 for k in range(1, 6)]
        pitch_rate = (b[2] - a[2]) / dt
        # Body r = -pitch_dot*sin(roll) + yaw_dot*cos(roll)*cos(pitch).
        heading_rate = ((rate + pitch_rate * math.sin(roll)) /
                        (math.cos(roll) * math.cos(pitch)))
        yaw_mid = yaw + heading_rate * dt * 0.5
        vx, vy = world_xy_velocity(roll, pitch, yaw_mid, u, v)
        x += vx * dt
        y += vy * dt
        yaw += heading_rate * dt
        poses.append((b[0], x, y, yaw))
    return poses


def at_time(samples, poses, times, t):
    i = max(0, min(bisect.bisect_right(times, t) - 1, len(times) - 2))
    fraction = min(1.0, max(0.0, (t - times[i]) / (times[i + 1] - times[i])))
    state = [a + fraction * (b - a) for a, b in zip(samples[i][1:], samples[i + 1][1:])]
    pose = [a + fraction * (b - a) for a, b in zip(poses[i][1:], poses[i + 1][1:])]
    return state, pose



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path,
                        default=Path(__file__).parent / 'data/body_signals_only.csv')
    parser.add_argument('--hz', type=float, default=50.0, help='Used when time_s is absent.')
    parser.add_argument('--speed', type=float, default=1.0, help='Playback multiplier.')
    parser.add_argument('--loop', action='store_true')
    parser.add_argument('--check', action='store_true', help='Integrate without opening a window.')
    parser.add_argument('--duration', type=float, help='Close the viewer after this many wall seconds.')
    parser.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('--speed must be positive.')
    try:
        samples = load_csv(args.csv, args.hz)
        poses = reconstruct(samples)
    except (OSError, ValueError) as error:
        parser.exit(2, f'CSV replay: {error}\n')
    final = poses[-1]
    print(f'{len(samples)} samples, {final[0]:.2f} seconds. Reconstructed endpoint: '
          f'x={final[1]:.3f} m, y={final[2]:.3f} m, heading={math.degrees(final[3]):.2f} deg.', flush=True)
    if not args.check:
        from replay_pygame import render
        render(samples, poses, args.csv, args.speed, args.loop, args.duration, args.snapshot)


if __name__ == '__main__':
    main()
