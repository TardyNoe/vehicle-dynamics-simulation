"""Generate validated ten-second episodes, optionally previewing each in 3D."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import os
import zipfile
import shutil
import hashlib

from driving_scenarios import SCENARIOS


def validate(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 500:
        raise ValueError(f'Expected 500 samples, found {len(rows)} (preview may have been closed early).')
    numeric = [{k: float(v) for k, v in row.items()} for row in rows]
    if not all(math.isfinite(v) for row in numeric for v in row.values()):
        raise ValueError('Non-finite recorded state.')
    if not all(abs(row['time_s'] - i * .02) < 1e-8 for i, row in enumerate(numeric)):
        raise ValueError('Incorrect sample timestamps.')
    for row in numeric:
        if not (0 <= row['throttle'] <= 1 and 0 <= row['brake'] <= 1 and abs(row['steering']) <= 1):
            raise ValueError('Commands out of range.')
        if abs(row['body_roll_rad']) > .5 or abs(row['body_pitch_rad']) > .5 or not .1 < row['z_m'] < 1:
            raise ValueError('Unstable or off-road vehicle state.')
    ranges = {}
    for field in ('throttle', 'brake', 'steering', 'body_pitch_rad', 'body_roll_rad',
                  'yaw_rate_body_rad_s', 'v_longitudinal_m_s', 'v_lateral_m_s'):
        values = [row[field] for row in numeric]
        ranges[field] = {'min': min(values), 'max': max(values)}
    return {'samples': len(rows), 'first_time_s': 0.0, 'last_time_s': numeric[-1]['time_s'],
            'ranges': ranges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--preview', action='store_true', help='Show every episode in a real-time 3D window.')
    parser.add_argument('--scenario', nargs='+', choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument('--runs-per-scenario', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.runs_per_scenario < 1:
        parser.error('--runs-per-scenario must be at least one.')
    root = args.output or Path(__file__).parent / 'datasets' / datetime.now().strftime('pilot_%Y%m%d_%H%M%S')
    root.mkdir(parents=True, exist_ok=False)
    source = root / 'source'
    source.mkdir()
    source_hashes = {}
    for filename in ('simulation_sol_plat.py', 'driving_scenarios.py', 'generate_dataset.py'):
        original = Path(__file__).with_name(filename)
        shutil.copy2(original, source / filename)
        source_hashes[filename] = hashlib.sha256(original.read_bytes()).hexdigest()
    manifest_path = root / 'manifest.json'
    manifest = {'schema_version': 2, 'status': 'running', 'vehicle': 'BMW_E90', 'terrain': 'flat rigid, friction 0.9',
                'sample_hz': 50, 'physics_hz': 500, 'duration_s': 10, 'warmup_s': 2,
                'seed': args.seed, 'preview': args.preview,
                'axes': 'X forward, Y left, Z up',
                'units': {'time_s': 's', 'positions': 'm', 'velocities': 'm/s',
                          'body_roll_rad': 'rad', 'body_pitch_rad': 'rad',
                          'yaw_rate_body_rad_s': 'rad/s', 'commands': 'normalized'},
                'note': 'All episodes start at rest after suspension settling; keep whole episodes together for train/validation splits.',
                'planned_episodes': len(args.scenario)*args.runs_per_scenario,
                'planned_scenarios': args.scenario, 'runs_per_scenario': args.runs_per_scenario,
                'completed_episodes': 0, 'pid': os.getpid(),
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'source_sha256': source_hashes,
                'sampling_parameters': {'throttle_scale': [.55,1.45], 'steering_scale': [.5,1.3],
                                        'time_scale': [.8,1.25], 'delay_s': [0,1.0], 'brake_scale': [.6,1.2]},
                'episodes': []}

    def save():
        manifest['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
        temporary = manifest_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(manifest, indent=2) + '\n')
        temporary.replace(manifest_path)

    save()
    rng = random.Random(args.seed)
    total = len(args.scenario) * args.runs_per_scenario
    print(f'DATASET_DIR={root.resolve()}', flush=True)
    for variant in range(args.runs_per_scenario):
        for name in args.scenario:
            throttle_scale = 1.0 if variant == 0 else rng.uniform(.55, 1.45)
            steering_scale = 1.0 if variant == 0 else rng.uniform(.5, 1.3)
            time_scale = 1.0 if variant == 0 else rng.uniform(.8,1.25)
            delay_s = 0.0 if variant == 0 else rng.uniform(0,1.0)
            brake_scale = 1.0 if variant == 0 else rng.uniform(.6,1.2)
            index = len(manifest['episodes']) + 1
            filename = f'{index:03d}_{name}_{variant:03d}.csv'
            episode = {'file': filename, 'scenario': name, 'description': SCENARIOS[name],
                       'variant': variant, 'throttle_scale': throttle_scale,
                       'steering_scale': steering_scale, 'time_scale': time_scale,
                       'delay_s': delay_s, 'brake_scale': brake_scale, 'status': 'running'}
            manifest['episodes'].append(episode)
            save()
            print(f'EPISODE {index}/{total}: {name} (10 seconds)', flush=True)
            command = [sys.executable, '-u', str(source / 'simulation_sol_plat.py'),
                       '--scenario', name, '--duration', '10', '--warmup', '2', '--no-hold',
                       '--throttle-scale', str(throttle_scale), '--steering-scale', str(steering_scale),
                       '--time-scale', str(time_scale), '--delay-s', str(delay_s), '--brake-scale', str(brake_scale),
                       '--output', str(root / filename)]
            if args.preview:
                command.append('--3d')
            try:
                result = subprocess.run(command, timeout=None if args.preview else 120)
                if result.returncode:
                    raise ValueError(f'Simulator exit status {result.returncode}.')
                episode.update(validate(root / filename))
                episode['status'] = 'complete'
                manifest['completed_episodes'] += 1
            except (ValueError, OSError, subprocess.TimeoutExpired) as error:
                episode.update(status='incomplete', error=str(error))
                manifest['status'] = 'incomplete'
                save()
                print(f'Stopped: {error}', flush=True)
                return 1
            save()
            print(f'VALIDATED {filename}: 500 rows at 50 Hz', flush=True)
    manifest['status'] = 'complete'
    manifest['total_samples'] = 500 * len(manifest['episodes'])
    save()
    archive = root.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(root.rglob('*')):
            if path.is_file():
                zipped.write(path, root.name+'/'+str(path.relative_to(root)))
    print(f'DATASET_COMPLETE: {total} episodes, {manifest["total_samples"]} samples. {root.resolve()}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
