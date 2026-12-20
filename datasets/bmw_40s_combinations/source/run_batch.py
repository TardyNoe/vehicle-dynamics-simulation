"""Generate 40-second BMW drives from individually randomized maneuver sequences."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from driving_scenarios import SCENARIOS, set_profile
from generate_dataset import validate

ROOT = Path(__file__).resolve().parent.parent
SEED = 412041
RUNS_PER_FAMILY = 100
START_BANDS = [(4.2, 6.7), (12.0, 15.0), (20.6, 24.0), (29.3, 33.0)]


def make_episode(family, number):
    family_id = list(SCENARIOS).index(family)
    seed = SEED + 1000 * family_id + number
    rng = random.Random(seed)
    primary_slot = number % len(START_BANDS)
    order = [rng.choice([name for name in SCENARIOS if name != family]) for _ in START_BANDS]
    order[primary_slot] = family
    knots = [(0., 0., 0.), (rng.uniform(.62, 1.18), rng.uniform(.44, .70), 0.)]
    maneuvers = []
    for slot, ((low, high), name) in enumerate(zip(START_BANDS, order)):
        start = max(rng.uniform(low, high), knots[-1][0] + .30)
        duration = rng.uniform(4.0, 5.7)
        sign = (-1 if (number // 4) % 2 else 1) if slot == primary_slot else rng.choice((-1, 1))
        steer_scale = rng.uniform(.18, .35)
        if name == 'brake_avoid_recover':
            steer_scale *= .78
        throttle_gain, brake_gain = rng.uniform(.75, 1.2), rng.uniform(.72, 1.18)
        previous = knots[-1][0]
        if start - previous > 2.4:
            knots.append((previous + (start-previous)*rng.uniform(.32,.68),
                          rng.uniform(.1,.42), rng.uniform(-.035,.035)))
        template = SCENARIOS[name]
        for i, (phase, pedal, steer) in enumerate(template):
            if 0 < i < len(template)-1:
                phase += rng.uniform(-.042, .042)
            pedal *= throttle_gain if pedal >= 0 else brake_gain
            if pedal:
                pedal *= rng.uniform(.91, 1.09)
            steer *= rng.uniform(.91, 1.09) * sign * steer_scale
            knots.append((round(start+phase*duration, 5), round(pedal, 5), round(steer, 5)))
        maneuvers.append({'name': name, 'start_s': round(start, 5),
                          'duration_s': round(duration, 5), 'steering_direction': sign})
    knots.append((40.2, rng.uniform(.06, .48), rng.uniform(-.055, .055)))
    assert all(a[0] < b[0] for a, b in zip(knots, knots[1:]))
    return {'file': f'{2101+number*len(SCENARIOS)+family_id:04d}_{family}_{number:03d}.csv',
            'scenario': family, 'variant': number, 'seed': seed, 'primary_maneuver_index': primary_slot,
            'maneuvers': maneuvers, 'control_knots': knots}


def simulate(job):
    from simulation_sol_plat import main

    path = ROOT / job['file']
    if not path.exists():
        set_profile(job['control_knots'])
        tmp = path.with_suffix('.tmp')
        with contextlib.redirect_stdout(io.StringIO()):
            main(duration=40, warmup=2, no_hold=True, output_path=tmp, scenario=job['scenario'])
        validate(tmp)
        tmp.replace(path)
    stats = validate(path)
    raw = path.read_bytes()
    fingerprint = hashlib.sha256()
    with io.StringIO(raw.decode()) as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            fingerprint.update((','.join(row[key] for key in ('throttle','brake','steering'))+'\n').encode())
            if i % 500 == 0:
                window = set()
            window.add(tuple(row[key] for key in ('throttle','brake','steering')))
            if i % 500 == 499 and len(window) < 20:
                raise ValueError(f'Inactive control window in {path.name} at row {i}')
    return dict(job, **stats, status='complete', sha256=hashlib.sha256(raw).hexdigest(),
                commands_sha256=fingerprint.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    jobs = [make_episode(family, number)
            for number in range(1 if args.pilot else RUNS_PER_FAMILY) for family in SCENARIOS]
    entries = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for entry in pool.map(simulate, jobs):
            entries.append(entry)
            if args.pilot or len(entries) % 25 == 0:
                print(f'{len(entries)}/{len(jobs)} validated', flush=True)
    if len({entry['commands_sha256'] for entry in entries}) != len(entries):
        raise ValueError('Duplicate command traces')
    if args.pilot:
        (ROOT / 'pilot.json').write_text(json.dumps(entries, indent=2)+'\n')
        return
    split = {part: [] for part in ('train', 'validation', 'test')}
    rng = random.Random(SEED)
    for family in SCENARIOS:
        for slot in range(4):
            group = [{'file': e['file'], 'scenario': family}
                     for e in entries if e['scenario'] == family and e['primary_maneuver_index'] == slot]
            rng.shuffle(group)
            n_train = 18 if slot % 2 == 0 else 17
            n_validation = 3 if slot % 2 == 0 else 4
            a, b = n_train, n_train+n_validation
            for key, items in zip(split, (group[:a], group[a:b], group[b:])):
                split[key].extend(items)
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'source').glob('*.py')}
    manifest = dict(schema_version=2, status='complete', vehicle='BMW_E90',
                    terrain='flat rigid, friction 0.9', sample_hz=50, physics_hz=500,
                    duration_s=40, warmup_s=2, seed=SEED, planned_scenarios=list(SCENARIOS),
                    runs_per_scenario=RUNS_PER_FAMILY, planned_episodes=len(jobs),
                    completed_episodes=len(entries), total_samples=len(entries)*2000,
                    episodes=entries, source_sha256=source_hashes)
    (ROOT / 'split.json').write_text(json.dumps(split, indent=2)+'\n')
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
