"""Generate 100 UAZ Bus episodes and a fixed whole-episode split."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import random

from generate_dataset import SCENARIOS, validate

ROOT = Path(__file__).resolve().parents[1]
SEED = 171226


def simulate(episode):
    from drive_uazbus import main

    path = ROOT / episode['file']
    temp = path.with_suffix('.tmp')
    controls = episode['control_parameters']
    with redirect_stdout(io.StringIO()):
        main(duration=30, warmup=2, no_hold=True, output_path=temp,
             scenario=episode['scenario'], **controls)
    stats = validate(temp)
    digest = hashlib.sha256(temp.read_bytes()).hexdigest()
    temp.replace(path)
    return dict(episode, **stats, sha256=digest, status='complete')


def main():
    rng = random.Random(SEED)
    jobs = []
    for variant in range(10):
        for name in SCENARIOS:
            controls = dict(throttle_scale=rng.uniform(.9, 1.3),
                            steering_scale=(-1)**variant * rng.uniform(.72, 1.15),
                            time_scale=rng.uniform(.97, 1.03),
                            delay_s=rng.uniform(0, .35),
                            brake_scale=rng.uniform(.75, 1.1))
            jobs.append(dict(file=f'{len(jobs)+1:03d}_{name}_{variant:02d}.csv',
                             scenario=name, variant=variant, control_parameters=controls))
    episodes = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, episode in enumerate(pool.map(simulate, jobs), 1):
            episodes.append(episode)
            if i % 10 == 0:
                print(f'{i}/100 validated', flush=True)
    split = {k: [] for k in ('train', 'validation', 'test')}
    for name in SCENARIOS:
        group = [dict(file=e['file'], scenario=name) for e in episodes if e['scenario']==name]
        rng.shuffle(group)
        for key, items in zip(split, (group[:7], group[7:8], group[8:])):
            split[key].extend(items)
    manifest = dict(status='complete', vehicle='UAZBUS', tire_model='PAC02',
                    terrain='flat rigid, friction 0.9', sample_hz=50, physics_hz=1000,
                    duration_s=30, warmup_s=2, seed=SEED, completed_episodes=100,
                    total_samples=150000, episodes=episodes)
    for name, data in [('manifest', manifest), ('split', split)]:
        (ROOT / f'{name}.json').write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()
