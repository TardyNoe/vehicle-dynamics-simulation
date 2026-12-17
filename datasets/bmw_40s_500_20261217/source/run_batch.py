from pathlib import Path
import random,json,hashlib,contextlib,io
from concurrent.futures import ProcessPoolExecutor
from generate_dataset import validate, SCENARIOS
root=Path(__file__).resolve().parent.parent

def simulate(e):
    from simulation_sol_plat import main
    path=root/e['file']
    if not path.exists():
        tmp=path.with_suffix('.tmp')
        with contextlib.redirect_stdout(io.StringIO()):
            main(duration=40,warmup=2,no_hold=True,output_path=tmp,
                 **{k:e[k] for k in ('scenario','throttle_scale','steering_scale','time_scale','delay_s','brake_scale')})
        validate(tmp)
        tmp.replace(path)
    e.update(validate(path),status='complete',sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return e

if __name__=='__main__':
    rng=random.Random(401217)
    jobs=[]
    for i in range(50):
        for name,desc in SCENARIOS.items():
            jobs.append(dict(file=f'{1601+len(jobs):04d}_{name}_{i:03d}.csv',scenario=name,description=desc,
                variant=i,throttle_scale=rng.uniform(.78,1.16),steering_scale=(-1)**i*rng.uniform(.68,1.25),
                time_scale=rng.uniform(.97,1.03),delay_s=rng.uniform(0,.4),brake_scale=rng.uniform(.72,1.2)))
    done=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for e in pool.map(simulate,jobs):
            done.append(e)
            if len(done)%10==0:print(len(done),'validated',flush=True)
    data=dict(schema_version=2,status='complete',vehicle='BMW_E90',terrain='flat rigid, friction 0.9',
              sample_hz=50,physics_hz=500,duration_s=40,warmup_s=2,seed=401217,
              planned_scenarios=list(SCENARIOS),runs_per_scenario=50,planned_episodes=500,
              completed_episodes=len(done),total_samples=len(done)*2000,episodes=done,
              source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'source').glob('*.py'))})
    split = {name: [] for name in ('train', 'validation', 'test')}
    split_rng = random.Random(42)
    for name in SCENARIOS:
        group = [dict(file=e['file'], scenario=name) for e in done if e['scenario']==name]
        split_rng.shuffle(group)
        split['train'].extend(group[:35])
        split['validation'].extend(group[35:42])
        split['test'].extend(group[42:])
    (root/'split.json').write_text(json.dumps(split, indent=2)+'\n')
    (root/'manifest.json').write_text(json.dumps(data,indent=2)+'\n')
