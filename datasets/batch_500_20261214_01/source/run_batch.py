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
            main(duration=10,warmup=2,no_hold=True,output_path=tmp,
                 **{k:e[k] for k in ('scenario','throttle_scale','steering_scale','time_scale','delay_s','brake_scale')})
        validate(tmp)
        tmp.replace(path)
    e.update(validate(path),status='complete',sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return e

if __name__=='__main__':
    rng=random.Random(20261214)
    jobs=[]
    for i in range(50):
        for name,desc in SCENARIOS.items():
            jobs.append(dict(file=f'{601+len(jobs):04d}_{name}_{i:03d}.csv',scenario=name,description=desc,
                variant=i,throttle_scale=rng.uniform(.72,1.3),steering_scale=(-1)**i*rng.uniform(.68,1.25),
                time_scale=rng.uniform(.94,1.13),delay_s=rng.uniform(0,.4),brake_scale=rng.uniform(.72,1.2)))
    done=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for e in pool.map(simulate,jobs):
            done.append(e)
            if len(done)%10==0:print(len(done),'validated',flush=True)
    data=dict(schema_version=2,status='complete',vehicle='BMW_E90',terrain='flat rigid, friction 0.9',
              sample_hz=50,physics_hz=500,duration_s=10,warmup_s=2,seed=20261214,
              planned_scenarios=list(SCENARIOS),runs_per_scenario=50,planned_episodes=500,
              completed_episodes=len(done),total_samples=len(done)*500,episodes=done,
              source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'source').glob('*.py'))})
    (root/'manifest.json').write_text(json.dumps(data,indent=2)+'\n')
