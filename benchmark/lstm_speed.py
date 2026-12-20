"""Time the project's single-vehicle streaming LSTM and report paired summaries."""
import json
from pathlib import Path
import platform
import statistics
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'learning'))
from numpy_lstm import LSTM

if __name__=='__main__':
    trials=json.loads((HERE/'chrono_raw.json').read_text())
    checkpoint=ROOT/'learning/report_runs/loss_heading_distance_mixed_start/best.npz'
    model,_=LSTM.load(checkpoint)
    report=[]
    for case in trials:
        u=np.asarray(case['commands'],np.float32)[:,None,:]
        initial=np.asarray(case['initial'],np.float32)[None,:]
        def rollout():
            state=initial.copy()
            memory=model.memory(state)
            estimates=[]
            for command in u:
                state,memory=model.step(command,state,memory)
                estimates.append(state)
            assert len(estimates)==2000
            return estimates
        timings=[]
        with threadpool_limits(limits=1):
            rollout()
            for _ in range(3):
                start=time.perf_counter()
                result=rollout()
                timings.append(time.perf_counter()-start)
            batch,_=model.forward(u[:,0][None],initial)
        assert np.allclose(np.concatenate(result),batch[0,1:],rtol=1e-3,atol=2e-4)
        report.append({'file':case['file'],'pychrono_s':case['chrono_wall_seconds'],'lstm_s':timings})
    chrono=statistics.median(v for r in report for v in r['pychrono_s'])
    lstm=statistics.median(v for r in report for v in r['lstm_s'])
    raw={'machine':platform.machine(),'os':platform.system(),'simulated_seconds':40,
         'physics_hz':500,'outputs_hz':50,'cases':report,'median_pychrono_s':chrono,'median_lstm_s':lstm,
         'speedup':chrono/lstm,'pychrono_times_realtime':40/chrono,'lstm_times_realtime':40/lstm,
         'checkpoint':str(checkpoint.relative_to(ROOT))}
    path=HERE/'benchmark.json'
    path.write_text(json.dumps(raw,indent=2)+'\n')
    print(json.dumps(raw,indent=2))
