"""Run from repository root with learning/ and datasets/."""
import sys,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
here=Path(__file__).resolve().parent
learning=here.parent
sys.path.insert(0,str(learning.resolve()))
from numpy_lstm import LSTM,load_episode,geometry
from train_numpy import metrics
data=learning.parent/'datasets'
old=learning/'trained'
split=json.loads((here/'split.json').read_text())
ref=json.loads((old/'split.json').read_text())
for key,rows in split.items():
    assert {Path(r['file']).name for r in rows if 'batch_600_' in r['file']}=={r['file'] for r in ref[key]}
assert len({r['file'] for rows in split.values() for r in rows})==1100
test=split['test']
u,s=map(np.stack,zip(*(load_episode(data/r['file']) for r in test)))
orig=np.array(['batch_600_' in r['file'] for r in test])
groups={'original':orig,'new':~orig,'all':np.ones_like(orig)}
report={}
with threadpool_limits(limits=1):
    for name,folder in [('v1',old),('v2',here)]:
        model,meta=LSTM.load(folder/'best.npz')
        pred,_=model.forward(u[:,:-1],s[:,0])
        distance=np.linalg.norm(geometry(pred)[0]-geometry(s)[0],axis=2)
        assert np.isfinite(distance).all()
        report[name]={}
        for group,mask in groups.items():
            f=distance[mask,-1]
            m=metrics(pred[mask],s[mask])
            m.update(episodes=int(mask.sum()),median_m=float(np.median(f)),under_1m=int((f<1).sum()))
            report[name][group]=m
            print(name,group,*(round(m[k],3) for k in ['ade_m','fde_m','fde_p95_m','worst_fde_m','median_m','under_1m']))
        report[name]['sharp_right_m']=float(distance[next(i for i,e in enumerate(test) if '568_right_turn' in e['file']),-1])
        print('sharp right',report[name]['sharp_right_m'])
        if name=='v1':assert abs(report[name]['original']['fde_m']-1.06247)<.001
(here/'comparison.json').write_text(json.dumps(report,indent=2))
