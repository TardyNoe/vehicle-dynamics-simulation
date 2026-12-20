"""LSTM transfer to the UAZ bus on the 20 test drives (report: transfer table)."""
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from train_bus_lstm import CONFIGS, RUNS, SELECTED, load_parts, error_curves, metrics
from numpy_lstm import LSTM, export_csv


def main():
    u,s,entries=load_parts(('test',))['test']
    paths={'previous_transfer':RUNS/'bus_previous_transfer'/'best.npz',
           'scratch':RUNS/'bus_scratch'/'best.npz',
           'unadapted_bmw':SELECTED,
           **{config:RUNS/f'bus_{config}'/'best.npz' for config in CONFIGS}}
    rows,curves,predictions={},{},{}
    for name,path in paths.items():
        model,meta=LSTM.load(path)
        prediction,error=error_curves(model,u,s)
        rows[name]=dict(metrics(error),checkpoint=str(path.relative_to(RUNS.parent.parent)),epoch=meta['epoch'],
                        endpoint_by_run_m={e['file']:float(v) for e,v in zip(entries,error[:,-1])})
        if name in CONFIGS:
            rows[name]['validation_score']=meta['score']
        curves[name]=error
        predictions[name]=prediction
    winner=min(CONFIGS,key=lambda name:rows[name]['validation_score'])
    rng=np.random.default_rng(413)
    old=curves['previous_transfer'][:,-1]
    paired={}
    for name in CONFIGS:
        delta=curves[name][:,-1]-old
        draws=rng.integers(len(delta),size=(10000,len(delta)))
        paired[name]=dict(mean_change_m=float(delta.mean()),improved_drives=int((delta<0).sum()),
                          ci95_m=np.quantile(delta[draws].mean(1),[.025,.975]).tolist())
    winner_error=curves[winner][:,-1]
    median=int(np.argsort(winner_error)[len(winner_error)//2-1])
    file=Path(entries[median]['file']).stem
    replay=RUNS/'bus_replay'
    replay.mkdir(exist_ok=True)
    export_csv(replay/f'{file}_ground_truth.csv',u[median],s[median])
    export_csv(replay/f'{file}_prediction.csv',u[median],predictions[winner][median])
    (RUNS/'bus_transfer.json').write_text(json.dumps({
        'validation_selected':winner,'test_count':len(u),'results':rows,'paired_vs_previous_transfer':paired,
        'replay_file':entries[median]['file'],
    },indent=2)+'\n')

    figure=Figure(figsize=(10.5,4.2),layout='constrained')
    trajectory,scatter=figure.subplots(1,2)
    labels={'previous_transfer':'Previous UAZ transfer','scratch':'UAZ from scratch',
            'original_loss':'New BMW, original loss','window_loss':'New BMW, window loss',
            'alternate_bmw_start':'Alternate BMW, window loss'}
    colors=['#5d677c','#9c8260','#2166c2','#008568','#9a4775']
    for (name,label),color in zip(labels.items(),colors):
        trajectory.plot(np.arange(1500)*.02,curves[name].mean(0),label=label,color=color,
                        lw=2.4 if name==winner else 1.5,ls='--' if name in ('scratch','previous_transfer') else '-')
    trajectory.set(xlim=(0,30),ylim=(0,None),xlabel='Rollout time (s)',ylabel='Mean position error (m)',
                   title='UAZ bus · 20 held-out drives')
    trajectory.legend(frameon=False,fontsize=8)
    maximum=max(old.max(),winner_error.max())*1.08
    scatter.plot([0,maximum],[0,maximum],ls='--',color='#8a909a',lw=1)
    scatter.scatter(old,winner_error,s=25,color=colors[list(labels).index(winner)],alpha=.85)
    scatter.set(xlim=(0,maximum),ylim=(0,maximum),xlabel='Previous transfer final drift (m)',
                ylabel='Selected transfer final drift (m)',title='Paired final drift at 30 s',aspect='equal')
    for axis in (trajectory,scatter):
        axis.grid(alpha=.22)
    figure.savefig(RUNS/'bus_transfer.png',dpi=150)
    print(winner)
    for name,row in rows.items():
        print(name,[round(x,2) for x in row['fde_by_horizon_m']],round(row['ade_m'],2),
              round(row['fde_p95_m'],2),row['epoch'],paired.get(name,''))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
