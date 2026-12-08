"""Evaluate frozen LSTM checkpoints without measured-state resets."""
import argparse
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from numpy_lstm import LSTM,load_episode,geometry,export_csv,STATES
from train_numpy import metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--split',choices=['validation','test'],default='test')
    args=p.parse_args();model,saved=LSTM.load(args.run/'best.npz')
    split=json.loads((args.run/'split.json').read_text());episodes=split[args.split]
    assert not ({e['file'] for e in split['test']}&{e['file'] for e in split['train']+split['validation']})
    values=[load_episode(args.dataset/e['file']) for e in episodes]
    controls=np.stack([v[0] for v in values]);target=np.stack([v[1] for v in values])
    prediction,_=model.forward(controls[:,:-1],target[:,0])
    persistence=np.repeat(target[:,:1],500,axis=1)
    pxy,pyaw,_=geometry(prediction);txy,tyaw,_=geometry(target)
    distance=np.linalg.norm(pxy-txy,axis=-1);final=distance[:,-1]
    state=target[:3,0].copy();memory=model.memory(state);streaming=[state.copy()]
    for t in range(499):
        state,memory=model.step(controls[:3,t],state,memory);streaming.append(state.copy())
    streaming_error=float(np.max(abs(np.stack(streaming,1)-prediction[:3])))
    if streaming_error>.002:raise RuntimeError(f'Streaming discrepancy: {streaming_error}')
    altered=controls[:3,:-1].copy();altered[:,250:]=altered[:,250:][:,::-1]
    alternate,_=model.forward(altered,target[:3,0])
    assert np.max(abs(alternate[:,:251]-prediction[:3,:251]))<1e-5,'Future control leakage.'
    result={'split':args.split,'episodes':len(episodes),'checkpoint_epoch':saved['epoch'],
            'model':metrics(prediction,target),'persistence_baseline':metrics(persistence,target),
            'fde_median_m':float(np.median(final)),'fde_p90_m':float(np.quantile(final,.9)),
            'fraction_endpoint_under_1m':float(np.mean(final<1)),
            'fraction_endpoint_under_2m':float(np.mean(final<2)),
            'streaming_max_abs_difference':streaming_error,'causality_test':'passed',
            'max_abs_roll_pitch_rad':float(np.max(abs(prediction[:,:,:2]))),
            'protocol':'One measured initial state, then commands only. Compare trajectories obtained by integrating ground-truth and predicted five-state signals with identical flat-road kinematics.',
            'per_scenario':{}}
    for family in sorted({e['scenario'] for e in episodes}):
        indices=[i for i,e in enumerate(episodes) if e['scenario']==family]
        result['per_scenario'][family]=metrics(prediction[indices],target[indices])
    prefix='' if args.split=='test' else 'validation_'
    (args.run/f'{prefix}metrics.json').write_text(json.dumps(result,indent=2))
    rows=[{'file':e['file'],'scenario':e['scenario'],'ade_m':float(distance[i].mean()),'fde_m':float(final[i])} for i,e in enumerate(episodes)]
    (args.run/f'{prefix}episode_metrics.json').write_text(json.dumps(rows,indent=2))
    if args.split=='test':
        ranked=np.argsort(final)
        selected=[int(ranked[int((len(ranked)-1)*fraction)]) for fraction in (0,.25,.5,.75,.9,1)]
        examples=args.run/'examples';examples.mkdir(exist_ok=True)
        for i in selected:
            name=Path(episodes[i]['file']).stem
            export_csv(examples/f'{name}_ground_truth.csv',controls[i],target[i])
            export_csv(examples/f'{name}_prediction.csv',controls[i],prediction[i])
        os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'vehicle_lstm_matplotlib'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
        fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
        for ax,i in zip(axes.flat,selected):
            ax.plot(txy[i,:,0],txy[i,:,1],color='#16776b',lw=2,label='Integrated ground truth')
            ax.plot(pxy[i,:,0],pxy[i,:,1],color='#dc7335',ls='--',label='Integrated LSTM')
            ax.scatter(*txy[i,-1],color='#16776b',s=20);ax.scatter(*pxy[i,-1],color='#dc7335',s=20)
            ax.set_title(f'{episodes[i]["scenario"]}\nADE {distance[i].mean():.2f} m | FDE {final[i]:.2f} m')
            ax.set_xlabel('x (m)');ax.set_ylabel('y (m)');ax.axis('equal');ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
        fig.suptitle('Held-out 10-second rollouts: initial state + driver commands only',fontsize=15)
        fig.savefig(args.run/'test_trajectories.png',dpi=180);plt.close(fig)
        worst=int(ranked[-1]);fig,axes=plt.subplots(5,1,figsize=(12,12),sharex=True,layout='constrained')
        time=np.arange(500)*.02
        for k,ax in enumerate(axes):
            scale=180/np.pi if k<3 else 1
            ax.plot(time,target[worst,:,k]*scale,color='#16776b',label='Ground truth')
            ax.plot(time,prediction[worst,:,k]*scale,color='#dc7335',ls='--',label='LSTM')
            ax.set_ylabel(['Roll (deg)','Pitch (deg)','Yaw rate (deg/s)','Forward (m/s)','Lateral (m/s)'][k]);ax.grid(alpha=.2)
        axes[0].legend();axes[-1].set_xlabel('Time (s)')
        fig.suptitle(f'Worst endpoint error: {episodes[worst]["file"]}')
        fig.savefig(args.run/'worst_episode_states.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
        history=json.loads((args.run/'history.json').read_text())
        ax.plot([e['epoch'] for e in history],[e['validation']['ade_m'] for e in history],label='Validation ADE')
        ax.plot([e['epoch'] for e in history],[e['validation']['fde_m'] for e in history],label='Validation FDE')
        ax.set_xlabel('Epoch');ax.set_ylabel('Trajectory error (m)');ax.legend();ax.grid(alpha=.2)
        fig.savefig(args.run/'training_curve.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:main()
    else:
        with threadpool_limits(limits=1):main()
