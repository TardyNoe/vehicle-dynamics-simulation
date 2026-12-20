"""LSTM transfer to the UAZ bus: fine-tune a BMW checkpoint on the 70 training drives of Bus_dataset."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'report_runs'
DATA=ROOT.parent/'Bus_dataset'
from numpy_lstm import LSTM, geometry, load_episode, trajectory_loss_gradient
from train_loss_ablation import distance

SELECTED=RUNS/'loss_heading_distance_mixed_start'/'best.npz'
CONFIGS={
    'original_loss': (SELECTED, 0., 0.),
    'window_loss': (SELECTED, .05, .06),
    'alternate_bmw_start': (RUNS/'loss_stronger_window_loss'/'best.npz', .05, .06),
}


def load_parts(parts):
    split=json.loads((DATA/'split.json').read_text())
    manifest=json.loads((DATA/'manifest.json').read_text())
    expected={row['file']:row['sha256'] for row in manifest['episodes'] if row['status']=='complete'}
    files=[row['file'] for group in split.values() for row in group]
    if len(files)!=100 or len(set(files))!=100 or set(files)!=set(expected):
        raise ValueError('Expected the fixed split of 100 distinct UAZ drives.')
    result={}
    for part in parts:
        episodes=[]
        for row in split[part]:
            path=DATA/row['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=expected[path.name]:
                raise ValueError(f'Checksum failed for {path.name}')
            episodes.append(load_episode(path,1500))
        result[part]=(*map(np.stack,zip(*episodes)),split[part])
    return result


def error_curves(model, u, s):
    prediction,_=model.forward(u[:,:-1],s[:,0])
    if not np.isfinite(prediction).all() or not np.allclose(prediction[:,0],s[:,0]):
        raise ValueError('Invalid command-only rollout')
    return prediction,np.linalg.norm(geometry(prediction)[0]-geometry(s)[0],axis=-1)


def metrics(error):
    endpoint=error[:,-1]
    return dict(ade_m=float(error.mean()),fde_m=float(endpoint.mean()),
                fde_p95_m=float(np.quantile(endpoint,.95)),worst_fde_m=float(endpoint.max()),
                fde_by_horizon_m=error[:,[499,999,1499]].mean(0).tolist())


def train(config, epochs, lr, seed):
    data=load_parts(('train','validation'))
    u,s,_=data['train']
    vu,vs,_=data['validation']
    source,heading_weight,distance_weight=CONFIGS[config]
    model,_=LSTM.load(source)
    target_xy,target_heading,_=geometry(s)
    traveled=distance(s)
    first={key:np.zeros_like(param) for key,param in model.p.items()}
    second={key:np.zeros_like(param) for key,param in model.p.items()}
    folder=RUNS/f'bus_{config}'
    folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(seed)
    total_steps=0
    history=[]
    best=float('inf')
    start=perf_counter()
    for epoch in range(1,epochs+1):
        rate=lr*(.05+.95*.5*(1+np.cos(np.pi*(epoch-1)/epochs)))
        order=rng.permutation(len(u))
        losses=[]
        for offset in range(0,len(order),14):
            index=order[offset:offset+14]
            target=s[index]
            pred,cache=model.forward(u[index,:-1],target[:,0],True)
            delta=(pred-target)/model.std
            path_loss,path_grad=trajectory_loss_gradient(
                pred,target_xy[index],target_heading[index],.15,
                window_heading_weight=heading_weight,window_distance_weight=distance_weight,
                target_distance=traveled[index],
            )
            loss=float(np.mean(delta**2))+path_loss
            if not np.isfinite(loss):
                raise ValueError(f'Non-finite training loss at {config} epoch {epoch}')
            losses.append(loss)
            grad=model.backward(2*delta/(delta.size*model.std)+path_grad,cache)
            norm=np.sqrt(sum(np.sum(g**2,dtype=np.float64) for g in grad.values()))
            total_steps+=1
            for key,parameter in model.p.items():
                g=grad[key]*min(1.,5/max(norm,1e-12))
                first[key]=.9*first[key]+.1*g
                second[key]=.999*second[key]+.001*g**2
                parameter-=rate*(first[key]/(1-.9**total_steps)/
                                 (np.sqrt(second[key]/(1-.999**total_steps))+1e-8)+1e-5*parameter)
        if epoch==1 or epoch%5==0 or epoch==epochs:
            _,error=error_curves(model,vu,vs)
            row=metrics(error)
            score=row['ade_m']+.5*row['fde_m']+.1*row['fde_p95_m']
            record={'epoch':epoch,'validation':row,'score':score,'loss':float(np.mean(losses))}
            history.append(record)
            metadata=dict(record, config=config,seed=seed, initial_lr=lr, source=str(source),
                          initial_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                          split_sha256=hashlib.sha256((DATA/'split.json').read_bytes()).hexdigest(),
                          heading_weight=heading_weight,distance_weight=distance_weight)
            if score<best:
                model.save(folder/'best.npz',metadata)
                best=score
            model.save(folder/'last.npz',metadata)
            (folder/'history.json').write_text(json.dumps(history,indent=2))
            print(f'{config} epoch {epoch}: FDE={row["fde_m"]:.2f}m, score={score:.3f}, '
                  f'best={best:.3f}, {perf_counter()-start:.0f}s',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',choices=CONFIGS)
    parser.add_argument('--epochs',type=int,default=140)
    parser.add_argument('--lr',type=float,default=.0004)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        train(args.config,args.epochs,args.lr,args.seed)
