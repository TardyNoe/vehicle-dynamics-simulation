"""Full-rollout LSTM training using NumPy and manually checked exact gradients."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter
import numpy as np
from numpy_lstm import LSTM,load_episode,geometry,trajectory_loss_gradient,STATES


def prepare(dataset,seed):
    manifest=json.loads((dataset/'manifest.json').read_text())
    episodes=[e for e in manifest['episodes'] if e['status']=='complete']
    split={'train':[],'validation':[],'test':[]};rng=random.Random(seed)
    for family in sorted({e['scenario'] for e in episodes}):
        group=[e for e in episodes if e['scenario']==family];rng.shuffle(group)
        for key,items in [('train',group[:35]),('validation',group[35:42]),('test',group[42:])]:
            split[key].extend(items)
    data={}
    for key,items in split.items():
        values=[load_episode(dataset/e['file']) for e in items]
        data[key]=(np.stack([v[0] for v in values]),np.stack([v[1] for v in values]))
    return split,data


def metrics(prediction,target):
    pxy,pyaw,_=geometry(prediction);txy,tyaw,_=geometry(target)
    distance=np.linalg.norm(pxy-txy,axis=-1);end=distance[:,-1]
    return {'ade_m':float(distance.mean()),'fde_m':float(end.mean()),
            'fde_p95_m':float(np.quantile(end,.95)),'worst_fde_m':float(end.max()),
            'heading_final_mae_deg':float(np.rad2deg(abs(pyaw[:,-1]-tyaw[:,-1])).mean()),
            'state_mae':dict(zip(STATES,np.mean(abs(prediction-target),axis=(0,1)).tolist()))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=150);p.add_argument('--hidden',type=int,default=48)
    p.add_argument('--batch-size',type=int,default=30);p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--mode',choices=['delta','direct'],default='delta')
    p.add_argument('--resume',type=Path);p.add_argument('--drift-weight',type=float,default=1.)
    p.add_argument('--feedback',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    split,data=prepare(args.dataset,args.seed)
    (args.output/'split.json').write_text(json.dumps({k:[{'file':e['file'],'scenario':e['scenario']} for e in v] for k,v in split.items()},indent=2))
    u,s=data['train'];vu,vs=data['validation']
    model=LSTM(s.mean((0,1),dtype=np.float64),s.std((0,1),dtype=np.float64).clip(.001),
               u.mean((0,1),dtype=np.float64),u.std((0,1),dtype=np.float64).clip(.01),hidden=args.hidden,seed=args.seed,mode=args.mode,feedback=args.feedback)
    resume_epoch=0;resume_hash=None
    if args.resume:
        raw=args.resume.read_bytes();resume_hash=hashlib.sha256(raw).hexdigest()
        (args.output/'initial.npz').write_bytes(raw)
        model,previous=LSTM.load(args.output/'initial.npz')
        resume_epoch=previous.get('total_training_epochs',previous['epoch'])
    m={k:np.zeros_like(v) for k,v in model.p.items()};v={k:np.zeros_like(p) for k,p in model.p.items()}
    target_xy,target_heading,_=geometry(s)
    rng=np.random.default_rng(args.seed);step=0;best=float('inf');history=[];started=perf_counter()
    print(json.dumps({'backend':'NumPy','hidden':model.hidden,'mode':model.mode,'feedback':model.feedback,
                      'parameters':sum(p.size for p in model.p.values()),
                      'episodes':{k:len(e) for k,e in split.items()}}),flush=True)
    for epoch in range(1,args.epochs+1):
        loss_sum=0.;order=rng.permutation(len(u))
        drift=args.drift_weight*(1. if args.resume else min(1.,max(0.,(epoch-5)/15)))
        lr=args.lr*(.05+.95*.5*(1+math.cos(math.pi*(epoch-1)/args.epochs)))
        for start in range(0,len(u),args.batch_size):
            index=order[start:start+args.batch_size]
            pred,cache=model.forward(u[index,:-1],s[index,0],True)
            difference=(pred-s[index])/model.std
            state_loss=np.mean(difference**2)
            g=2*difference/(difference.size*model.std)
            path_loss,path_grad=trajectory_loss_gradient(pred,target_xy[index],target_heading[index],drift)
            loss=float(state_loss)+path_loss
            if not np.isfinite(loss):raise RuntimeError('Non-finite training loss.')
            grad=model.backward(g+path_grad,cache)
            norm=math.sqrt(sum(float(np.sum(a*a,dtype=np.float64)) for a in grad.values()))
            step+=1
            for key,parameter in model.p.items():
                gk=grad[key]*min(1.,5/max(norm,1e-12))
                m[key]*=.9;m[key]+=.1*gk
                v[key]*=.999;v[key]+=.001*gk*gk
                parameter-=lr*((m[key]/(1-.9**step))/(np.sqrt(v[key]/(1-.999**step))+1e-8)+1e-5*parameter)
            loss_sum+=loss*len(index)
        if epoch==1 or epoch%5==0 or epoch==args.epochs:
            prediction,_=model.forward(vu[:,:-1],vs[:,0])
            validation=metrics(prediction,vs)
            score=validation['ade_m']+.5*validation['fde_m']+.1*validation['fde_p95_m']
            row={'epoch':epoch,'loss':loss_sum/len(u),'validation':validation,'score':score,'elapsed_s':perf_counter()-started,'lr':lr}
            history.append(row)
            metadata={'epoch':epoch,'validation':validation,'split_seed':args.seed,
                      'total_training_epochs':resume_epoch+epoch,
                      'training':{'max_lr':args.lr,'drift_weight':args.drift_weight,
                                  'resume_checkpoint_sha256':resume_hash,'resume_epoch':resume_epoch},
                      'dataset_manifest_sha256':hashlib.sha256((args.dataset/'manifest.json').read_bytes()).hexdigest(),
                      'state_fields':STATES,'sample_hz':50,'backend':'NumPy','protocol':'initial state + commands only'}
            if score<best:
                best=score;model.save(args.output/'best.npz',metadata)
            model.save(args.output/'last.npz',metadata)
            (args.output/'history.json').write_text(json.dumps(history,indent=2))
            print(f'Epoch {epoch:3d} loss={row["loss"]:.4f} val_ADE={validation["ade_m"]:.3f}m val_FDE={validation["fde_m"]:.3f}m p95={validation["fde_p95_m"]:.3f}m elapsed={row["elapsed_s"]:.1f}s',flush=True)
    print(f'TRAINING_COMPLETE best_validation_score={best:.5f}',flush=True)


if __name__=='__main__':
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        main()
    else:
        with threadpool_limits(limits=1):main()
