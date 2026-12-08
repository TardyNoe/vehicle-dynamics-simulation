"""Export median-ranked held-out examples from all families plus the worst run."""
import argparse
import json
from pathlib import Path
import numpy as np
from numpy_lstm import LSTM,load_episode,geometry,export_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--split',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    model,_=LSTM.load(args.checkpoint)
    episodes=json.loads(args.split.read_text())['test']
    values=[load_episode(args.dataset/e['file']) for e in episodes]
    controls=np.stack([v[0] for v in values]);truth=np.stack([v[1] for v in values])
    prediction,_=model.forward(controls[:,:-1],truth[:,0])
    gt_xy,_,_=geometry(truth);pr_xy,_,_=geometry(prediction)
    errors=np.linalg.norm(gt_xy-pr_xy,axis=-1)
    selected=[]
    for family in sorted({e['scenario'] for e in episodes}):
        indices=sorted([i for i,e in enumerate(episodes) if e['scenario']==family],key=lambda i:errors[i,-1])
        selected.append((indices[len(indices)//2],'median-ranked within scenario family'))
    worst=int(np.argmax(errors[:,-1]))
    if worst not in [i for i,_ in selected]:selected.append((worst,'worst held-out endpoint drift'))
    args.output.mkdir(parents=True,exist_ok=True)
    index=[]
    for i,reason in selected:
        stem=Path(episodes[i]['file']).stem
        export_csv(args.output/f'{stem}_ground_truth.csv',controls[i],truth[i])
        export_csv(args.output/f'{stem}_prediction.csv',controls[i],prediction[i])
        index.append({'file':episodes[i]['file'],'scenario':episodes[i]['scenario'],'selection':reason,
                      'ade_m':float(errors[i].mean()),'fde_m':float(errors[i,-1])})
    (args.output/'index.json').write_text(json.dumps({'protocol':'Same initial state and commands; no measured-state resets.',
        'selection':'One median-ranked test episode per family, plus the worst test episode. No weight selection or retraining.',
        'cases':index},indent=2)+'\n')
    print(f'Exported {len(selected)} comparisons covering {len({e["scenario"] for e in episodes})} scenario families.')


if __name__=='__main__':
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:main()
    else:
        with threadpool_limits(limits=1):main()
