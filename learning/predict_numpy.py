"""Generate a viewer-compatible prediction using only initial state + commands."""
import argparse
from pathlib import Path
import numpy as np
from numpy_lstm import LSTM,load_inputs,export_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    model,_=LSTM.load(args.checkpoint)
    controls,initial=load_inputs(args.csv)
    state=initial[None].copy();memory=model.memory(state);prediction=[state[0].copy()]
    for command in controls[:-1]:
        state,memory=model.step(command[None],state,memory);prediction.append(state[0].copy())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    export_csv(args.output,controls,np.asarray(prediction))
    print(f'Predicted {len(prediction)} states using only measured row 0. Output: {args.output}')


if __name__=='__main__':main()
