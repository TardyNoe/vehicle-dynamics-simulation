"""Generate a viewer-compatible prediction using only initial state + commands."""
import argparse
from pathlib import Path
import torch
from numpy_lstm import load_inputs, export_csv
from transformer import DynamicsTransformer


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path(__file__).parent / 'trained_transformer/best.pt')
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    model, _ = DynamicsTransformer.load(args.checkpoint)
    controls, initial = load_inputs(args.csv)
    state = torch.from_numpy(initial[None])
    memory, prediction = model.memory(state), [state]
    for command in torch.from_numpy(controls[:-1]):
        state, memory = model.step(command[None], memory)
        prediction.append(state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_csv(args.output, controls, torch.cat(prediction).numpy())
    print(f'Predicted {len(prediction)} states using only measured row 0. Output: {args.output}')


if __name__ == '__main__':
    main()
