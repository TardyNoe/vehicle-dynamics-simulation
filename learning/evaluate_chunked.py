"""Evaluate transformer checkpoints with plain and chunked rollouts on the mixed test split."""
import argparse
import json
from pathlib import Path
from evaluate_transformer import summarize
from numpy_lstm import LSTM
from transformer import DynamicsTransformer
from chunked import HERE, device, load_split, rollout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', action='append', default=[], help='name=path/to/best.pt')
    p.add_argument('--lstm', action='append', default=[], help='name=path/to/best.npz')
    p.add_argument('--settings', default='none,250:0,100:0,100:100,50:100,50:200,25:100')
    p.add_argument('--split', type=Path, default=HERE / 'trained_transformer_mixed/split.json')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    _, sets = load_split(args.split)
    report = {}
    for spec in args.lstm:
        name, path = spec.split('=')
        lstm = LSTM.load(Path(path))[0]
        for h, d in sets.items():
            u, s = d['test']
            r = summarize(lstm.forward(u[:, :-1], s[:, 0])[0], s)
            report.setdefault(h, {})[name] = r
            print(f'{h} {name:40s} ADE={r["ade_m"]:7.2f} FDE={r["fde_m"]:7.2f} median={r["fde_median_m"]:6.2f}', flush=True)
    for spec in args.checkpoint:
        name, path = spec.split('=')
        model = DynamicsTransformer.load(Path(path))[0].to(device())
        for setting in args.settings.split(','):
            chunk, context = (None, 0) if setting == 'none' else map(int, setting.split(':'))
            label = f'{name} [{setting}]'
            for h, d in sets.items():
                u, s = d['test']
                r = summarize(rollout(model, u[:, :-1], s[:, 0], chunk, context), s)
                report.setdefault(h, {})[label] = r
                print(f'{h} {label:40s} ADE={r["ade_m"]:7.2f} FDE={r["fde_m"]:7.2f} median={r["fde_median_m"]:6.2f}',
                      flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
