"""Compare both models before and after mixed 10 s / 30 s training."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate_transformer import load_long, stack, summarize
from numpy_lstm import LSTM, geometry, load_episode
from transformer import DynamicsTransformer, predict

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'datasets'
OUT = HERE / 'trained_transformer_mixed'
RUNS = {'LSTM before': 'trained_v2', 'LSTM retrained': 'trained_lstm_mixed',
        'Transformer before': 'trained_transformer', 'Transformer retrained': 'trained_transformer_mixed'}
STYLE = {'LSTM before': ('#dc7335', ':'), 'LSTM retrained': ('#dc7335', '-'),
         'Transformer before': ('#2a6fbb', ':'), 'Transformer retrained': ('#2a6fbb', '-')}


def rollout(name, u, s):
    folder = HERE / RUNS[name]
    if name.startswith('LSTM'):
        return LSTM.load(folder / 'best.npz')[0].forward(u[:, :-1], s[:, 0])[0]
    return predict(DynamicsTransformer.load(folder / 'best.pt')[0], u[:, :-1], s[:, 0])


def main():
    splits = json.loads((OUT / 'split.json').read_text())
    assert splits == json.loads((HERE / 'trained_lstm_mixed/split.json').read_text()), 'Splits differ.'
    report, curves = {}, {}
    for horizon, split in splits.items():
        files = {k: {Path(e['file']).name for e in v} for k, v in split.items()}
        assert not files['test'] & (files['train'] | files['validation'])
        if horizon == '10s':
            u, s = stack([DATA / e['file'] for e in split['test']], load_episode)
        else:
            u, s = stack([DATA / 'test_30s_500_20261214' / Path(e['file']).name for e in split['test']], load_long)
        truth, families = geometry(s)[0], np.array([e['scenario'] for e in split['test']])
        predictions = {name: rollout(name, u, s) for name in RUNS}
        errors = {k: np.linalg.norm(geometry(q)[0] - truth, axis=-1) for k, q in predictions.items()}
        curves[horizon] = {k: e.mean(0) for k, e in errors.items()}
        a, b = errors['Transformer retrained'], errors['LSTM retrained']
        draws = np.random.default_rng(0).integers(0, len(a), (10000, len(a)))
        paired = {}
        for key, d in [('ade_m', a.mean(1) - b.mean(1)), ('fde_m', a[:, -1] - b[:, -1])]:
            paired[key] = {'mean': float(d.mean()), 'ci95': np.quantile(d[draws].mean(1), [.025, .975]).tolist(),
                           'transformer_better': int((d < 0).sum())}
        report[horizon] = {'models': {k: summarize(q, s) for k, q in predictions.items()},
                           'transformer_minus_lstm_retrained': paired,
                           'per_scenario_fde_m': {f: {k: float(e[families == f, -1].mean()) for k, e in errors.items()}
                                                  for f in sorted(set(families))}}
        print(f'== {horizon}')
        for k, r in report[horizon]['models'].items():
            print(f'{k:22s} n={r["episodes"]} ADE={r["ade_m"]:.2f} FDE={r["fde_m"]:.2f} median={r["fde_median_m"]:.2f} '
                  f'p95={r["fde_p95_m"]:.2f} worst={r["worst_fde_m"]:.2f}')
        print(json.dumps(paired))
        for f, r in report[horizon]['per_scenario_fde_m'].items():
            print(f'  {f:20s}', *(f'{x:7.2f}' for x in r.values()))
    (OUT / 'comparison.json').write_text(json.dumps(report, indent=2))

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for ax, (horizon, lines) in zip(axes, curves.items()):
        for k, y in lines.items():
            ax.plot(np.arange(len(y)) * .02, y, color=STYLE[k][0], ls=STYLE[k][1], lw=2, label=k)
        ax.set(title=f'{horizon[:-1]}-second test drives', xlabel='Time into drive (s)', ylabel='Mean position error (m)')
        ax.grid(alpha=.2)
    axes[1].set_ylim(0, 60)
    axes[0].legend()
    fig.savefig(OUT / 'error_over_time.png', dpi=150)


if __name__ == '__main__':
    main()
