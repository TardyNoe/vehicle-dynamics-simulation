"""Compare the transformer with LSTM v2 on the same held-out drives."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy_lstm import LSTM, load_episode, load_inputs, geometry, export_csv, STATES
from train_numpy import metrics
from transformer import DynamicsTransformer, predict

HERE = Path(__file__).resolve().parent
COLORS = {'truth': '#222222', 'lstm_v2': '#dc7335', 'transformer': '#2a6fbb'}
LABELS = {'truth': 'Ground truth', 'lstm_v2': 'LSTM v2', 'transformer': 'Transformer'}


def summarize(prediction, target):
    final = np.linalg.norm(geometry(prediction)[0][:, -1] - geometry(target)[0][:, -1], axis=-1)
    return {'episodes': len(target), **metrics(prediction, target), 'fde_median_m': float(np.median(final)),
            'fraction_endpoint_under_1m': float(np.mean(final < 1))}


def load_long(path):
    """Like load_episode, for drives of any length."""
    import csv
    with path.open(newline='') as f:
        states = np.array([[float(r[k]) for k in STATES] for r in csv.DictReader(f)], np.float32)
    return load_inputs(path)[0], states


def stack(paths, loader):
    return tuple(map(np.stack, zip(*(loader(path) for path in paths))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=HERE / 'trained_transformer')
    p.add_argument('--lstm', type=Path, default=HERE / 'trained_v2')
    p.add_argument('--dataset', type=Path, default=HERE.parent / 'datasets')
    args = p.parse_args()
    transformer, saved = DynamicsTransformer.load(args.run / 'best.pt')
    lstm, _ = LSTM.load(args.lstm / 'best.npz')
    models = {'lstm_v2': lambda u, s: lstm.forward(u, s)[0], 'transformer': lambda u, s: predict(transformer, u, s)}

    split = json.loads((args.run / 'split.json').read_text())
    names = {k: {Path(e['file']).name for e in v} for k, v in split.items()}
    reference = json.loads((args.lstm / 'split.json').read_text())
    assert names == {k: {Path(e['file']).name for e in v} for k, v in reference.items()}, 'Splits differ.'
    assert not names['test'] & (names['train'] | names['validation'])

    episodes = split['test']
    u, s = stack([args.dataset / e['file'] for e in episodes], load_episode)
    predictions = {k: f(u[:, :-1], s[:, 0]) for k, f in models.items()}
    original = np.array(['batch_600_' in e['file'] for e in episodes])
    families = np.array([e['scenario'] for e in episodes])
    groups = {'all': original | ~original, 'original': original, 'new': ~original}
    report = {'transformer': {'epoch': saved['epoch'], 'parameters': saved['parameters']},
              'lstm_v2': {'parameters': sum(a.size for a in lstm.p.values())},
              'test_10s': {g: {k: summarize(q[m], s[m]) for k, q in predictions.items()} for g, m in groups.items()},
              'test_10s_per_scenario_fde_m': {
                  f: {k: metrics(q[families == f], s[families == f])['fde_m'] for k, q in predictions.items()}
                  for f in sorted(set(families))}}

    folder = args.dataset / 'test_30s_500_20261214'
    long_u, long_s = stack(sorted(folder.glob('[0-9]*.csv')), load_long)
    report['test_30s'] = {k: summarize(f(long_u[:, :-1], long_s[:, 0]), long_s) for k, f in models.items()}
    (args.run / 'comparison.json').write_text(json.dumps(report, indent=2))

    for title, results in [('10 s test', report['test_10s']['all']), ('10 s, original families', report['test_10s']['original']),
                           ('10 s, new families', report['test_10s']['new']), ('30 s test', report['test_30s'])]:
        for k, r in results.items():
            print(f'{title:26s} {k:12s} n={r["episodes"]:3d} ADE={r["ade_m"]:.3f} FDE={r["fde_m"]:.3f} '
                  f'median={r["fde_median_m"]:.3f} p95={r["fde_p95_m"]:.3f} worst={r["worst_fde_m"]:.3f}')

    truth = geometry(s)[0]
    paths = {k: geometry(q)[0] for k, q in predictions.items()}
    final = np.linalg.norm(paths['transformer'][:, -1] - truth[:, -1], axis=-1)
    ranked = np.argsort(final)
    selected = [int(ranked[int((len(ranked) - 1) * q)]) for q in (0, .25, .5, .75, .9, 1)]
    (args.run / 'examples').mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), layout='constrained')
    for ax, i in zip(axes.flat, selected):
        stem = Path(episodes[i]['file']).stem
        export_csv(args.run / f'examples/{stem}_ground_truth.csv', u[i], s[i])
        export_csv(args.run / f'examples/{stem}_prediction.csv', u[i], predictions['transformer'][i])
        ax.plot(*truth[i].T, color=COLORS['truth'], lw=2.5, label=LABELS['truth'])
        for k, style in [('lstm_v2', ':'), ('transformer', '--')]:
            ax.plot(*paths[k][i].T, color=COLORS[k], ls=style, lw=2, label=LABELS[k])
        ends = {k: np.linalg.norm(paths[k][i, -1] - truth[i, -1]) for k in paths}
        ax.set_title(f'{families[i]}\nend error: LSTM {ends["lstm_v2"]:.2f} m, transformer {ends["transformer"]:.2f} m')
        ax.set(xlabel='x (m)', ylabel='y (m)')
        ax.axis('equal')
        ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle('Held-out 10 s drives, from best to worst transformer endpoint error')
    fig.savefig(args.run / 'test_trajectories.png', dpi=150)
    plt.close(fig)

    history = json.loads((args.run / 'history.json').read_text())
    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    for key, label, color in [('ade_m', 'Mean path error', '#2a6fbb'), ('fde_m', 'Mean endpoint error', '#16776b')]:
        ax.plot([e['epoch'] for e in history], [e['validation'][key] for e in history], label=label, color=color)
    ax.set(xlabel='Epoch', ylabel='Validation error (m)', yscale='log')
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(args.run / 'training_curve.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
