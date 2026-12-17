"""Compare BMW-only, fine-tuned and bus-only models on the held-out bus drives.

For each model and start, the learning rate is chosen on validation only.
"""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate_transformer import summarize
from numpy_lstm import geometry
from train_bus import BMW, KINDS, load_bus
from train_mixed import HERE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=HERE / 'runs/bus')
    p.add_argument('--output', type=Path, default=HERE / 'trained_bus')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    split, data = load_bus()
    u, s = data['test']
    truth, families = geometry(s)[0], np.array([e['scenario'] for e in split['test']])
    report, errors = {'models': {}, 'validation': {}}, {}
    for name, kind in KINDS.items():
        checkpoints = {'BMW only': BMW[name]}
        for start, label in [('finetune', 'fine-tuned'), ('scratch', 'bus only')]:
            runs = {}
            for folder in sorted(args.runs.glob(f'{name}_{start}_lr*')):
                history = json.loads((folder / 'history.json').read_text())
                best = min(history, key=lambda e: e['score'])
                runs[folder.name] = {'score': best['score'], 'epoch': best['epoch'], 'last_epoch': history[-1]['epoch'],
                                     'fde_m': best['validation']['fde_m']}
            chosen = min(runs, key=lambda k: runs[k]['score'])
            report['validation'][f'{name} {label}'] = {'chosen': chosen, 'runs': runs}
            checkpoints[label] = args.output / f'{name}_{start}{Path(kind.filename).suffix}'
            shutil.copy(args.runs / chosen / kind.filename, checkpoints[label])
        for label, path in checkpoints.items():
            prediction = kind(kind.cls.load(path)[0]).predict(u, s)
            key = f'{name} {label}'
            report['models'][key] = summarize(prediction, s)
            errors[key] = np.linalg.norm(geometry(prediction)[0] - truth, axis=-1)
    draws = np.random.default_rng(0).integers(0, len(s), (10000, len(s)))
    pairs = [(f'{n} fine-tuned', f'{n} bus only') for n in KINDS] + [
        ('transformer fine-tuned', 'lstm fine-tuned'), ('transformer bus only', 'lstm bus only')]
    report['paired_fde_m'] = {}
    for a, b in pairs:
        d = errors[a][:, -1] - errors[b][:, -1]
        report['paired_fde_m'][f'{a} minus {b}'] = {
            'mean': float(d.mean()), 'ci95': np.quantile(d[draws].mean(1), [.025, .975]).tolist(),
            'first_better': int((d < 0).sum())}
    report['per_scenario_fde_m'] = {f: {k: float(e[families == f, -1].mean()) for k, e in errors.items()}
                                    for f in sorted(set(families))}
    (args.output / 'comparison.json').write_text(json.dumps(report, indent=2))
    for k, v in report['validation'].items():
        print(k, json.dumps(v))
    for k, r in report['models'].items():
        print(f'{k:24s} n={r["episodes"]} ADE={r["ade_m"]:.2f} FDE={r["fde_m"]:.2f} median={r["fde_median_m"]:.2f} '
              f'p95={r["fde_p95_m"]:.2f} worst={r["worst_fde_m"]:.2f}')
    for k, r in report['paired_fde_m'].items():
        print(k, json.dumps(r))
    for f, r in report['per_scenario_fde_m'].items():
        print(f'  {f:18s}', *(f'{x:7.2f}' for x in r.values()))

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained', sharey=True)
    for ax, name, title in zip(axes, KINDS, ['LSTM', 'Transformer']):
        for label, color in [('BMW only', '#999999'), ('bus only', '#dc7335'), ('fine-tuned', '#2a6fbb')]:
            ax.plot(np.arange(s.shape[1]) * .02, errors[f'{name} {label}'].mean(0), color=color, lw=2, label=label)
        ax.set(title=title, xlabel='Time into drive (s)', ylim=(0, 60))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean position error (m)')
    axes[0].legend()
    fig.suptitle('UAZ Bus: 20 held-out 30-second drives')
    fig.savefig(args.output / 'error_over_time.png', dpi=150)


if __name__ == '__main__':
    main()
