"""Test results of the loss ablation (report: loss ablation table)."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from numpy_lstm import LSTM
from train_loss_ablation import CONFIGS, RUNS, load, measurements


def main():
    data = load('test')
    report, curves = {}, {}
    for name in CONFIGS:
        model, metadata = LSTM.load(RUNS / f'loss_{name}' / 'best.npz')
        stats, curves[name] = measurements(model, data)
        report[name] = {'epoch': metadata.get('epoch'), 'validation_score': metadata['score'], 'test': stats}
        print(f"{name:30s}" + ''.join(f"  {key} {stats[key]['mean_m']:6.2f} m" for key in ('10@10', '30@30', '40@40', 'new40@40')))
    rng = np.random.default_rng(413)
    paired = {}
    for key, t in (('30', 30), ('40', 40), ('new40', 40)):
        delta = curves['heading_distance'][key][:, 50*t-1] - curves['control'][key][:, 50*t-1]
        draw = rng.integers(len(delta), size=(10000, len(delta)))
        paired[f'{key}@{t}'] = {'change_m': float(delta.mean()),
                                'ci95_m': np.quantile(delta[draw].mean(1), [.025, .975]).tolist()}
    (RUNS / 'loss_ablation.json').write_text(json.dumps(
        {'models': report, 'window_loss_vs_control': paired}, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
