"""Loss ablation: fine-tune the BMW LSTM on all four BMW groups with or without window loss terms.

The window terms penalize the change of heading error and forward-distance error
over 2, 5 and 10 s windows (see numpy_lstm.window_loss_gradient). Each run starts
from one of the two starting checkpoints in report_runs/ and trains for 32 epochs.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from numpy_lstm import DT, STATES, LSTM, geometry, load_episode, trajectory_loss_gradient

from functools import lru_cache
from data40 import prepare_all

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'report_runs'
DATASETS = ROOT.parent / 'datasets'
SETS = ('10', '30', '40', 'new40')
GROUP = {'10': '10s', '30': '30s', '40': '40s', 'new40': '40c'}
LENGTH = {'10': 500, '30': 1500, '40': 2000, 'new40': 2000}
CONFIGS = {
    'control': (RUNS / 'loss_start_40s.npz', 0., 0.),
    'heading_distance': (RUNS / 'loss_start_40s.npz', .05, .06),
    'stronger_window_loss': (RUNS / 'loss_start_40s.npz', .40, .25),
    'heading_distance_mixed_start': (RUNS / 'loss_start_mixed.npz', .05, .06),
}
CASES = {'10': (10,), '30': (30,), '40': (30, 40), 'new40': (30, 40)}


def distance(states):
    u = states[:, :, 3]
    increments = .5 * DT * (u[:, :-1] + u[:, 1:])
    return np.concatenate([np.zeros_like(u[:, :1]), np.cumsum(increments, axis=1)], 1)


@lru_cache(maxsize=1)
def _sets():
    return prepare_all(DATASETS, 42)[1]


def load(part):
    """The fixed train / validation / test drives of the four BMW groups (same split as data40.py)."""
    return {key: _sets()[GROUP[key]][part] for key in SETS}


def measurements(model, data):
    curves, stats = {}, {}
    for key, (u, s) in data.items():
        pred, _ = model.forward(u[:, :-1], s[:, 0])
        xy, heading, _ = geometry(pred)
        ref_xy, ref_heading, _ = geometry(s)
        error = np.linalg.norm(xy - ref_xy, axis=-1)
        curves[key] = error
        for t in CASES[key]:
            end = 50*t
            last = error[:, end-1]
            stats[f'{key}@{t}'] = {
                'mean_m': float(last.mean()), 'p95_m': float(np.quantile(last, .95)),
                'mean_path_m': float(error[:, :end].mean()),
                'heading_mae_deg': float(np.rad2deg(abs(heading[:, end-1]-ref_heading[:, end-1])).mean()),
                'forward_distance_mae_m': float(abs(distance(pred[:, :end])[:, -1]-distance(s[:, :end])[:, -1]).mean()),
                'state_mae': dict(zip(STATES, abs(pred[:, :end]-s[:, :end]).mean((0,1)).tolist())),
            }
    return stats, curves


def score(rows, reference):
    # Prioritize the 30- and 40-second sets. Within 40-second sets,
    # prioritize the complete rollout over its 30-second prefix.
    weights = {'10@10': .1, '30@30': .25, '40@30': .075, '40@40': .225,
               'new40@30': .0875, 'new40@40': .2625}
    return sum(weight * sum(component * rows[key][metric] / max(reference[key][metric], .01)
                            for metric, component in (('mean_m', .65), ('p95_m', .15), ('mean_path_m', .20)))
               for key, weight in weights.items())


def train(config, epochs, lr, seed):
    data, validation = load('train'), load('validation')
    source, heading_weight, distance_weight = CONFIGS[config]
    model, _ = LSTM.load(source)
    reference = measurements(LSTM.load(CONFIGS['control'][0])[0], validation)[0]
    targets = {key: (*geometry(s)[:2], distance(s)) for key, (_, s) in data.items()}
    rng = np.random.default_rng(seed)
    mean = {key: np.zeros_like(param) for key, param in model.p.items()}
    variance = {key: np.zeros_like(param) for key, param in model.p.items()}
    output = RUNS / f'loss_{config}'
    output.mkdir(exist_ok=True)
    best = float('inf')
    history = []
    step = 0
    start = perf_counter()
    for epoch in range(epochs + 1):
        rate = lr * (.18 + .82 * .5 * (1 + np.cos(np.pi * max(epoch - 1, 0) / epochs)))
        losses = []
        if epoch:
            batches = []
            for key, (controls, _) in data.items():
                order = rng.permutation(len(controls))
                batches.extend((key, order[i:i+36]) for i in range(0, len(order), 36))
            for batch in rng.permutation(len(batches)):
                key, indices = batches[batch]
                u, s = data[key]
                target = s[indices]
                xy, heading, traveled = targets[key]
                prediction, cache = model.forward(u[indices, :-1], target[:, 0], True)
                delta = (prediction - target) / model.std
                value = np.mean(delta**2)
                grad = 2 * delta / (delta.size * model.std)
                checkpoints = None if LENGTH[key] == 2000 else np.arange(249, LENGTH[key], 250)
                loss, path_grad = trajectory_loss_gradient(
                    prediction, xy[indices], heading[indices], .1, endpoints=checkpoints,
                    window_heading_weight=heading_weight, window_distance_weight=distance_weight,
                    target_distance=traveled[indices],
                )
                value += loss
                if not np.isfinite(value):
                    raise RuntimeError(f'Non-finite training loss for {config}')
                gradients = model.backward(grad + path_grad, cache)
                norm = np.sqrt(sum(np.sum(g**2, dtype=np.float64) for g in gradients.values()))
                step += 1
                for name, param in model.p.items():
                    g = gradients[name] * min(1., 5 / max(norm, 1e-12))
                    mean[name] = .9 * mean[name] + .1*g
                    variance[name] = .999 * variance[name] + .001*g**2
                    param -= rate * (mean[name] / (1 - .9**step) /
                                     (np.sqrt(variance[name] / (1 - .999**step)) + 1e-8) + 1e-5*param)
                losses.append(float(value))
        if epoch % 2 == 0 or epoch == epochs:
            rows, _ = measurements(model, validation)
            value = score(rows, reference)
            record = {'epoch': epoch, 'validation': rows, 'score': value,
                      'elapsed_s': perf_counter()-start, 'loss': float(np.mean(losses)) if losses else None}
            history.append(record)
            metadata = {'experiment': config, 'seed': seed, 'initial_lr': lr,
                        'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                        'training_counts': {key: len(u) for key, (u, _) in data.items()},
                        'window_weights': {'heading': heading_weight, 'distance': distance_weight}, **record}
            if epoch and value < best:
                model.save(output / 'best.npz', metadata)
                best = value
            (output / 'history.json').write_text(json.dumps(history, indent=2))
            model.save(output / 'last.npz', metadata)
            print(f'{config} epoch {epoch}: score={value:.3f}, best={best:.3f}, '
                  f'30s={rows["30@30"]["mean_m"]:.2f}m, 40s={rows["40@40"]["mean_m"]:.2f}m, '
                  f'new40s={rows["new40@40"]["mean_m"]:.2f}m, {record["elapsed_s"]:.0f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=CONFIGS)
    parser.add_argument('--epochs', type=int, default=32)
    parser.add_argument('--lr', type=float, default=.00016)
    parser.add_argument('--seed', type=int, default=137)
    args = parser.parse_args()
    train(args.action, args.epochs, args.lr, args.seed)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
