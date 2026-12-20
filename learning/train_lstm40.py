"""Fine-tune the LSTM on all four BMW groups (10 s, 30 s, 40 s maneuvers and 40 s
combinations). --hidden 128 widens the starting LSTM; --no-40 keeps only 10 s and 30 s.

Same recipe as `train_mixed.py --model lstm` (fine-tune trained_v2, same split,
batches, loss, optimizer, schedule and checkpoint score), plus:
--split-seed  keeps the data split fixed while --seed changes batch order, so
              several seeds can be ensembled without test leakage.
--noise       Gaussian noise (in normalized state units) added to the state the
              LSTM reads back at each step, during training only. The
              integration itself stays clean, so the model learns to correct
              errors in its own feedback.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from numpy_lstm import LSTM, DT, sigmoid, geometry as np_geometry, trajectory_loss_gradient
from data40 import prepare_all, BATCH
from train_numpy import metrics

HERE = Path(__file__).resolve().parent


class NoisyLSTM(LSTM):
    noise, rng = 0., None

    def _forward_feedback(self, controls, initial, training):
        if not (training and self.noise):
            return super()._forward_feedback(controls, initial, training)
        p = self.p; batch, steps, _ = controls.shape; hidden = self.hidden
        u = (controls - self.umean) / self.ustd; z0 = (initial - self.mean) / self.std
        x = np.empty((batch, steps, 8), dtype=u.dtype)
        hs = np.empty((batch, steps + 1, hidden), dtype=u.dtype); cs = np.empty_like(hs)
        hs[:, 0], cs[:, 0] = self.memory(initial)
        gates = np.empty((batch, steps, 4 * hidden), dtype=u.dtype)
        z = np.empty((batch, steps + 1, 5), dtype=u.dtype); z[:, 0] = z0
        noise = (self.rng.standard_normal((batch, steps, 5)) * self.noise).astype(u.dtype)
        noise[:, 0] = 0
        for t in range(steps):
            x[:, t] = np.concatenate([u[:, t], z[:, t] + noise[:, t]], axis=1)
            a = x[:, t] @ p['wx'] + hs[:, t] @ p['wh'] + p['b']
            i, f, g, o = np.split(a, 4, axis=1)
            i, f, o = sigmoid(i), sigmoid(f), sigmoid(o); g = np.tanh(g)
            cs[:, t + 1] = f * cs[:, t] + i * g; hs[:, t + 1] = o * np.tanh(cs[:, t + 1])
            z[:, t + 1] = z[:, t] + DT * (hs[:, t + 1] @ p['wo'] + p['bo'])
            gates[:, t] = np.concatenate([i, f, g, o], 1)
        prediction = z * self.std + self.mean; prediction[:, 0] = initial
        return prediction, (x, z0, hs, cs, gates)


def widen(old, hidden, seed):
    """Function-preserving widening: new units start with no effect on the old ones or the output."""
    H, N = old.hidden, hidden
    rng = np.random.default_rng(seed)
    new = NoisyLSTM(old.mean, old.std, old.umean, old.ustd, hidden=N, seed=seed, mode=old.mode, feedback=old.feedback)
    p, q = old.p, new.p
    small = lambda shape: (rng.normal(size=shape) * .05).astype(np.float32)
    q['wx'] = small((8, 4 * N)); q['wh'] = small((N, 4 * N)); q['b'] = np.zeros(4 * N, np.float32)
    q['b'][N:2 * N] = np.linspace(2, 6, N)
    for k in range(4):
        q['wx'][:, k * N:k * N + H] = p['wx'][:, k * H:(k + 1) * H]
        q['wh'][:H, k * N:k * N + H] = p['wh'][:, k * H:(k + 1) * H]
        q['wh'][H:, k * N:k * N + H] = 0
        q['b'][k * N:k * N + H] = p['b'][k * H:(k + 1) * H]
    q['wi'] = small((5, 2 * N)); q['bi'] = np.zeros(2 * N, np.float32)
    q['wi'][:, :H] = p['wi'][:, :H]; q['wi'][:, N:N + H] = p['wi'][:, H:]
    q['bi'][:H] = p['bi'][:H]; q['bi'][N:N + H] = p['bi'][H:]
    q['wo'] = np.zeros((N, 5), np.float32); q['wo'][:H] = p['wo']; q['bo'] = p['bo'].copy()
    return new


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--init', type=Path, default=HERE / 'trained_v2/best.npz')
    a.add_argument('--dataset', type=Path, default=HERE.parent / 'datasets')
    a.add_argument('--epochs', type=int, default=80)
    a.add_argument('--lr', type=float, default=.001)
    a.add_argument('--noise', type=float, default=0.)
    a.add_argument('--seed', type=int, default=42)
    a.add_argument('--split-seed', type=int, default=42)
    a.add_argument('--hidden', type=int, default=0, help='Widen the initial LSTM to this many units.')
    a.add_argument('--no-40', action='store_true')
    args = a.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    model = NoisyLSTM.load(args.init)[0]
    if args.hidden and args.hidden != model.hidden:
        model = widen(model, args.hidden, args.seed)
    model.noise, model.rng = args.noise, np.random.default_rng(args.seed + 1000)
    shared = {k: torch.from_numpy(v).requires_grad_() for k, v in model.p.items()}
    splits, sets = prepare_all(args.dataset, args.split_seed, not args.no_40)
    (args.output / 'split.json').write_text(json.dumps(
        {h: {k: [{'file': e['file'], 'scenario': e['scenario']} for e in v] for k, v in split.items()}
         for h, split in splits.items()}, indent=2))
    sizes = {h: BATCH[h] for h in sets}
    batches = sum(math.ceil(len(sets[h]['train'][0]) / n) for h, n in sizes.items())
    total, warmup, step = args.epochs * batches, min(3, args.epochs) * batches, 0
    optimizer = torch.optim.AdamW(list(shared.values()), lr=args.lr, weight_decay=1e-5)
    meta = {'init': str(args.init), 'hidden': model.hidden, 'groups': list(sets), 'epochs_planned': args.epochs, 'noise': args.noise, 'seed': args.seed,
            'split_seed': args.split_seed, 'max_lr': args.lr, 'sample_hz': 50,
            'protocol': 'initial state + commands only'}
    best, history, started = float('inf'), [], perf_counter()
    for epoch in range(args.epochs + 1):
        losses = []
        if epoch:
            plan = [(h, i) for h, n in sizes.items()
                    for i in np.array_split(rng.permutation(len(sets[h]['train'][0])),
                                            math.ceil(len(sets[h]['train'][0]) / n))]
            for j in rng.permutation(len(plan)):
                horizon, index = plan[j]
                step += 1
                for group in optimizer.param_groups:
                    group['lr'] = args.lr * min(step / warmup, .02 + .49 * (1 + math.cos(math.pi * step / total)))
                u, s = (x[index] for x in sets[horizon]['train'])
                prediction, cache = model.forward(u[:, :-1], s[:, 0], True)
                difference = (prediction - s) / model.std
                xy, heading, _ = np_geometry(s)
                path_loss, path_gradient = trajectory_loss_gradient(prediction, xy, heading)
                gradient = model.backward(2 * difference / (difference.size * model.std) + path_gradient, cache)
                for k, v in gradient.items():
                    shared[k].grad = torch.from_numpy(np.asarray(v, np.float32))
                loss = float(np.mean(difference ** 2)) + path_loss
                if not math.isfinite(loss):
                    raise RuntimeError('Non-finite training loss.')
                torch.nn.utils.clip_grad_norm_(list(shared.values()), 5.)
                optimizer.step()
                losses.append(loss)
        if epoch > 1 and epoch % 5 and epoch != args.epochs:
            continue
        validation = {h: metrics(model.forward(sets[h]['validation'][0][:, :-1], sets[h]['validation'][1][:, 0])[0],
                                 sets[h]['validation'][1]) for h in sizes}
        score = math.sqrt(math.prod(v['ade_m'] + .5 * v['fde_m'] + .1 * v['fde_p95_m']
                                    for v in validation.values()))
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)) if losses else None,
                        'validation': validation, 'score': score, 'elapsed_s': perf_counter() - started})
        if score < best:
            best = score
            model.save(args.output / 'best.npz', {**meta, 'epoch': epoch, 'validation': validation})
        (args.output / 'history.json').write_text(json.dumps(history, indent=2))
        print(f'Epoch {epoch:3d} score={score:.3f} ' + ' '.join(
            f'{h}: ADE={v["ade_m"]:.2f} FDE={v["fde_m"]:.2f}' for h, v in validation.items())
            + f' elapsed={history[-1]["elapsed_s"]:.0f}s', flush=True)
    print(f'TRAINING_COMPLETE best_score={best:.4f}', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):
        torch.set_num_threads(1)
        main()
