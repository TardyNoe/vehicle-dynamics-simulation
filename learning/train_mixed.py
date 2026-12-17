"""Fine-tune the LSTM or the transformer on 10 s and 30 s drives together.

Both models share the data split, batches, loss, optimizer, learning-rate
schedule and checkpoint selection, so the results are comparable.
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from evaluate_transformer import load_long, stack
from numpy_lstm import LSTM, geometry as np_geometry, trajectory_loss_gradient
from train_numpy import prepare, metrics
from transformer import DynamicsTransformer, geometry, predict, trajectory_loss

HERE = Path(__file__).resolve().parent
LONG = 'test_30s_500_20261214'


def prepare_mixed(dataset, seed):
    """Original 10 s split, plus a 35/7/8 split of every 30 s family."""
    split, data = prepare(dataset, seed)
    splits, sets = {'10s': split}, {'10s': data}
    episodes = json.loads((dataset / LONG / 'manifest.json').read_text())['episodes']
    rng, long = random.Random(seed), {'train': [], 'validation': [], 'test': []}
    for family in sorted({e['scenario'] for e in episodes}):
        group = [e for e in episodes if e['scenario'] == family]
        rng.shuffle(group)
        for key, items in [('train', group[:35]), ('validation', group[35:42]), ('test', group[42:])]:
            long[key].extend(items)
    splits['30s'] = long
    sets['30s'] = {k: stack([dataset / LONG / Path(e['file']).name for e in v], load_long) for k, v in long.items()}
    return splits, sets


class LSTMTrainer:
    """Expose the NumPy LSTM's exact gradients to a PyTorch optimizer."""
    cls = LSTM
    default, filename, clip, decay = HERE / 'trained_v2/best.npz', 'best.npz', 5., 1e-5

    def __init__(self, model):
        self.model = model
        self.shared = {k: torch.from_numpy(v).requires_grad_() for k, v in self.model.p.items()}  # shared memory

    def parameters(self):
        return list(self.shared.values())

    def backward(self, u, s, drift=1.):
        prediction, cache = self.model.forward(u[:, :-1], s[:, 0], True)
        difference = (prediction - s) / self.model.std
        xy, heading, _ = np_geometry(s)
        path_loss, path_gradient = trajectory_loss_gradient(prediction, xy, heading, drift)
        gradient = self.model.backward(2 * difference / (difference.size * self.model.std) + path_gradient, cache)
        for k, v in gradient.items():
            self.shared[k].grad = torch.from_numpy(np.asarray(v, np.float32))
        return float(np.mean(difference ** 2)) + path_loss

    def predict(self, u, s):
        return self.model.forward(u[:, :-1], s[:, 0])[0]


class TransformerTrainer:
    cls = DynamicsTransformer
    default, filename, clip, decay = HERE / 'trained_transformer/best.pt', 'best.pt', 1., .01

    def __init__(self, model):
        self.model = model

    def parameters(self):
        return list(self.model.parameters())

    def backward(self, u, s, drift=1.):
        self.model.train()
        u, s = torch.from_numpy(u), torch.from_numpy(s)
        prediction = self.model(u[:, :-1], s[:, 0])
        loss = ((prediction - s) / self.model.std).square().mean() + drift * trajectory_loss(prediction, *geometry(s))
        loss.backward()
        return loss.item()

    def predict(self, u, s):
        return predict(self.model, u[:, :-1], s[:, 0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['lstm', 'transformer'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', type=Path, default=HERE.parent / 'datasets')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    kind = {'lstm': LSTMTrainer, 'transformer': TransformerTrainer}[args.model]
    trainer = kind(kind.cls.load(kind.default)[0])
    splits, sets = prepare_mixed(args.dataset, args.seed)
    (args.output / 'split.json').write_text(json.dumps(
        {h: {k: [{'file': e['file'], 'scenario': e['scenario']} for e in v] for k, v in split.items()}
         for h, split in splits.items()}, indent=2))
    sizes = {'10s': 30, '30s': 10}  # equal number of samples per batch
    batches = sum(math.ceil(len(sets[h]['train'][0]) / n) for h, n in sizes.items())
    total, warmup, step = args.epochs * batches, min(3, args.epochs) * batches, 0
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=args.lr, weight_decay=trainer.decay)
    metadata = {'fine_tuned_from_sha256': hashlib.sha256(kind.default.read_bytes()).hexdigest(),
                'max_lr': args.lr, 'epochs_planned': args.epochs, 'split_seed': args.seed, 'sample_hz': 50,
                'parameters': sum(q.numel() for q in trainer.parameters()),
                'protocol': 'initial state + commands only'}
    best, history, started = float('inf'), [], perf_counter()
    for epoch in range(args.epochs + 1):  # epoch 0 records the starting checkpoint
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
                u, s = sets[horizon]['train']
                optimizer.zero_grad()
                losses.append(trainer.backward(u[index], s[index]))
                if not math.isfinite(losses[-1]):
                    raise RuntimeError('Non-finite training loss.')
                torch.nn.utils.clip_grad_norm_(trainer.parameters(), trainer.clip)
                optimizer.step()
        if epoch > 1 and epoch % 5 and epoch != args.epochs:
            continue
        validation = {h: metrics(trainer.predict(*sets[h]['validation']), sets[h]['validation'][1]) for h in sizes}
        # Geometric mean: equal relative gains count equally at both horizons.
        score = math.sqrt(math.prod(v['ade_m'] + .5 * v['fde_m'] + .1 * v['fde_p95_m'] for v in validation.values()))
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)) if losses else None,
                        'validation': validation, 'score': score, 'elapsed_s': perf_counter() - started})
        if score < best:
            best = score
            trainer.model.save(args.output / trainer.filename, {**metadata, 'epoch': epoch, 'validation': validation})
        (args.output / 'history.json').write_text(json.dumps(history, indent=2))
        print(f'Epoch {epoch:3d} loss={history[-1]["loss"] or 0:.3f} score={score:.3f} ' + ' '.join(
            f'{h}: ADE={v["ade_m"]:.2f} FDE={v["fde_m"]:.2f}' for h, v in validation.items())
            + f' elapsed={history[-1]["elapsed_s"]:.0f}s', flush=True)
    print(f'TRAINING_COMPLETE best_score={best:.4f}', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):  # small matrices: one thread is fastest
        main()
