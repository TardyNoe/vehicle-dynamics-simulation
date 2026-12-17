"""Transfer both models to the UAZ Bus and train bus-only baselines.

Runs every combination of model (LSTM, transformer), start (fine-tuned from the
BMW checkpoint, or from scratch) and learning rate on the fixed split in
Bus_dataset/split.json. Progress is saved every few epochs: after an
interruption, run the same command again and it continues where it stopped.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from evaluate_transformer import load_long, stack
from numpy_lstm import LSTM
from train_mixed import HERE, LSTMTrainer, TransformerTrainer
from train_numpy import metrics
from transformer import DynamicsTransformer

BUS = HERE.parent / 'Bus_dataset'
KINDS = {'lstm': LSTMTrainer, 'transformer': TransformerTrainer}
BMW = {'lstm': HERE / 'trained_lstm_mixed/best.npz', 'transformer': HERE / 'trained_transformer_mixed/best.pt'}


def load_bus():
    split = json.loads((BUS / 'split.json').read_text())
    names = [e['file'] for part in split.values() for e in part]
    assert len(set(names)) == len(names) == 100
    return split, {k: stack([BUS / e['file'] for e in v], load_long) for k, v in split.items()}


def build(name, start, u, s, seed):
    kind = KINDS[name]
    if start == 'finetune':  # keeps the BMW normalization, which the weights rely on
        return kind(kind.cls.load(BMW[name])[0])
    statistics = (s.mean((0, 1), dtype=np.float64), s.std((0, 1), dtype=np.float64).clip(.001),
                  u.mean((0, 1), dtype=np.float64), u.std((0, 1), dtype=np.float64).clip(.01))
    torch.manual_seed(seed)
    return kind(LSTM(*statistics, hidden=64, seed=seed, feedback=True) if name == 'lstm'
                else DynamicsTransformer(*statistics))


def train(name, start, lr, data, args):
    folder = args.output / f'{name}_{start}_lr{lr:g}'
    folder.mkdir(parents=True, exist_ok=True)
    u, s = data['train']
    trainer = build(name, start, u, s, args.seed)
    parameters = trainer.parameters()
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=trainer.decay)
    batches = math.ceil(len(u) / args.batch_size)
    total, warmup = args.epochs * batches, min(5, args.epochs) * batches
    first, history, best, elapsed = 0, [], float('inf'), 0.
    progress = folder / 'progress.pt'
    if progress.exists():
        saved = torch.load(progress, weights_only=True)
        if saved['epochs'] != args.epochs:
            raise SystemExit(f'{folder} was started with --epochs {saved["epochs"]}.')
        with torch.no_grad():
            for p, value in zip(parameters, saved['parameters']):
                p.copy_(value)  # in place: the LSTM shares this memory with NumPy
        optimizer.load_state_dict(saved['optimizer'])
        history = json.loads(saved['history'])
        first, best, elapsed = saved['epoch'] + 1, saved['best'], history[-1]['elapsed_s']
        if first <= args.epochs:
            print(f'{folder.name}: resuming at epoch {first}', flush=True)
    started = perf_counter() - elapsed
    for epoch in range(first, args.epochs + 1):  # epoch 0 records the starting point
        losses = []
        if epoch:
            # From scratch the path loss ramps in, as in the original trainers.
            drift = 1. if start == 'finetune' else min(1., max(0., (epoch - 5) / 15))
            order = np.random.default_rng([args.seed, epoch]).permutation(len(u))
            for i, index in enumerate(np.array_split(order, batches)):
                step = (epoch - 1) * batches + i + 1
                for group in optimizer.param_groups:
                    group['lr'] = lr * min(step / warmup, .02 + .49 * (1 + math.cos(math.pi * step / total)))
                optimizer.zero_grad()
                losses.append(trainer.backward(u[index], s[index], drift))
                if not math.isfinite(losses[-1]):
                    raise RuntimeError('Non-finite training loss.')
                torch.nn.utils.clip_grad_norm_(parameters, trainer.clip)
                optimizer.step()
        if epoch % 5 and epoch != args.epochs:
            continue
        validation = metrics(trainer.predict(*data['validation']), data['validation'][1])
        score = validation['ade_m'] + .5 * validation['fde_m'] + .1 * validation['fde_p95_m']
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)) if losses else None,
                        'validation': validation, 'score': score, 'elapsed_s': perf_counter() - started})
        if score < best:
            best = score
            trainer.model.save(folder / trainer.filename, {
                'epoch': epoch, 'validation': validation, 'score': score, 'start': start, 'max_lr': lr,
                'epochs_planned': args.epochs, 'seed': args.seed, 'vehicle': 'UAZBUS', 'sample_hz': 50,
                'fine_tuned_from_sha256': hashlib.sha256(BMW[name].read_bytes()).hexdigest() if start == 'finetune' else None,
                'protocol': 'initial state + commands only'})
        (folder / 'history.json').write_text(json.dumps(history, indent=2))
        torch.save({'epoch': epoch, 'epochs': args.epochs, 'best': best, 'history': json.dumps(history),
                    'parameters': [p.detach().clone() for p in parameters],
                    'optimizer': optimizer.state_dict()}, folder / 'progress.tmp')
        (folder / 'progress.tmp').replace(progress)
        if epoch % 25 == 0 or epoch in (5, args.epochs):
            print(f'{folder.name}: epoch {epoch} ADE={validation["ade_m"]:.2f} FDE={validation["fde_m"]:.2f} '
                  f'score={score:.2f} best={best:.2f} elapsed={history[-1]["elapsed_s"]:.0f}s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=list(KINDS), default=list(KINDS))
    p.add_argument('--starts', nargs='+', choices=['finetune', 'scratch'], default=['finetune', 'scratch'])
    p.add_argument('--lrs', nargs='+', type=float, default=[.002, .0005])
    p.add_argument('--output', type=Path, default=HERE / 'runs/bus')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--batch-size', type=int, default=10)
    p.add_argument('--threads', type=int, default=6, help='PyTorch threads; the NumPy LSTM uses one.')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    _, data = load_bus()
    for name in args.models:
        for start in args.starts:
            for lr in args.lrs:
                train(name, start, lr, data, args)
    print('ALL_COMPLETE', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):
        main()
