"""Train the causal transformer with the LSTM's split, loss and selection score."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from train_numpy import prepare, metrics
from transformer import DynamicsTransformer, geometry, predict, trajectory_loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--window', type=int, default=250, help='Attention window in 20 ms samples.')
    p.add_argument('--dropout', type=float, default=0.)
    p.add_argument('--batch-size', type=int, default=30)
    p.add_argument('--lr', type=float, default=.002)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    split, data = prepare(args.dataset, args.seed)
    (args.output / 'split.json').write_text(json.dumps(
        {k: [{'file': e['file'], 'scenario': e['scenario']} for e in v] for k, v in split.items()}, indent=2))
    u, s = data['train']
    vu, vs = data['validation']
    model = DynamicsTransformer(
        s.mean((0, 1), dtype=np.float64), s.std((0, 1), dtype=np.float64).clip(.001),
        u.mean((0, 1), dtype=np.float64), u.std((0, 1), dtype=np.float64).clip(.01),
        dim=args.dim, heads=args.heads, layers=args.layers, window=args.window, dropout=args.dropout)
    parameters = sum(q.numel() for q in model.parameters())
    print(json.dumps({'backend': 'PyTorch', **model.config, 'parameters': parameters,
                      'episodes': {k: len(v) for k, v in split.items()}}), flush=True)

    u, s = torch.from_numpy(u), torch.from_numpy(s)
    target_xy, target_heading = geometry(s)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    manifest_hash = hashlib.sha256((args.dataset / 'manifest.json').read_bytes()).hexdigest()
    batches = math.ceil(len(u) / args.batch_size)
    total, warmup = args.epochs * batches, min(5, args.epochs) * batches
    best, history, step, started = float('inf'), [], 0, perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.
        drift = min(1., max(0., (epoch - 5) / 15))  # trajectory term ramps in, as for the LSTM
        for index in torch.randperm(len(u)).split(args.batch_size):
            step += 1
            lr = args.lr * min(step / warmup, .02 + .98 * .5 * (1 + math.cos(math.pi * step / total)))
            for group in optimizer.param_groups:
                group['lr'] = lr
            prediction = model(u[index, :-1], s[index, 0])
            loss = ((prediction - s[index]) / model.std).square().mean()
            if drift:
                loss = loss + drift * trajectory_loss(prediction, target_xy[index], target_heading[index])
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss.')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            loss_sum += loss.item() * len(index)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            validation = metrics(predict(model, vu[:, :-1], vs[:, 0]), vs)
            score = validation['ade_m'] + .5 * validation['fde_m'] + .1 * validation['fde_p95_m']
            row = {'epoch': epoch, 'loss': loss_sum / len(u), 'validation': validation, 'score': score,
                   'elapsed_s': perf_counter() - started, 'lr': lr}
            history.append(row)
            metadata = {'epoch': epoch, 'validation': validation, 'split_seed': args.seed,
                        'parameters': parameters, 'epochs_planned': args.epochs, 'max_lr': args.lr,
                        'dataset_manifest_sha256': manifest_hash, 'sample_hz': 50, 'backend': 'PyTorch',
                        'protocol': 'initial state + commands only'}
            if score < best:
                best = score
                model.save(args.output / 'best.pt', metadata)
            (args.output / 'history.json').write_text(json.dumps(history, indent=2))
            print(f'Epoch {epoch:3d} loss={row["loss"]:.4f} val_ADE={validation["ade_m"]:.3f}m '
                  f'val_FDE={validation["fde_m"]:.3f}m p95={validation["fde_p95_m"]:.3f}m '
                  f'elapsed={row["elapsed_s"]:.0f}s', flush=True)
    print(f'TRAINING_COMPLETE best_validation_score={best:.5f}', flush=True)


if __name__ == '__main__':
    main()
