"""Fine-tune the transformer on all four BMW groups (10 s, 30 s, 40 s maneuvers and
40 s combinations), optionally with random mid-drive starts and left-right mirroring.

Same split, batch sizes, loss, optimizer, schedule and checkpoint score as
train_mixed.py, so a run with --crop 0 --mirror 0 reproduces its transformer
recipe.

--crop p: with probability p a batch is replaced by random windows of the
drives. Every window starts from the measured state at its first step, so the
model learns to start while already moving (needed for chunked rollouts).
--mirror p: each drive is mirrored with probability p (steering, roll, yaw rate
and lateral speed change sign). The vehicle and the flat ground are symmetric.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from data40 import prepare_all, BATCH
from train_numpy import metrics
from transformer import DynamicsTransformer, geometry, trajectory_loss
from chunked import HERE, device, rollout

FLIP_U = torch.tensor([1., 1., -1.])
FLIP_S = torch.tensor([-1., 1., -1., 1., -1.])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--init', type=Path, default=HERE / 'trained_transformer/best.pt')
    p.add_argument('--dataset', type=Path, default=HERE.parent / 'datasets')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--crop', type=float, default=0.)
    p.add_argument('--min-crop', type=int, default=100, help='Shortest window, in 20 ms steps.')
    p.add_argument('--mirror', type=float, default=0.)
    p.add_argument('--chunk', default='', help='Also report validation with chunked rollouts, e.g. 50:200.')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = device()
    model = DynamicsTransformer.load(args.init)[0].to(dev)
    flip_u, flip_s = FLIP_U.to(dev), FLIP_S.to(dev)
    splits, sets = prepare_all(args.dataset, args.seed)
    (args.output / 'split.json').write_text(json.dumps(
        {h: {k: [{'file': e['file'], 'scenario': e['scenario']} for e in v] for k, v in split.items()}
         for h, split in splits.items()}, indent=2))
    train = {h: tuple(torch.from_numpy(a).to(dev) for a in sets[h]['train']) for h in sets}
    sizes = {h: BATCH[h] for h in sets}
    batches = sum(math.ceil(len(train[h][0]) / n) for h, n in sizes.items())
    total, warmup, step = args.epochs * batches, min(3, args.epochs) * batches, 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    chunk = tuple(map(int, args.chunk.split(':'))) if args.chunk else None
    metadata = {'fine_tuned_from_sha256': hashlib.sha256(args.init.read_bytes()).hexdigest(),
                'max_lr': args.lr, 'epochs_planned': args.epochs, 'split_seed': args.seed, 'sample_hz': 50,
                'crop': args.crop, 'min_crop': args.min_crop, 'mirror': args.mirror,
                'parameters': sum(q.numel() for q in model.parameters()),
                'protocol': 'initial state + commands only'}
    best, history, started = float('inf'), [], perf_counter()
    for epoch in range(args.epochs + 1):
        losses = []
        if epoch:
            model.train()
            plan = [(h, i) for h, n in sizes.items()
                    for i in np.array_split(rng.permutation(len(train[h][0])), math.ceil(len(train[h][0]) / n))]
            for j in rng.permutation(len(plan)):
                horizon, index = plan[j]
                step += 1
                for group in optimizer.param_groups:
                    group['lr'] = args.lr * min(step / warmup, .02 + .49 * (1 + math.cos(math.pi * step / total)))
                u, s = (a[torch.from_numpy(index).to(dev)] for a in train[horizon])
                if args.crop and rng.random() < args.crop:
                    length = int(rng.integers(args.min_crop, s.shape[1] + 1))
                    starts = torch.from_numpy(rng.integers(0, s.shape[1] - length + 1, len(index))).to(dev)
                    window = starts[:, None] + torch.arange(length, device=dev)
                    u = torch.gather(u, 1, window[..., None].expand(-1, -1, 3))
                    s = torch.gather(s, 1, window[..., None].expand(-1, -1, 5))
                if args.mirror:
                    m = torch.from_numpy(rng.random(len(index)) < args.mirror).to(dev)[:, None, None]
                    u = torch.where(m, u * flip_u, u)
                    s = torch.where(m, s * flip_s, s)
                prediction = model(u[:, :-1], s[:, 0])
                loss = ((prediction - s) / model.std).square().mean() + trajectory_loss(prediction, *geometry(s))
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss.')
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                losses.append(loss.item())
        if epoch > 1 and epoch % 5 and epoch != args.epochs:
            continue
        validation = {h: metrics(rollout(model, sets[h]['validation'][0][:, :-1], sets[h]['validation'][1][:, 0]),
                                 sets[h]['validation'][1]) for h in sizes}
        score = math.sqrt(math.prod(v['ade_m'] + .5 * v['fde_m'] + .1 * v['fde_p95_m'] for v in validation.values()))
        row = {'epoch': epoch, 'loss': float(np.mean(losses)) if losses else None,
               'validation': validation, 'score': score, 'elapsed_s': perf_counter() - started}
        extra = ''
        if chunk:
            row['validation_chunked'] = {h: metrics(rollout(model, sets[h]['validation'][0][:, :-1],
                                                            sets[h]['validation'][1][:, 0], *chunk),
                                                    sets[h]['validation'][1]) for h in sizes}
            row['score_chunked'] = math.sqrt(math.prod(v['ade_m'] + .5 * v['fde_m'] + .1 * v['fde_p95_m']
                                                       for v in row['validation_chunked'].values()))
            extra = ' chunked: ' + ' '.join(f'{h} FDE={v["fde_m"]:.2f}' for h, v in row['validation_chunked'].items())
            if row['score_chunked'] < best_chunked(history):
                model.cpu().save(args.output / 'best_chunked.pt', {**metadata, 'epoch': epoch, 'chunk': args.chunk,
                                                                   'validation': row['validation_chunked']})
                model.to(dev)
        history.append(row)
        if score < best:
            best = score
            model.cpu().save(args.output / 'best.pt', {**metadata, 'epoch': epoch, 'validation': validation})
            model.to(dev)
        (args.output / 'history.json').write_text(json.dumps(history, indent=2))
        print(f'Epoch {epoch:3d} loss={row["loss"] or 0:.3f} score={score:.3f} ' + ' '.join(
            f'{h}: ADE={v["ade_m"]:.2f} FDE={v["fde_m"]:.2f}' for h, v in validation.items())
            + extra + f' elapsed={row["elapsed_s"]:.0f}s', flush=True)
    print(f'TRAINING_COMPLETE best_score={best:.4f}', flush=True)


def best_chunked(history):
    return min((r['score_chunked'] for r in history if 'score_chunked' in r), default=float('inf'))


if __name__ == '__main__':
    main()
