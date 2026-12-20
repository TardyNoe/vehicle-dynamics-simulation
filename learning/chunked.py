"""Chunked (closed-loop) rollout for the causal transformer.

The plain transformer feeds its state back only between layers, so the final
layer's integrated state is never fed back in. Here the drive is predicted in
chunks of `chunk` steps. Each chunk restarts the model from the state it
predicted earlier, `context` steps before the chunk, and replays the commands
since then so attention still sees recent history. Only the chunk's own steps
are kept.
"""
import json
from pathlib import Path
import numpy as np
import torch
from evaluate_transformer import load_long, stack
from numpy_lstm import load_episode

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'datasets'
LONG = 'test_30s_500_20261214'


def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@torch.no_grad()
def rollout(model, controls, initial, chunk=None, context=0, batch=64):
    """controls (B,T,3), initial (B,5) numpy -> states (B,T+1,5) numpy."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(controls), batch):
        u = torch.from_numpy(controls[i:i + batch]).to(dev)
        s0 = torch.from_numpy(initial[i:i + batch]).to(dev)
        steps = u.shape[1]
        if not chunk or chunk >= steps:
            out.append(model(u, s0).cpu())
            continue
        states = torch.empty(len(u), steps + 1, 5, device=dev)
        states[:, 0] = s0
        for t0 in range(0, steps, chunk):
            start = max(0, t0 - context)
            end = min(steps, t0 + chunk)
            pred = model(u[:, start:end], states[:, start])
            states[:, t0 + 1:end + 1] = pred[:, t0 - start + 1:]
        out.append(states.cpu())
    return torch.cat(out).numpy()


def load_split(split_file):
    splits = json.loads(Path(split_file).read_text())
    sets = {}
    for horizon, split in splits.items():
        if horizon == '10s':
            sets[horizon] = {k: stack([DATA / e['file'] for e in v], load_episode) for k, v in split.items()}
        else:
            sets[horizon] = {k: stack([DATA / LONG / Path(e['file']).name for e in v], load_long)
                             for k, v in split.items()}
    return splits, sets
