"""10 s, 30 s and both 40 s BMW groups with fixed splits.

10 s and 30 s use the same split as train_mixed.py (seed 42). The two 40 s
groups use the split.json files that ship with each dataset, so drive 2444
(brake, avoid and recover) stays in the test set.
"""
import json
from pathlib import Path
from evaluate_transformer import load_long, stack
from train_mixed import prepare_mixed

GROUPS40 = {'40s': 'bmw_40s_500_20261217', '40c': 'bmw_40s_combinations'}
BATCH = {'10s': 30, '30s': 10, '40s': 10, '40c': 10}


def prepare_all(dataset, seed=42, with_40=True):
    splits, sets = prepare_mixed(dataset, seed)
    if with_40:
        for key, folder in GROUPS40.items():
            split = json.loads((dataset / folder / 'split.json').read_text())
            splits[key] = split
            sets[key] = {k: stack([dataset / folder / Path(e['file']).name for e in v], load_long)
                         for k, v in split.items()}
    return splits, sets
