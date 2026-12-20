"""Train an LSTM on the UAZ bus only, with the full-rollout trainer of train_numpy.py.

The report's "from scratch" model used:
python learning/train_bus_scratch.py --dataset Bus_dataset --output learning/report_runs/bus_scratch \
  --hidden 64 --feedback --lr 0.0015 --drift-weight 0.15 --epochs 150
"""
import json
import numpy as np
from threadpoolctl import threadpool_limits
import train_numpy
from numpy_lstm import load_episode


def prepare(dataset, seed):
    split = json.loads((dataset / 'split.json').read_text())
    files = [e['file'] for group in split.values() for e in group]
    if len(files) != 100 or len(set(files)) != 100:
        raise ValueError('Expected 100 distinct UAZ drives in the fixed split')
    data = {}
    for key in ('train', 'validation'):
        episodes = [load_episode(dataset / row['file'], 1500) for row in split[key]]
        data[key] = tuple(map(np.stack, zip(*episodes)))
    return split, data


if __name__ == '__main__':
    train_numpy.prepare = prepare
    with threadpool_limits(limits=1):
        train_numpy.main()
