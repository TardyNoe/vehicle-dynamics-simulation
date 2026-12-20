"""Test-set comparison of all runs (plain rollouts), paired bootstrap and CPU timing."""
import json, sys
from pathlib import Path
from time import perf_counter
import numpy as np, torch
from evaluate_transformer import summarize
from numpy_lstm import LSTM, geometry
from transformer import DynamicsTransformer
from chunked import HERE, device, load_split, rollout
R = HERE / 'report_runs'
for run in ['lstm_full', 'plain', 'crop', 'mirror', 'crop_mirror', 'plain_200', 'crop_200']:
    assert json.loads((R / run / 'split.json').read_text()) == json.loads((HERE / 'trained_transformer_mixed/split.json').read_text()), run
_, sets = load_split(HERE / 'trained_transformer_mixed/split.json')
lstms = {'LSTM v2 (10 s only)': HERE / 'trained_v2/best.npz', 'LSTM mixed, 15 ep (repo)': HERE / 'trained_lstm_mixed/best.npz',
         'LSTM mixed, 80 ep': R / 'lstm_full/best.npz'}
tfs = {'TF 10 s only (repo)': HERE / 'trained_transformer/best.pt', 'TF mixed, 2 ep (repo)': HERE / 'trained_transformer_mixed/best.pt',
       'TF 80 ep': R / 'plain/best.pt', 'TF 80 ep + crops': R / 'crop/best.pt', 'TF 80 ep + mirror': R / 'mirror/best.pt',
       'TF 80 ep + crops + mirror': R / 'crop_mirror/best.pt', 'TF 200 ep': R / 'plain_200/best.pt', 'TF 200 ep + crops': R / 'crop_200/best.pt'}
report, errors = {}, {}
def add(name, h, pred, s):
    r = summarize(pred, s); report.setdefault(h, {})[name] = r
    errors.setdefault(h, {})[name] = np.linalg.norm(geometry(pred)[0] - geometry(s)[0], axis=-1)
for name, path in lstms.items():
    m = LSTM.load(path)[0]
    for h, d in sets.items():
        u, s = d['test']; add(name, h, m.forward(u[:, :-1], s[:, 0])[0], s)
for name, path in tfs.items():
    m = DynamicsTransformer.load(path)[0].to(device())
    for h, d in sets.items():
        u, s = d['test']; add(name, h, rollout(m, u[:, :-1], s[:, 0]), s)
        if 'crops' in name: add(name + ' [chunked 50:200]', h, rollout(m, u[:, :-1], s[:, 0], 50, 200), s)
for h in report:
    print(f'== {h} test ({report[h][next(iter(report[h]))]["episodes"]} drives)')
    for k, r in report[h].items():
        print(f'  {k:42s} ADE={r["ade_m"]:6.2f} FDE={r["fde_m"]:7.2f} median={r["fde_median_m"]:6.2f} p95={r["fde_p95_m"]:7.2f}')
paired = {}
for tf in ['TF 200 ep + crops', 'TF 200 ep', 'TF 80 ep']:
    for h in errors:
        a, b = errors[h][tf], errors[h]['LSTM mixed, 80 ep']
        draws = np.random.default_rng(0).integers(0, len(a), (10000, len(a)))
        d = a[:, -1] - b[:, -1]
        paired[f'{tf} - LSTM 80 ep, {h}'] = {'fde_diff_m': float(d.mean()), 'ci95': np.quantile(d[draws].mean(1), [.025, .975]).tolist(), 'tf_better': int((d < 0).sum()), 'n': len(d)}
for k, v in paired.items(): print(k, json.dumps(v))
# CPU timing: 2,000 steps, one vehicle, like the slide-9 benchmark
torch.set_num_threads(1)
u = sets['30s']['test'][0][:1, :-1]; u = np.concatenate([u, u[:, :501]], 1)[:, :2000]; s0 = sets['30s']['test'][1][:1, 0]
lstm = LSTM.load(lstms['LSTM mixed, 80 ep'])[0]; tf = DynamicsTransformer.load(tfs['TF 200 ep'])[0]
def t(f, n=9):
    f(); xs = []
    for _ in range(n): a = perf_counter(); f(); xs.append(perf_counter() - a)
    return float(np.median(xs))
timing = {'lstm_numpy_cpu_s': t(lambda: lstm.forward(u, s0)),
          'transformer_parallel_cpu_s': t(lambda: torch.no_grad()(tf)(torch.from_numpy(u), torch.from_numpy(s0)))}
def stream():
    with torch.no_grad():
        mem = tf.memory(torch.from_numpy(s0)); uu = torch.from_numpy(u)
        for i in range(uu.shape[1]): _, mem = tf.step(uu[:, i], mem)
timing['transformer_streaming_cpu_s'] = t(stream, 3)
print('timing (median, 2,000 steps, 1 vehicle, 1 CPU thread):', json.dumps(timing))
(R / 'final_comparison.json').write_text(json.dumps({'test': report, 'paired': paired, 'timing': timing}, indent=2))
