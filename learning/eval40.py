"""Test comparison with 40 s drives: 64 vs 128 LSTM units, with and without 40 s training, and the transformer."""
import json
from pathlib import Path
import numpy as np
from evaluate_transformer import summarize
from numpy_lstm import LSTM, geometry
from transformer import DynamicsTransformer
from chunked import HERE, device, rollout
from data40 import prepare_all

R = HERE / 'report_runs'
splits, sets = prepare_all(HERE.parent / 'datasets', 42)
for run in ['l64_40_s42', 'l128_40_s42', 'tf40_200']:
    saved = json.loads((R / run / 'split.json').read_text())
    assert saved == {h: {k: [{'file': e['file'], 'scenario': e['scenario']} for e in v] for k, v in s.items()}
                     for h, s in splits.items()}, run
seeds = ['s42', 's1', 's2']
lstm = {'LSTM 64, no 40 s (baseline)': [R / 'lstm_full/best.npz']}
lstm |= {'LSTM 64, with 40 s': [R / f'l64_40_{s}/best.npz' for s in seeds]}
lstm |= {'LSTM 128, with 40 s': [R / f'l128_40_{s}/best.npz' for s in seeds]}
tfs = {'Transformer, no 40 s': R / 'plain_200/best.pt', 'Transformer, with 40 s': R / 'tf40_200/best.pt'}
models = {k: [LSTM.load(p)[0] for p in v] for k, v in lstm.items()}
tmodels = {k: DynamicsTransformer.load(p)[0].to(device()) for k, p in tfs.items()}
report, final = {}, {}
for h, d in sets.items():
    u, s = d['test']
    truth = geometry(s)[0]
    end = lambda q: np.linalg.norm(geometry(q)[0][:, -1] - truth[:, -1], axis=-1)
    rows = {}
    for name, ms in models.items():
        preds = [m.forward(u[:, :-1], s[:, 0])[0] for m in ms]
        singles = [summarize(q, s) for q in preds]
        rows[name] = {'fde_m_per_seed': [r['fde_m'] for r in singles], 'ade_m_per_seed': [r['ade_m'] for r in singles]}
        final[(h, name)] = np.mean([end(q) for q in preds], 0)  # per-drive error, averaged over seeds
        if len(preds) > 1:
            q = np.mean(preds, 0)
            rows[name + ' (ensemble of 3)'] = summarize(q, s)
            final[(h, name + ' (ensemble of 3)')] = end(q)
    for name, m in tmodels.items():
        q = rollout(m, u[:, :-1], s[:, 0])
        rows[name] = summarize(q, s)
        final[(h, name)] = end(q)
    report[h] = rows
    print(f'== {h} test ({len(s)} drives)')
    for name, r in rows.items():
        if 'fde_m_per_seed' in r:
            f, a = r['fde_m_per_seed'], r['ade_m_per_seed']
            print(f'  {name:36s} FDE mean={np.mean(f):7.2f} (seeds {min(f):.2f}-{max(f):.2f})  ADE mean={np.mean(a):6.2f}')
        else:
            print(f'  {name:36s} FDE     ={r["fde_m"]:7.2f}                        ADE     ={r["ade_m"]:6.2f}')
paired = {}
pairs = [('LSTM 64, with 40 s', 'LSTM 64, no 40 s (baseline)'), ('LSTM 128, with 40 s', 'LSTM 64, with 40 s'),
         ('LSTM 128, with 40 s (ensemble of 3)', 'LSTM 64, with 40 s (ensemble of 3)'),
         ('Transformer, with 40 s', 'Transformer, no 40 s'), ('LSTM 128, with 40 s', 'Transformer, with 40 s')]
for h in sets:
    for a, b in pairs:
        diff = final[(h, a)] - final[(h, b)]
        draws = np.random.default_rng(0).integers(0, len(diff), (10000, len(diff)))
        paired[f'{h}: {a} - {b}'] = {'fde_diff_m': round(float(diff.mean()), 3),
                                     'ci95': np.quantile(diff[draws].mean(1), [.025, .975]).round(3).tolist(),
                                     'a_better': int((diff < 0).sum()), 'n': len(diff)}
for k, v in paired.items():
    print(k, json.dumps(v))
print('drive 2444:', {k[1]: round(float(v[[i for i, e in enumerate(splits['40c']['test']) if '2444_' in e['file']][0]]), 2)
                      for k, v in final.items() if k[0] == '40c'})
(R / 'experiments_40s.json').write_text(json.dumps({'test': report, 'paired': paired}, indent=2, default=float))
