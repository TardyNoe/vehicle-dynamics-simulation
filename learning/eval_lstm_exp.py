"""Test-set comparison of the LSTM experiments, the 5-seed ensemble and the transformer."""
import json
from pathlib import Path
import numpy as np
from evaluate_transformer import summarize, load_long
from numpy_lstm import LSTM, geometry
from transformer import DynamicsTransformer
from chunked import HERE, device, load_split, rollout

R = HERE / 'report_runs'
REF = json.loads((HERE / 'trained_transformer_mixed/split.json').read_text())
_, sets = load_split(HERE / 'trained_transformer_mixed/split.json')
runs = {'LSTM 80 ep (baseline)': 'lstm_full', 'LSTM 200 ep': 'lstm_200', 'LSTM noise 0.03': 'lstm_noise03',
        'LSTM noise 0.10': 'lstm_noise10', 'LSTM noise 0.20': 'lstm_noise20', 'LSTM noise 0.10, 200 ep': 'lstm_noise10_200', **{f'LSTM seed {i}': f'lstm_s{i}' for i in range(1, 5)}}
for name, run in runs.items():
    assert json.loads((R / run / 'split.json').read_text()) == REF, run
lstms = {name: LSTM.load(R / run / 'best.npz')[0] for name, run in runs.items()}
tf = DynamicsTransformer.load(R / 'plain_200/best.pt')[0].to(device())
ens = ['LSTM 80 ep (baseline)'] + [f'LSTM seed {i}' for i in range(1, 5)]

long_u, long_s = load_long(R / '2444_brake_avoid_recover_068.csv')
extra = {'40s drive 2444': (long_u[None], long_s[None])}
report, errors = {}, {}
for h, (u, s) in [*((h, d['test']) for h, d in sets.items()), *extra.items()]:
    preds = {k: m.forward(u[:, :-1], s[:, 0])[0] for k, m in lstms.items()}
    preds['LSTM ensemble of 5'] = np.mean([preds[k] for k in ens], 0)
    preds['Transformer 200 ep'] = rollout(tf, u[:, :-1], s[:, 0])
    truth = geometry(s)[0]
    errors[h] = {k: np.linalg.norm(geometry(q)[0] - truth, axis=-1) for k, q in preds.items()}
    report[h] = {k: summarize(q, s) for k, q in preds.items()}
    print(f'== {h} ({len(s)} drives)')
    for k, r in report[h].items():
        print(f'  {k:24s} ADE={r["ade_m"]:6.2f} FDE={r["fde_m"]:7.2f} median={r["fde_median_m"]:6.2f} p95={r["fde_p95_m"]:7.2f}')
paired = {}
for h in sets:
    for a, b in [('LSTM ensemble of 5', 'LSTM 80 ep (baseline)'), ('LSTM 200 ep', 'LSTM 80 ep (baseline)'),
                 ('LSTM noise 0.03', 'LSTM 80 ep (baseline)'), ('LSTM noise 0.10', 'LSTM 80 ep (baseline)'), ('LSTM noise 0.20', 'LSTM 80 ep (baseline)'), ('LSTM noise 0.10, 200 ep', 'LSTM 80 ep (baseline)'), ('LSTM noise 0.10, 200 ep', 'Transformer 200 ep'),
                 ('LSTM ensemble of 5', 'Transformer 200 ep')]:
        d = errors[h][a][:, -1] - errors[h][b][:, -1]
        draws = np.random.default_rng(0).integers(0, len(d), (10000, len(d)))
        paired[f'{h}: {a} - {b}'] = {'fde_diff_m': float(d.mean()),
                                     'ci95': np.quantile(d[draws].mean(1), [.025, .975]).round(3).tolist(),
                                     'a_better': int((d < 0).sum()), 'n': len(d)}
for k, v in paired.items():
    print(k, json.dumps(v))
(R / 'lstm_experiments.json').write_text(json.dumps({'test': report, 'paired': paired}, indent=2))
