"""Compared networks trained on synthetic rooms with the simulated chip effects instead of recordings, tested on all receivers with a fixed threshold of zero and with the threshold rule of the proposed method. Inputs are kept in half precision to save memory.
usage: python synth_nets.py LeNet   reads data/sim/grid_a.npz and grid_b.npz"""
import os, sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle')); import baselines as b, sim
from paths import SIM, MODELS, RESULTS as B
from evaluate import link_metrics, shuffle_threshold
torch.set_num_threads(1); torch.set_flush_denormal(True); t0 = time.time(); XS, YS = [], []
for k in 'ab':
    z = np.load(f'{SIM}grid_{k}.npz'); l = sim.labels(z['y'], z['mi']); i = np.flatnonzero(l >= 0); A = z['A']
    for q in range(0, len(i), 2000): XS.append(b.nrm(A[i[q:q + 2000]].astype('float32')).astype('float16'))
    YS.append(l[i]); del A, z
X = torch.from_numpy(np.concatenate(XS)); del XS; Y = torch.tensor(np.concatenate(YS)).long(); n = len(X); print(X.shape, torch.bincount(Y).tolist(), flush=True); O = {}
for k in sys.argv[1].split(','):
    torch.manual_seed(0); m = b.Net(k); m = m.to(memory_format=torch.channels_last) if k == 'ResNet' else m; c = torch.bincount(Y).float(); w = (1 / c)[Y]; bs, st = 128, 8 * (n // 128); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=st)
    for t in range(st):
        i = torch.multinomial(w, bs, replacement=True); m.train(); l = F.cross_entropy(m(X[i].float()), Y[i]); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sch.step()
        if t % 500 == 0: print(k, t, st, round(float(l), 3), round(time.time() - t0), 's', flush=True)
    m.eval(); torch.save(m.state_dict(), f'{MODELS}synth_{k}_s0.pt'); O[k] = {}
    for d in b.DS:
        T = b.load(d, True, moving_only=False); s = b.looks(m, T['A'], b.nrm); h = b.looks(m, T['A'], b.nrm, np.random.default_rng(1)); q = {a: max(v, 0) for a, v in shuffle_threshold(h, T['link']).items()}
        O[k][d] = dict(rule=link_metrics(s, T['y'], T['link'], q), zero=link_metrics(s, T['y'], T['link'], 0.)); f = lambda R, i: round(100 * float(np.nanmean([r[i] for r in R])), 1); print(k, d, 'zero', f(O[k][d]['zero'], 4), f(O[k][d]['zero'], 5), 'rule', f(O[k][d]['rule'], 4), f(O[k][d]['rule'], 5), 'auroc', f(O[k][d]['rule'], 3), round(time.time() - t0), 's', flush=True)
    json.dump(O, open(B + f'synth_nets_{sys.argv[1].replace(",", "_")}.json', 'w'))
