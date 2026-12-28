"""Motion of real walkers at a known depth on other receivers. The fluctuation of the log amplitude in a 3DO window with a walking person is interpolated to the packet times and subcarriers of another receiver, scaled to a modulation depth, and added to its empty windows. usage: python inject_real.py <dataset>"""
import os, sys, json, glob, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle')); import spec, net, features, baselines
from paths import RESULTS, SCORES as RS
torch.set_num_threads(1); ds = sys.argv[1]; rng = np.random.default_rng(0); T = 2.9 if ds == 'rpi' else 4.; M = net.load(); NB = {}
for k in ('ResNet', 'CNN+GRU', 'BiLSTM'): b = baselines.Net(k); b.load_state_dict(torch.load(f'{RS}bank_{ds}_{k}_nrm_s0.pt')); b.eval(); NB[k] = b
P = []
for rec in sorted(glob.glob(features.C + 'do3__*_w*.npz')):
    f, A, t, sc, look, y, rate, w = features.windows(rec, 4., None)
    for i, j, a in [w[z] for z in np.unique(np.linspace(0, len(w) - 1, 25).astype(int))]: z = spec.loggain(A[i:j]); z = z - z.mean(1, keepdims=True); P.append((t[i:j] - a, sc, z - z.mean(0)))
DEP = [0, .0025, .004, .006, .01, .015, .025, .04, .06, .1, .15, .25]; WN = []
for rec in sorted(glob.glob(features.C + ds + '__*.npz')):
    f, A, t, sc, look, y, rate, w = features.windows(rec, T, None); w = [q for q in w if y[q[0]] == 0]
    for i, j, a in [w[z] for z in np.unique(np.linspace(0, len(w) - 1, min(len(w), 60)).astype(int))] if w else []: WN.append((str(f['link']), A[i:j], t[i:j] - a, sc, look, rate))
sel = []; nl = len(set(w[0] for w in WN))
for l in sorted(set(w[0] for w in WN)): k = [i for i, w in enumerate(WN) if w[0] == l]; sel += [k[z] for z in np.unique(np.linspace(0, len(k) - 1, min(len(k), max(40, 240 // nl))).astype(int))]
RX, S, LK = {}, {k: [] for k in ('ours', 'acf') + tuple(NB)}, []
for l, A, t, sc, look, r in [WN[i] for i in sel]:
    x = RX.setdefault(l, spec.Receiver(sc, look)); D = spec.dft_t(t, T, r)
    if x.n == 0: x(A, t, T, r, D=D)
    d = np.zeros(A.shape)
    for q in np.unique(look):
        tp, sp, z = P[rng.integers(len(P))]; s = sc[look == q]; s = (s - s.mean()) * min(1., 8.75 / (np.ptp(s) / 2 + 1e-9)); j = np.clip(np.searchsorted(sp, s), 1, len(sp) - 1); w = np.clip((s - sp[j - 1]) / (sp[j] - sp[j - 1]), 0, 1); u = z[:, j - 1] * (1 - w) + z[:, j] * w; d[:, look == q] = np.stack([np.interp(t, tp, u[:, c]) for c in range(u.shape[1])], 1)
    d = d - d.mean(0); d = np.clip(d / (np.median(d.std(0)) + 1e-12), -6, 6); EE, NN, row = [], [], {k: [] for k in S}
    for m in DEP:
        X = A * np.exp(m * d); e, n0 = x(X, t, T, r, update=m == 0, D=D); EE.append(e); NN.append(n0); row['acf'].append(features.classic(X, look)['acf_gain']); G = baselines.nrm(features.grid(X, t, T, sc, look)[:min(4, len(x.ls))]); [row[k].append(float(baselines.logit(b, G).mean())) for k, b in NB.items()]
    row['ours'] = np.mean([net.score(m, np.array(EE), np.array(NN)) for m in M], 0); [S[k].append(row[k]) for k in S]; LK.append(l)
json.dump({'depth': DEP, 'link': LK, 'score': {k: np.array(v, float).round(4).tolist() for k, v in S.items()}}, open(f'{RESULTS}inject_real_{ds}.json', 'w')); LK = np.array(LK)
for k, v in S.items(): v = np.array(v, float); print(ds, k, np.round(np.mean([[(v[LK == l][:, j] > np.quantile(v[LK == l][:, 0], .95)).mean() for j in range(len(DEP))] for l in np.unique(LK)], 0), 2).tolist(), flush=True)
