"""How small a motion each receiver still notices. The motion of a simulated walker, scaled to an exact modulation depth, is written onto real recordings of empty rooms:
X -> X exp(delta), delta = noise-free log amplitude of the walker without its mean over time, standard deviation (median over subcarriers) = depth.
The scores of every depth are stored, so that every method can receive the threshold that gives the same false alarm rate in the same rooms without the walker.
usage: python inject.py <dataset>   writes results/inject_<dataset>.json"""
import sys, os, json, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec, net, sim, features, baselines
from paths import RESULTS, SCORES as RS
torch.set_num_threads(1); ds = sys.argv[1]; rng = np.random.default_rng(0); T = 2.9 if ds == 'rpi' else 4.; M = net.load(); B = {}
for k in ('ResNet', 'CNN+GRU', 'BiLSTM'):
    p = f'{RS}bank_{ds}_{k}_nrm_s0.pt'
    if os.path.exists(p): b = baselines.Net(k); b.load_state_dict(torch.load(p)); b.eval(); B[k] = b
DEP = [0, .0025, .004, .006, .01, .015, .025, .04, .06, .1, .15, .25]; WN = []
for rec in sorted(glob.glob(features.C + ds + '__*.npz')):
    f, A, t, sc, look, y, rate, w = features.windows(rec, T, None); w = [q for q in w if y[q[0]] == 0]; link = str(f['link'])
    for i, j, a in [w[z] for z in np.unique(np.linspace(0, len(w) - 1, min(len(w), 60)).astype(int))] if w else []: WN.append((link, A[i:j], t[i:j] - a, sc, look, rate))
sel = []
nl = len(set(w[0] for w in WN))
for l in sorted(set(w[0] for w in WN)): k = [i for i, w in enumerate(WN) if w[0] == l]; m = max(40, 240 // nl); sel += [k[z] for z in np.unique(np.linspace(0, len(k) - 1, min(len(k), m)).astype(int))]
WN = [WN[i] for i in sel]; RX = {}; S = {k: [] for k in ('ours', 'acf') + tuple(B)}; N0, NP, LK, NC = [], [], [], []
for l, A, t, sc, look, r in WN:
    x = RX.setdefault(l, spec.Receiver(sc, look)); D = spec.dft_t(t, T, r); f = sc * 1e6
    if x.n == 0: x(A, t, T, r, D=D)
    ls = np.unique(look); f0 = np.unique(np.round(sc, 4)); H = sim.room(rng, 2, t, T, f0 * 1e6, 3e8 / 2.44e9, len(ls)); d = np.zeros(A.shape)
    for q, (Q, _) in zip(ls, H): z = np.log(np.abs(Q) + 1e-9); z = z - z.mean(1, keepdims=True); z = z - z.mean(0); d[:, look == q] = z[:, np.searchsorted(f0, np.round(sc[look == q], 4))]
    d = np.clip(d / (np.median(d.std(0)) + 1e-12), -6, 6); row = {k: [] for k in S}; EE = []; NN = []
    for m in DEP:
        X = A * np.exp(m * d); e, n0 = x(X, t, T, r, update=m == 0, D=D); EE.append(e); NN.append(n0); row['acf'].append(features.classic(X, look)['acf_gain'])
        if B:
            G = baselines.nrm(features.grid(X, t, T, sc, look)[:min(4, len(x.ls))])
            for k, b in B.items(): row[k].append(float(baselines.logit(b, G).mean()))
    row['ours'] = np.mean([net.score(m, np.array(EE), np.array(NN)) for m in M], 0); [S[k].append(row[k]) for k in S]; N0.append(NN[0]); NP.append(len(t)); LK.append(l); NC.append(len(sc))
R = {'depth': DEP, 'n': len(WN), 'n0': np.array(N0).tolist(), 'packets': NP, 'tones': NC, 'link': LK, 'score': {k: np.array(v, float).round(4).tolist() for k, v in S.items()}, 'det': {}}; LK = np.array(LK)
for k, v in S.items():
    v = np.array(v, float); R['det'][k] = np.mean([[(v[LK == l][:, j] > np.quantile(v[LK == l][:, 0], .99)).mean() for j in range(len(DEP))] for l in np.unique(LK)], 0).round(4).tolist(); print(ds, len(WN), k, np.round(R['det'][k], 2))
json.dump(R, open(f'{RESULTS}inject_{ds}.json', 'w'))
