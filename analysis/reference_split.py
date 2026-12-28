"""Noise reference and test on separate windows. The first half of the windows of one class (in the order of the recordings) gives the noise correlation and the threshold, both are then kept fixed, and only the second halves of the empty and of the moving windows are tested.
usage: python reference_split.py <dataset>"""
import os; os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys, glob, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle'))
import spec, net, features
from paths import RESULTS
torch.set_num_threads(1); torch.set_flush_denormal(True); ds = sys.argv[1]; T = 2.9 if ds == 'rpi' else 4.; M = net.load(); W = {}
for rec in sorted(glob.glob(features.C + ds + '__*.npz')):
    f, A, t, sc, look, y, rate, w = features.windows(rec, T, None); link = str(f['link'])
    for i, j, a in w:
        if y[i] in (0, 2): W.setdefault(link, {0: [], 2: []})[int(y[i])].append((A[i:j], t[i:j] - a, sc, look, rate))
def sc_(E, n): E = np.array(E, 'float32'); return np.mean([net.score(m, E, np.array(n, 'float32')) for m in M], 0)
O = {}
for l, C in W.items():
    if min(len(C[0]), len(C[2])) < 8: continue
    lim = lambda q: [q[z] for z in np.unique(np.linspace(0, len(q) - 1, min(len(q), 700)).astype(int))]
    H = {c: (lim(C[c][:len(C[c]) // 2]), lim(C[c][len(C[c]) // 2:])) for c in (0, 2)}; sc, look = C[0][0][2], C[0][0][3]; O[l] = {}
    for nm, L in (('empty', H[0][0]), ('moving', H[2][0]), ('moving25', H[2][0][:25])):
        rng = np.random.default_rng(0); r = spec.Receiver(sc, look); h, n = [], []
        for X, t, _, _, rate in L:
            D = spec.dft_t(t, T, rate)
            if r.n == 0: r(X, t, T, rate, D=D)
            h.append(r(spec.surrogate(X, look, rng), t, T, rate, update=False, D=D, logged=True)[0]); n.append(r(X, t, T, rate, D=D)[1])
        q = max(float(np.quantile(sc_(h, n), .99)), 0); v = []
        for c in (0, 2):
            e, n = [], []
            for X, t, _, _, rate in H[c][1]: a, b = r(X, t, T, rate, update=False); e.append(a); n.append(b)
            v.append(float((sc_(e, n) > q).mean()))
        O[l][nm] = dict(n=len(L), q=q, far=v[0], det=v[1])
    print(ds, l, len(H[0][1]), len(H[2][1]), {k: (v['n'], round(v['q'], 2), round(100 * v['far'], 1), round(100 * v['det'], 1)) for k, v in O[l].items()}, flush=True)
json.dump(O, open(f'{RESULTS}reference_split_{ds}.json', 'w'))
