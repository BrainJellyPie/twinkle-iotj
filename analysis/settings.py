"""How much the results depend on the settings of the noise measurement. The trained detector stays the same; the noise band, the number of windows behind the noise correlation, and the running mean of the shuffled windows change one at a time.
Up to 200 empty and 200 moving windows per link, evenly spaced. usage: python settings.py <dataset>"""
import os, sys, glob, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle'))
import spec, net, features
from paths import RESULTS
torch.set_num_threads(1); ds = sys.argv[1]; T = 2.9 if ds == 'rpi' else 4.; M = net.load()
W = {}
for rec in sorted(glob.glob(features.C + ds + '__*.npz')):
    f, A, t, sc, look, y, rate, w = features.windows(rec, T, None); link = str(f['link'])
    for i, j, a in w:
        if y[i] in (0, 2): W.setdefault(link, []).append((int(y[i]), A[i:j], t[i:j] - a, sc, look, rate))
for l, v in W.items():
    k = []
    for c in (0, 2): q = [i for i, z in enumerate(v) if z[0] == c]; k += [q[z] for z in np.unique(np.linspace(0, len(q) - 1, min(len(q), 200)).astype(int))] if q else []
    W[l] = [v[i] for i in sorted(k)]


def band(lo, hi): return lambda rate, n=80: np.linspace(lo * min(rate, 100.) / 2, hi * min(rate, 100.) / 2, n)


SET = dict(base=dict(), band_low=dict(b=(.4, .8)), band_high=dict(b=(.6, .95)), memory_5=dict(m=5), memory_30=dict(m=30), mean_5=dict(k=5), mean_17=dict(k=17)); O = {}
for nm, s in SET.items():
    spec.floor_band = band(*s.get('b', (.5, .9))); rng = np.random.default_rng(0); R = {}
    for l, v in W.items():
        r = spec.Receiver(v[0][3], v[0][4], memory=s.get('m', 15)); e, h, n = [], [], []
        for y, X, t, _, look, rate in v:
            D = spec.dft_t(t, T, rate)
            if r.n == 0: r(X, t, T, rate, D=D)
            h.append(r(spec.surrogate(X, look, rng, k=s.get('k', 9)), t, T, rate, update=False, D=D, logged=True)[0]); a, b = r(X, t, T, rate, D=D); e.append(a); n.append(b)
        f = lambda E: np.mean([net.score(m, np.array(E, 'float32'), np.array(n, 'float32')) for m in M], 0)
        x, g, y = f(e), f(h), np.array([z[0] for z in v]); q = max(np.quantile(g, .99), 0); R[l] = (float((x[y == 0] > q).mean()) if (y == 0).sum() >= 8 else None, float((x[y == 2] > q).mean()) if (y == 2).sum() >= 8 else None)
    O[nm] = R; print(ds, nm, R, flush=True)
json.dump(O, open(f'{RESULTS}settings_{ds}.json', 'w'))
