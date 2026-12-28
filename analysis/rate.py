"""Packet rate. Recordings are thinned regularly to 50, 33 and 25 packets per second and nothing is trained again. Up to 200 empty and 200 moving windows per link, evenly spaced. usage: python rate.py <dataset>"""
import os, sys, glob, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle'))
import spec, net, features, baselines
from paths import RESULTS, SCORES
torch.set_num_threads(1); torch.set_flush_denormal(True); ds = sys.argv[1]; T = 2.9 if ds == 'rpi' else 4.; M = net.load(); NB = {}
for k in ('LeNet', 'ResNet', 'CNN+GRU', 'BiLSTM', 'ViT'): b = baselines.Net(k); b.load_state_dict(torch.load(f'{SCORES}bank_{ds}_{k}_nrm_s0.pt')); b.eval(); NB[k] = b
W = {}
for rec in sorted(glob.glob(features.C + ds + '__*.npz')):
    f, A, t, sc, look, y, rate, w = features.windows(rec, T, None); link = str(f['link'])
    for i, j, a in w:
        if y[i] in (0, 2): W.setdefault(link, []).append((int(y[i]), A[i:j], t[i:j] - a, sc, look, rate))
N = 200 if len(W) < 5 else 120
for l, v in W.items():
    k = []
    for c in (0, 2): q = [i for i, z in enumerate(v) if z[0] == c]; k += [q[z] for z in np.unique(np.linspace(0, len(q) - 1, min(len(q), N)).astype(int))] if q else []
    W[l] = [v[i] for i in sorted(k)]
O = {}
for target in (100, 50, 33, 25):
    rng = np.random.default_rng(0); R = {}
    for l, v in W.items():
        r = spec.Receiver(v[0][3], v[0][4]); e, h, n, s = [], [], [], {k: [] for k in ('acf',) + tuple(NB)}
        for y, X, t, sc, look, rate in v:
            st = max(1, int(round(rate / target))) if rate > target * 1.1 else 1; X, t, rt = X[::st], t[::st], rate / st; D = spec.dft_t(t, T, rt)
            if r.n == 0: r(X, t, T, rt, D=D)
            h.append(r(spec.surrogate(X, look, rng), t, T, rt, update=False, D=D, logged=True)[0]); a, b = r(X, t, T, rt, D=D); e.append(a); n.append(b); s['acf'].append(features.classic(X, look)['acf_gain'])
            G = baselines.nrm(features.grid(X, t, T, sc, look)[:min(4, len(r.ls))]); [s[k].append(float(baselines.logit(b_, G).mean())) for k, b_ in NB.items()]
        f = lambda E: np.mean([net.score(m, np.array(E, 'float32'), np.array(n, 'float32')) for m in M], 0)
        s['ours'] = f(e).tolist(); g = f(h); y = np.array([z[0] for z in v]); x = np.array(s['ours']); q = max(np.quantile(g, .99), 0); E_, P_ = y == 0, y == 2
        R[l] = dict(far=float((x[E_] > q).mean()) if E_.sum() >= 8 else None, det=float((x[P_] > q).mean()) if P_.sum() >= 8 else None, at5={k: float((np.array(u)[P_] > np.quantile(np.array(u)[E_], .95)).mean()) if min(E_.sum(), P_.sum()) >= 8 else None for k, u in s.items()}, source={k: [float((np.array(u)[E_] > z).mean()) if E_.sum() >= 8 else None, float((np.array(u)[P_] > z).mean()) if P_.sum() >= 8 else None] for k, u in s.items() if k != 'ours' for z in [float(np.quantile(np.load(f"{SCORES}{ds}__{'acf_gain' if k == 'acf' else k}__s0.npz")['source_empty'], .99))]})
    O[str(target)] = R; m = lambda k: round(100 * float(np.nanmean([np.nan if z[k] is None else z[k] for z in R.values()])), 1); print(ds, target, 'FAR', m('far'), 'Det', m('det'), {k: round(100 * float(np.nanmean([np.nan if z['at5'][k] is None else z['at5'][k] for z in R.values()])), 1) for k in list(R.values())[0]['at5']}, flush=True); json.dump(O, open(f'{RESULTS}rate_{ds}.json', 'w'))
