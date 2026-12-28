"""Motion statistics and one-class baselines. Writes the same score files as baselines.py.
 var, turb, eig, acf  raw or gain-aligned; threshold from the empty rooms of the other receivers; acf also with the threshold of its own theory
 ocsvm                one-class SVM on the 2-D Fourier magnitude of the window, trained on the empty rooms of the other receivers (not in the paper)
 ocsvm_cal            the same trained on the first half of the target link's own empty windows (needs a calibration recording), tested on the rest"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import DS
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from paths import FEAT as FE, SCORES as RS


def fourier(A):
    o = 0
    for l in range(A.shape[1]):
        X = A[:, l].astype('float32'); X = X / (np.median(X, 2, keepdims=True) + 1e-9); X = X - X.mean((1, 2), keepdims=True); X = X / (X.std((1, 2), keepdims=True) + 1e-9); F = np.abs(np.fft.rfft2(X, axes=(2, 1)))[:, 1:41, :16]; o = o + np.log1p(F).reshape(len(X), -1)
    return o / A.shape[1]


Z = {}
for d in DS:
    f = np.load(FE + d + '.npz'); Z[d] = {k: f[k] for k in ('stat', 'stat_s', 'y', 'link', 'looks', 'rate')}; Z[d]['names'] = list(f['stat_names']); Z[d]['F'] = fourier(f['A']); print(d, flush=True)
rng = np.random.default_rng(0)
for t in DS:
    T = Z[t]; e = lambda d: Z[d]['y'] == 0
    for i, n in enumerate(T['names']):
        src = np.concatenate([rng.permutation(Z[d]['stat'][e(d), i])[:900] for d in DS if d != t]); np.savez(f'{RS}{t}__{n}__s0.npz', score=T['stat'][:, i], shuffled=T['stat_s'][:, i], source_empty=src, y=T['y'], link=T['link'])
    n = np.minimum(T['rate'] * 4, 1e9); np.savez(f'{RS}{t}__theory.npz', threshold=-1 / n + 2.326 / np.sqrt(n * 50 * T['looks']))
    X = np.concatenate([Z[d]['F'][np.flatnonzero(e(d))[rng.permutation(e(d).sum())[:500]]] for d in DS if d != t]); m = make_pipeline(StandardScaler(), OneClassSVM(nu=.05, gamma='scale')).fit(X[::2]); np.savez(f'{RS}{t}__ocsvm__s0.npz', score=-m.decision_function(T['F']), source_empty=-m.decision_function(X[1::2]), y=T['y'], link=T['link'])
    s = np.full(len(T['y']), np.nan); q = np.full(len(s), np.nan)
    for l in np.unique(T['link']):
        k = np.flatnonzero((T['link'] == l) & e(t)); a = k[:len(k) // 2]; b = np.setdiff1d(np.flatnonzero(T['link'] == l), a)
        if len(a) < 8: continue
        c = make_pipeline(StandardScaler(), OneClassSVM(nu=.05, gamma='scale')).fit(T['F'][a[::2]]); s[b] = -c.decision_function(T['F'][b]); q[b] = np.quantile(-c.decision_function(T['F'][a[1::2]]), .99)
    np.savez(f'{RS}{t}__ocsvm_cal__s0.npz', score=s, threshold=q, y=T['y'], link=T['link']); print('scored', t, flush=True)
