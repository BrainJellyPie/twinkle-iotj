"""Collects what Figs. 2 and 3 show: typical windows, median spectra, noise correlation, quantiles of empty rooms. usage: python figdata_spectra.py   writes results/figdata/spectra.npz"""
import glob, numpy as np, figstyle, spec, features
from paths import FIGDATA
from evaluate import *
rng = np.random.default_rng(0); O = {}
for d in DS:
    F = np.load(features.F + d + '.npz'); E, y, n0, l = F['E'].astype('float32'), F['y'], F['n0'], F['link']
    for c, k in ((0, 'empty'), (2, 'moving')):
        O[f'{d}_{k}_mean'] = np.exp(np.log(np.maximum(E[y == c], 1e-2)).mean(0)); O[f'{d}_{k}_med'] = np.median(E[y == c], 0)
    O[f'{d}_n0'] = n0[y == 0]; O[f'{d}_mi'] = np.sqrt(np.maximum(n0 ** 2 / np.minimum(F['rate'], 100) * (E.mean(2) - 1).sum(1), 0)); O[f'{d}_y'] = y
    x = np.sort(E[y == 0][:, 3:].ravel()); O[f'{d}_ccdf'] = np.quantile(x, 1 - np.logspace(0, -4, 160)); s = F['S'].astype('float32'); s = s[y == 0][:, 3:].ravel(); O[f'{d}_ccdf_s'] = np.quantile(s, 1 - np.logspace(0, -4, 160)); O[f'{d}_dop'] = E[y == 0].mean((0, 2)); O[f'{d}_dop_m'] = np.exp(np.log(np.maximum(E[y == 2].mean(2), 1e-2)).mean(0))
    # noise correlation of the first link after its recordings, and one moving window with a typical score
    R = None
    for rec in sorted(glob.glob(features.C + d + '__*.npz'))[:: 1 if d != 'rpi' else 8][:12]:
        f, A, t, sc, look, yy, rate, W = features.windows(rec, 2.9 if d == 'rpi' else 4.); 
        if not W: continue
        R = spec.Receiver(sc, look) if R is None or len(R.sc) != len(sc) else R
        for i, j, a in W[:15]: R(A[i:j], t[i:j] - a, 2.9 if d == 'rpi' else 4., rate)
        if len(W) >= 15: break
    O[f'{d}_R'] = R.R[R.ls[0]]
    mv = [r for r in sorted(glob.glob(features.C + d + '__*.npz')) if (np.load(r)['y'] == 2).any()]
    for r in mv[len(mv) // 2:] + mv:
        f, A, t, sc, look, yy, rate, W = features.windows(r, 2.9 if d == 'rpi' else 4.); W = [w for w in W if yy[w[0]] == 2]
        if W: break
    good = [w for w in W if np.diff(t[w[0]:w[1]]).max() < .12 and t[w[1] - 1] - w[2] > (2.7 if d == 'rpi' else 3.9)] or W; sd = [spec.loggain(A[i:j][:, look == look[0]]).std(0).mean() for i, j, a in good]; i, j, a = good[int(np.argsort(sd)[int(.7 * (len(good) - 1))])]; z = spec.loggain(A[i:j][:, look == look[0]]); z = z - z.mean(1, keepdims=True); O[f'{d}_dyn'] = (z - z.mean(0)).astype('float32'); O[f'{d}_dyn_t'] = t[i:j] - a; print(d, z.shape, O[f'{d}_R'].shape, flush=True)
import sim; q = sim.null(1500, (np.arange(400) + .5) / 100, 100., sim.GRIDS[0], np.zeros(56), 4., 1)[:, 3:].ravel(); O['white_ccdf'] = np.quantile(q, 1 - np.logspace(0, -4, 160)); O['p'] = np.logspace(0, -4, 160)
np.savez(FIGDATA + 'spectra.npz', **O)
