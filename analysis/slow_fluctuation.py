"""Strength of the slow fluctuation in the windows with a moving person and in the empty windows of every receiver: standard deviation over time of the running mean over nine packets of the gain-corrected log amplitude, median over the subcarriers."""
import os, sys, glob, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle')); import features, spec
for ds in ('wall', 'do3', 'rip', 'bed', 'rpi', 'intel', 'i5300', 'asus'):
    R = {0: [], 2: []}
    for rec in sorted(glob.glob(features.C + ds + '__*.npz')):
        f, A, t, sc, look, y, rate, w = features.windows(rec, 2.9 if ds == 'rpi' else 4., None); w = [x for x in w if y[x[0]] in (0, 2)]
        for i, j, a in [w[z] for z in np.unique(np.linspace(0, len(w) - 1, min(len(w), 30)).astype(int))] if w else []:
            c = look == look[0]; z = spec.loggain(A[i:j][:, c]); z = z - z.mean(1, keepdims=True); k = 9; C = np.cumsum(np.vstack([np.zeros((1, z.shape[1])), z]), 0); m = (C[k:] - C[:-k]) / k; v = m.var(0); n = (z[1:] - z[:-1]).var(0) / 2 / k; R[int(y[i])].append(np.median(np.sqrt(np.maximum(v - n, 0))))
    print(ds, 'share of moving windows below 1 %%: %.3f, below 2 %%: %.3f' % (np.mean(np.array(R[2]) < .01), np.mean(np.array(R[2]) < .02)) if R[2] else '')
    print(ds, {('empty' if c == 0 else 'moving'): (len(v), [round(100 * float(x), 2) for x in np.percentile(v, [10, 50, 90])]) for c, v in R.items() if v}, flush=True)
