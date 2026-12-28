"""Data of Fig. 5: the bedroom session with the most label changes, window by window. usage: python figdata_timeline.py   writes results/figdata/timeline.npz"""
import numpy as np, figstyle
from paths import COMMON, FEAT, SCORES, FIGDATA
REC = 'R1_20260922_090254'; F = np.load(FEAT + 'bed.npz'); r = F['rec'] == REC; E, t, y = F['E'][r], F['t0'][r], F['y'][r]; Z = np.load(SCORES + 'ours_bed.npz'); l = Z['link'] == 'R1'; q = max(np.quantile(Z['shuffled'][l], .99), 0); s = Z['score'][Z['rec'] == REC]
f = np.load(f'{COMMON}bed__{REC}.npz'); A, T = f['A'], f['t']; m = int((t.max() + 4 - t.min()) / 2); b = ((T - t.min()) / 2).astype(int); ok = (T >= t.min()) & (b < m); g = np.log(A + .5); g = g - np.median(g, 1, keepdims=True); D = np.full((m, A.shape[1]), np.nan)
for i in np.unique(b[ok]): D[i] = np.median(g[ok & (b == i)], 0)
D = D - np.nanmedian(D, 0)
np.savez(FIGDATA + 'timeline.npz', doppler=np.log10(np.maximum(E[:, :, 10:22].mean(2), 1e-3)), t=t, y=y, score=s, q=q, raw=D.astype('float32'), t_raw=t.min() + 2 * np.arange(m) + 1, sc=f['sc'])
print(len(t), 'windows', {int(c): (int((y == c).sum()), round(float((s[y == c] > q).mean()), 3)) for c in np.unique(y)}, 'q', q, D.shape, np.nanquantile(D, [.02, .98]), np.quantile(E[:, :, 10:22].mean(2), [.05, .5, .95, .999]))
