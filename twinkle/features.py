"""Cut every recording into windows and store, per window: secondary spectrum E, the same spectrum after the packets were shuffled in time (S), common-grid amplitudes for the comparison networks, classical motion statistics.
usage: python features.py <dataset> [window seconds] [hop seconds, 0 = window] [none|diag]   the last argument selects a version without noise levels per subcarrier or without whitening"""
import sys, glob, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec

from paths import COMMON as C, FEAT as F


def windows(rec, T=4., hop=None, minfrac=.6):
    f = np.load(rec, allow_pickle=False); A, t, sc, look, y = [f[k] for k in ('A', 't', 'sc', 'look', 'y')]; ok = (np.median(A, 1) > 0) & np.r_[True, np.abs(np.diff(A, axis=0)).max(1) > 0]; A, t, y = A[ok], t[ok], y[ok]          # packets without a channel estimate, or that repeat the previous one, are dropped
    if len(t) < 100: return f, A, t, sc, look, y, 1., []
    rate = 1 / np.median(np.diff(t)); hop = hop or T; o = []
    for a in np.arange(0, t[-1] - T + .06, hop):
        i, j = np.searchsorted(t, [a, a + T])
        if j - i < minfrac * rate * T or y[i] < 0 or (y[i:j] != y[i]).any() or np.diff(t[i:j]).max() > .5: continue
        o.append((i, j, a))
    return f, A, t, sc, look, y, rate, o


def grid(X, t, T, sc, look, n=200, K=56, L=4):
    """[looks, 200, 56] amplitudes on a common 4 s x 17.5 MHz grid, used by the comparison networks"""
    ls = [l for l in np.unique(look) if (look == l).sum() >= 12]; ls = [ls[i] for i in np.unique(np.linspace(0, len(ls) - 1, min(L, len(ls))).round().astype(int))]; o = []
    m = int(round(n * T / 4)); b = np.minimum((t / T * m).astype(int), m - 1); cnt = np.bincount(b, minlength=m); g = np.linspace(-8.75, 8.75, K)
    for l in ls:
        c = look == l; Z = X[:, c]; s = sc[c]; Q = np.zeros((m, Z.shape[1])); np.add.at(Q, b, Z); ok = cnt > 0; Q[ok] /= cnt[ok, None]
        if not ok.all():
            q = np.searchsorted(np.flatnonzero(ok), np.arange(m)).clip(0, ok.sum() - 1); Q = Q[np.flatnonzero(ok)[q]]
        s = (s - s.mean()) / (np.ptp(s) / 2) * 8.75; j = np.clip(np.searchsorted(s, g), 1, len(s) - 1); w = np.clip((g - s[j - 1]) / (s[j] - s[j - 1]), 0, 1); Q = Q[:, j - 1] * (1 - w) + Q[:, j] * w
        if m < n: Q = np.pad(Q, ((0, n - m), (0, 0)), mode='reflect')
        o.append(Q)
    while len(o) < L: o.append(o[len(o) % len(ls)])
    return np.array(o, 'float32')


def classic(X, look):
    """motion statistics from the literature, amplitude in, one number out (larger = more motion)"""
    o = {}; G = X / (np.median(X) + 1e-12); g = np.zeros_like(G)
    for l in np.unique(look): c = look == l; g[:, c] = G[:, c] / (G[:, c].mean(1, keepdims=True) + 1e-12)        # gain aligned copy
    for nm, Z in (('raw', G), ('gain', g)):
        P = Z ** 2; P = P - P.mean(0); v = (P ** 2).sum(0) + 1e-12; r = (P[1:] * P[:-1]).sum(0) / v
        o['acf_' + nm] = r.mean()                                                                                 # motion statistic of WiDetect: lag-one autocorrelation of channel power
        o['var_' + nm] = np.median(Z.std(0) / (Z.mean(0) + 1e-12))                                                 # amplitude variation
        turb = Z.std(1) / (Z.mean(1) if nm == 'gain' else 1); k = max(3, len(turb) // 8); o['turb_' + nm] = np.mean([turb[i:i + k].var() for i in range(0, len(turb) - k + 1, k)])   # moving variance of spatial turbulence
        q = Z - Z.mean(0); q = q / (q.std(0) + 1e-9); q = q[:, ::max(1, q.shape[1] // 64)]; e = np.linalg.eigvalsh(q.T @ q / len(q)); o['eig_' + nm] = e[-1] / e.sum()              # largest eigenvalue share
    return o


def run(ds, T=4., hop=None, keepamp=True, whiten='full', perdelay=True, tag=''):
    """one Receiver per link, windows in time order; every window is also processed once as its own empty room (S, see spec.surrogate)"""
    rng = np.random.default_rng(0); O = {k: [] for k in ('E', 'S', 'n0', 'A', 'y', 'link', 'rec', 'chip', 'stat', 'stat_s', 'looks', 'rate', 'act', 't0')}; RX = {}
    for rec in sorted(glob.glob(C + ds + '__*.npz')):
        f, A, t, sc, look, y, rate, W = windows(rec, T, hop); link = str(f['link']); r = RX.setdefault(link, spec.Receiver(sc, look, whiten))
        for i, j, a in W:
            X, tt = A[i:j], t[i:j] - a; D = spec.dft_t(tt, T, rate)
            if r.n == 0: r(X, tt, T, rate, D=D)                                                        # the very first window only teaches the noise correlation
            sg = spec.surrogate(X, look, rng); O['S'].append(np.clip(r(sg, tt, T, rate, update=False, D=D, perdelay=perdelay, logged=True)[0], 1e-3, 6e4).astype('float16')); e, n0 = r(X, tt, T, rate, D=D, perdelay=perdelay); O['E'].append(np.clip(e, 1e-3, 6e4).astype('float16')); O['n0'].append(n0)
            if keepamp: c = classic(X, look); O['stat'].append(list(c.values())); O['stat_s'].append(list(classic(np.exp(sg), look).values())); O['A'].append(grid(X / max(1, X.max() / 3e3), tt, T, sc, look).astype('float16'))
            for k, v in (('y', y[i]), ('link', link), ('rec', str(f['rec'])), ('chip', str(f['chip'])), ('looks', len(r.ls)), ('rate', rate), ('act', int(f['act']) if 'act' in f.files else -1), ('t0', a)): O[k].append(v)
    np.savez(F + ds + tag + '.npz', **{k: np.array(v) for k, v in O.items() if len(v)}, stat_names=np.array(list(c) if keepamp else []))
    print(ds, tag, len(O['y']), 'windows', {int(a): int(b) for a, b in zip(*np.unique(O['y'], return_counts=True))}, flush=True)


if __name__ == '__main__':
    run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 4., hop=float(sys.argv[3]) if len(sys.argv) > 3 and float(sys.argv[3]) > 0 else None, whiten=sys.argv[4] if len(sys.argv) > 4 else 'full', keepamp=len(sys.argv) < 5, perdelay=not (len(sys.argv) > 4 and sys.argv[4] == 'none'), tag='_' + sys.argv[4] if len(sys.argv) > 4 else '')
