"""Operation without labels. Every window with enough packets is processed in the order of time, also those in which the label changes or is missing; none of them is left out of the noise correlation, the shuffled scores or the count of consecutive windows.
Labels are stored only for the evaluation: 0 empty, 2 moving, 1 and 3 other, -2 mixed or missing. usage: python all_windows.py <dataset>"""
import os; os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys, glob, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle'))
import spec, net, features
from paths import SCORES
torch.set_num_threads(1); torch.set_flush_denormal(True); ds = sys.argv[1]; T = 2.9 if ds == 'rpi' else 4.; t00 = time.time()
M = net.load()


def windows_all(rec):
    f = np.load(rec, allow_pickle=False); A, t, sc, look, y = [f[k] for k in ('A', 't', 'sc', 'look', 'y')]; ok = (np.median(A, 1) > 0) & np.r_[True, np.abs(np.diff(A, axis=0)).max(1) > 0]; A, t, y = A[ok], t[ok], y[ok]
    if len(t) < 100: return f, A, t, sc, look, y, 1., []
    rate = 1 / np.median(np.diff(t)); o = []
    for a in np.arange(0, t[-1] - T + .06, T):
        i, j = np.searchsorted(t, [a, a + T])
        if j - i < .6 * rate * T or np.diff(t[i:j]).max() > .5: continue                      # conditions on the packets only
        o.append((i, j, a, int(y[i]) if y[i] >= 0 and (y[i:j] == y[i]).all() else -2))
    return f, A, t, sc, look, y, rate, o


def sc_(E, n): E = np.array(E, 'float32'); return np.mean([net.score(m, E, np.array(n, 'float32')) for m in M], 0)


rng = np.random.default_rng(0); RX = {}; O = {k: [] for k in ('score', 'shuffled', 'y', 'link', 'rec', 't0', 'n0', 'acf', 'var')}; G, GI = [], []; BE, BS, BN = [], [], []; cnt = 0


def flush():
    if BE: O['score'].extend(sc_(BE, BN).tolist()); O['shuffled'].extend(sc_(BS, BN).tolist()); BE.clear(); BS.clear(); BN.clear()


for rec in sorted(glob.glob(features.C + ds + '__*.npz')):
    f, A, t, sc, look, y, rate, W = windows_all(rec); link = str(f['link']); r = RX.setdefault(link, spec.Receiver(sc, look))
    for i, j, a, c in W:
        X, tt = A[i:j], t[i:j] - a; D = spec.dft_t(tt, T, rate)
        if r.n == 0: r(X, tt, T, rate, D=D)
        sg = spec.surrogate(X, look, rng); h, _ = r(sg, tt, T, rate, update=False, D=D, logged=True)
        e, n0 = r(X, tt, T, rate, D=D)
        cnt += 1; BE.append(e); BS.append(h); BN.append(n0); q = features.classic(X, look); O['acf'].append(q['acf_gain']); O['var'].append(q['var_gain'])
        for k, v in (('y', c), ('link', link), ('rec', str(f['rec'])), ('t0', a), ('n0', n0)): O[k].append(v)
        if c == -2: GI.append(len(O['y']) - 1); G.append(features.grid(X / max(1, X.max() / 3e3), tt, T, sc, look).astype('float16')[:min(4, len(r.ls))])
        if len(BE) >= 512: flush(); print(ds, cnt, round(time.time() - t00), flush=True)
flush()
np.savez(f'{SCORES}all_{ds}.npz', **{k: np.array(v) for k, v in O.items()}, extra=np.array(GI, int), grid=np.array(G, 'float16') if G else np.zeros((0, 1, 200, 56), 'float16'))
u = np.array(O['y']); print(ds, len(u), 'windows', {int(k): int((u == k).sum()) for k in np.unique(u)}, round(time.time() - t00), 's', flush=True)
