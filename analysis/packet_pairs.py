"""Asus AX recording with a walking person after one packet of every pair with nearly equal arrival times is kept, so that all recordings of this receiver have the same packet rate."""
import os, sys, glob, tempfile, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle')); import spec, net, features, baselines as b
torch.set_num_threads(2); M = net.load(); TMP = os.path.join(tempfile.mkdtemp(), 'pair.npz')
F = sorted(glob.glob(features.C + 'asus__*.npz')); ST = []; r = None; rng = np.random.default_rng(0); T = 4.; G = []
def cut(A, t, y):
    k = [0]
    for i in range(1, len(t)):
        if t[i] - t[k[-1]] > .012: k.append(i)
    return A[k], t[k], y[k]
for p in F:
    f = np.load(p); y0 = int(f['y'][0]); A, t, y = cut(f['A'], f['t'], f['y']); np.savez(TMP, **{k: f[k] for k in f.files if k not in ('A', 't', 'y')}, A=A, t=t, y=y); g, A, t, sc, look, y, rate, W = features.windows(TMP, T, None); r = spec.Receiver(sc, look) if r is None else r; print(str(f['rec']), 'packets/s before %.1f after %.1f' % (len(f['t']) / np.ptp(f['t']), len(t) / np.ptp(t)), 'windows', len(W), 'class', y0, 'people', int(f['act']) if 'act' in f.files else '', flush=True)
    for i, j, a in W:
        X, tt = A[i:j], t[i:j] - a; D = spec.dft_t(tt, T, rate)
        if r.n == 0: r(X, tt, T, rate, D=D)
        h = r(spec.surrogate(X, look, rng), tt, T, rate, update=False, D=D, logged=True)[0]; e, n0 = r(X, tt, T, rate, D=D); ST.append((y0, e, h, n0)); G.append(features.grid(X / max(1, X.max() / 3e3), tt, T, sc, look)[:2]) if y0 in (0, 2) else None
y = np.array([s[0] for s in ST]); n0 = np.array([s[3] for s in ST], 'float32'); s, h = [np.mean([net.score(m, np.array([q[k] for q in ST], 'float32'), n0) for m in M], 0) for k in (1, 2)]; q = max(np.quantile(h, .99), 0)
print('TWINKLE threshold %.2f FAR %.2f%% Det %.2f%% (%d empty, %d moving)' % (q, 100 * (s[y == 0] > q).mean(), 100 * (s[y == 2] > q).mean(), (y == 0).sum(), (y == 2).sum()), 'noise level empty %.4f moving %.4f' % (np.median(n0[y == 0]), np.median(n0[y == 2]))); yy = y[(y == 0) | (y == 2)]; G = np.array(G)
for k in ('MLP', 'LeNet', 'ResNet', 'GRU', 'BiLSTM', 'CNN+GRU', 'TCN', 'ViT'): m = b.Net(k); m.load_state_dict(torch.load(f'{b.RS}bank_asus_{k}_nrm_s0.pt')); m.eval(); x = b.looks(m, G, b.nrm); t = float(np.quantile(np.load(f'{b.RS}asus__{k}__s0.npz')['source_empty'], .99)); print(k, 'FAR and Det. in %', np.round([100 * (x[yy == 0] > t).mean(), 100 * (x[yy == 2] > t).mean()], 1))
