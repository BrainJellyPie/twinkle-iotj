"""Noise reference learned in one state of the room. For every link with both classes the noise correlation R and the shuffled scores come either from the empty windows alone or from the windows with a moving person alone; the windows of the other class are then scored with this reference.
Also stores the noise level of the two states. usage: python reference.py <dataset>"""
import os, sys, glob, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle'))
import spec, net, features
from paths import RESULTS
torch.set_num_threads(1); ds = sys.argv[1]; T = 2.9 if ds == 'rpi' else 4.; M = net.load()
W = {}
for rec in sorted(glob.glob(features.C + ds + '__*.npz')):
    f, A, t, sc, look, y, rate, w = features.windows(rec, T, None); link = str(f['link'])
    for i, j, a in w:
        if y[i] in (0, 2): W.setdefault(link, {0: [], 2: []})[int(y[i])].append((A[i:j], t[i:j] - a, sc, look, rate))
O = {}; rng = np.random.default_rng(0)
def sc_(E, n): E = np.array(E, 'float32'); return np.mean([net.score(m, E, np.array(n, 'float32')) for m in M], 0)
for l, C in W.items():
    if min(len(C[0]), len(C[2])) < 8: continue
    lim = lambda q: [q[z] for z in np.unique(np.linspace(0, len(q) - 1, min(len(q), 700)).astype(int))]
    P, Z = lim(C[2]), lim(C[0]); sc, look = P[0][2], P[0][3]
    def learn(L):
        """run through the windows; returns the receiver state, scores of the windows and of their shuffled copies"""
        r = spec.Receiver(sc, look); e, n, h = [], [], []
        for X, t, _, _, rate in L:
            D = spec.dft_t(t, T, rate)
            if r.n == 0: r(X, t, T, rate, D=D)
            h.append(r(spec.surrogate(X, look, rng), t, T, rate, update=False, D=D, logged=True)[0]); a, b = r(X, t, T, rate, D=D); e.append(a); n.append(b)
        return r, sc_(e, n), sc_(h, n), np.array(n)
    rp, sp, hp, np_ = learn(P); re, se, he, ne = learn(Z)
    def judge(r, L):
        """scores of windows of the other class with a fixed noise correlation"""
        e, n = [], []
        for X, t, _, _, rate in L: a, b = r(X, t, T, rate, update=False); e.append(a); n.append(b)
        return sc_(e, n)
    s0, s2 = judge(rp, Z), judge(re, P); q, qe = max(np.quantile(hp, .99), 0), max(np.quantile(he, .99), 0)
    O[l] = dict(moving=sp, moving_shuffled=hp, moving_level=np_, empty=se, empty_shuffled=he, empty_level=ne, empty_with_moving_reference=s0, moving_with_empty_reference=s2)
    print(ds, l, len(P), len(Z), 'noise level moving %.4f empty %.4f' % (np.median(np_), np.median(ne)), 'false alarms and detection: moving reference %.3f %.3f, empty reference %.3f %.3f' % ((s0 > q).mean(), (sp > q).mean(), (se > qe).mean(), (s2 > qe).mean()), flush=True)
np.save(f'{RESULTS}reference_{ds}.npy', O, allow_pickle=True)
