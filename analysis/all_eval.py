"""Rates and alarms when every window is processed without labels. Labels serve only to count: false alarm and detection rates on the same empty and moving windows as in the main comparison, alarms per hour in the empty rooms, and detected walks of at least 24 s.
The count of consecutive windows runs through every window, also through those with a change of label, and starts again only after a gap in the recording.
usage: python all_eval.py   after all_windows.py; writes results/all_windows.json"""
from common import *
import torch, baselines as bl
torch.set_num_threads(2); M6 = ['wall', 'do3', 'rip', 'bed', 'i5300', 'asus']; Z = {d: dict(np.load(f'{RS}all_{d}.npz')) for d in DS}; FZ = {d: np.load(FE + d + '.npz') for d in DS}


def alarms_all(A, n):
    """A: dataset -> above threshold for every window; onsets in empty windows per hour, share of detected walks, median delay; averages over links, then receivers"""
    F, P, D, per = [], [], [], {}
    for d in M6:
        z = Z[d]; y, l, rec, t0, a = z['y'], z['link'], z['rec'], z['t0'], A[d]; N = len(y); run = np.zeros(N, int); new = np.ones(N, bool)
        for i in range(N):
            new[i] = i == 0 or rec[i] != rec[i - 1] or l[i] != l[i - 1] or abs(t0[i] - t0[i - 1] - 4) > .1; run[i] = (0 if new[i] else run[i - 1]) + 1 if a[i] else 0
        on = run >= n; start = on & (new | ~np.r_[False, on[:-1]]); f, p, dl = {}, {}, []
        for b in np.unique(l):
            e = (l == b) & (y == 0)
            if e.sum(): f[b] = start[e].sum() / (e.sum() * 4 / 3600)
        i = 0
        while i < N:
            if y[i] != 2: i += 1; continue
            j = i
            while j + 1 < N and y[j + 1] == 2 and not new[j + 1]: j += 1
            if j - i + 1 >= 6: k = np.flatnonzero(on[i:j + 1]); p.setdefault(l[i], []).append(len(k) > 0); dl += [(k[0] + 1) * 4] if len(k) else []
            i = j + 1
        F.append(np.mean(list(f.values()))); P.append(np.mean([np.mean(v) for v in p.values()]) if p else np.nan); D.append(np.median(dl) if dl else np.nan); per[d] = (round(float(F[-1]), 2), round(100 * float(P[-1]), 1), sum(len(v) for v in p.values()))
    return float(np.mean(F)), 100 * float(np.nanmean(P)), float(np.nanmean(D)), per


R = {}
def rates(A): return {d: {str(b): tuple(float(A[d][(Z[d]['link'] == b) & (Z[d]['y'] == c)].mean()) if ((Z[d]['link'] == b) & (Z[d]['y'] == c)).sum() >= 8 else np.nan for c in (0, 2)) + (0.,) for b in np.unique(Z[d]['link'])} for d in DS}


for d in DS:
    y, l = Z[d]['y'], Z[d]['link']; o = O[d]; k = y >= 0; print(d, 'all', len(y), 'mixed or unlabeled', int((y == -2).sum()), 'labeled', int(k.sum()), 'main', len(o['y']), 'same labels', len(o['y']) == k.sum() and (o['y'] == y[k]).all(), 'median score change', np.round(np.median(np.abs(Z[d]['score'][k] - o['score'])), 3) if len(o['y']) == k.sum() else None)
S = {'TWINKLE': {d: Z[d]['score'] > np.array([rule(Z[d]['shuffled'], Z[d]['link'])[b] for b in Z[d]['link']]) for d in DS}, 'TWINKLE, past windows': {d: Z[d]['score'] > past(Z[d]['shuffled'], Z[d]['link']) for d in DS}}
S['WiDetect'] = {d: Z[d]['acf'] > np.quantile(np.load(files(d, 'acf_gain')[0])['source_empty'], .99) for d in DS}
S['WiDetect, Otsu'] = {d: Z[d]['acf'] > np.array([{b: otsu(Z[d]['acf'][Z[d]['link'] == b]) for b in np.unique(Z[d]['link'])}[b] for b in Z[d]['link']]) for d in DS}
def follow(s, delta, n=15):
    q, r = list(s[:1]), np.empty(len(s))
    for i, v in enumerate(s): r[i] = v / (max(q[-n:]) + 1e-12); q += [v] if r[i] <= delta else []
    return r
A_ = {}
for d in DS:
    l = Z[d]['link']; u = np.empty(len(l))
    for b in np.unique(l): m = np.flatnonzero(l == b); u[m] = follow(Z[d]['var'][m].astype(float), 1.1)
    A_[d] = u > 1.1
S['AR-Alarm'] = A_; OUT = {}
for nm, A in S.items():
    D = rates(A); OUT[nm] = dict(far=100 * avg(D, 0), det=100 * avg(D, 1), margin_lowest=weakest(D), alarms={n: alarms_all(A, n) for n in (1, 3, 5)}, recv={d: (round(100 * recv(D, d, 0), 1), round(100 * recv(D, d, 1), 1)) for d in DS}); v = OUT[nm]; print('%-22s FAR %.2f Det %.2f' % (nm, v['far'], v['det']), {n: tuple(np.round(a[:3], 2)) for n, a in v['alarms'].items()}, v['recv'], flush=True)
print('TWINKLE past, three windows', OUT['TWINKLE, past windows']['alarms'][3][3]); print('TWINKLE, three windows', OUT['TWINKLE']['alarms'][3][3])
# networks: scores of the labeled windows from the main comparison, scores of the other windows from the stored weights
NN = [('MLP', 'MLP'), ('LeNet', 'LeNet'), ('ResNet', 'ResNet'), ('GRU', 'GRU'), ('BiLSTM', 'BiLSTM'), ('CNN+GRU', 'CNN+GRU'), ('TCN', 'TCN'), ('ViT', 'ViT')]
for nm, k in NN:
    V = {n: [] for n in (1, 3, 5)}; seeds = min(len(files(d, k)) for d in M6)
    for s in range(seeds):
        A = {}
        for d in M6:
            f = np.load(files(d, k)[s]); q = float(np.quantile(f['source_empty'], .99)); a = np.zeros(len(Z[d]['y'])); m = Z[d]['y'] >= 0; a[m] = f['score']; x = Z[d]['extra']
            if len(x): net_ = bl.Net(k); net_.load_state_dict(torch.load(f'{RS}bank_{d}_{k}_nrm_s{s}.pt')); net_.eval(); g = Z[d]['grid']; a[x] = np.mean([bl.logit(net_, bl.nrm(g[:, v].astype('float32'))) for v in range(g.shape[1])], 0)
            A[d] = a > q
        for n in V: V[n].append(alarms_all(A, n)[:3])
    OUT[nm] = dict(alarms={n: np.mean(v, 0).tolist() for n, v in V.items()}); print('%-10s seeds %d' % (nm, seeds), {n: np.round(v, 2).tolist() for n, v in OUT[nm]['alarms'].items()}, flush=True)
json.dump(OUT, open(B + 'all_windows.json', 'w'), default=lambda v: v.item() if hasattr(v, 'item') else str(v))
