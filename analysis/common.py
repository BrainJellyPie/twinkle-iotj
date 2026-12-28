"""Shared pieces of the analyses: scores of every method, link-level rates, averages over receivers, paired differences.
The false alarm rate and the detection rate are always kept as (far, det, auroc) per link and averaged first over the links of a receiver, then over receivers."""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle'))
from paths import SCORES as RS, FEAT as FE, RESULTS as B, TABLES as TB, FIGDATA
from evaluate import DS, NAMES
DET = [d for d in DS if d != 'intel']
from sklearn.metrics import roc_auc_score
O = {d: {k: v for k, v in np.load(RS + f'ours_{d}.npz').items()} for d in DS}


def link_eval(s, y, l, q, minn=8):
    r = {}
    for a in np.unique(l):
        k = l == a; e, p = s[k & (y == 0)], s[k & (y == 2)]; r[str(a)] = (float((e > q[a]).mean()) if len(e) >= minn else np.nan, float((p > q[a]).mean()) if len(p) >= minn else np.nan, float(roc_auc_score(np.r_[np.zeros(len(e)), np.ones(len(p))], np.r_[e, p])) if min(len(e), len(p)) >= minn else np.nan)
    return r


def f1(v): return 'n/a' if v is None or not np.isfinite(v) else '%.1f' % (100 * v)
def table(name, rows): open(TB + name + '.tex', 'w').write('\n'.join(rows)); print('==', name); print('\n'.join(rows))
def rule(h, l, a=.01, floor=0.): return {b: max(float(np.quantile(h[l == b], 1 - a)), floor) for b in np.unique(l)}
def files(d, k): return sorted(glob.glob(f'{RS}{d}__{k}__s*.npz'))
def merge(L): return {a: tuple(float(np.mean([x[a][i] for x in L])) for i in range(3)) for a in L[0]}
def recv(D, d, i): v = np.array([x[i] for x in D[d].values()]); return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
def avg(D, i, ds=None): return float(np.mean([recv(D, d, i) for d in (ds or DET)]))
def weakest(D): m = {d: 100 * (recv(D, d, 1) - recv(D, d, 0)) for d in DET}; k = min(m, key=m.get); return m[k], k


def method(k, t):
    """rates of a compared method under threshold t, averaged over its random initializations"""
    D = {}
    for d in DS:
        L = []
        for f in files(d, k):
            z = np.load(f); s, y, l = z['score'], z['y'], z['link']; U = np.unique(l)
            if t == 'theory': s = s - np.load(f'{RS}{d}__theory.npz')['threshold']; q = {b: 0. for b in U}
            else:
                q0 = float(np.quantile(z['source_empty'], .99)); q = {b: q0 for b in U} if t == 'source' else rule(z['shuffled'], l, .01, 0. if t == 'rule0' else q0 if t == 'rule' else -1e9)
            L.append(link_eval(s, y, l, q))
        D[d] = merge(L)
    return D


def ours(t='rule'):
    return {d: link_eval(z['score'], z['y'], z['link'], rule(z['shuffled'], z['link'], .01, 0. if t == 'rule' else -1e9) if t != 'zero' else {b: 0. for b in np.unique(z['link'])}) for d, z in O.items()}


def second_half(y, l):
    """windows left for testing when the first half of the empty windows of a link serves for calibration"""
    keep = np.ones(len(y), bool); cal = np.zeros(len(y), bool)
    for b in np.unique(l):
        e = np.flatnonzero((l == b) & (y == 0)); a = e[:len(e) // 2]
        if len(a) >= 8: cal[a] = True
        keep[a] = False
    return keep, cal


def own_room(k):
    """threshold from the first half of the empty windows of the tested link, evaluated on the other windows; also TWINKLE on the same windows"""
    D, T = {}, {}
    for d in DS:
        o = O[d]; y, l = o['y'], o['link']; keep, cal = second_half(y, l)
        if k == 'ocsvm_cal': z = np.load(files(d, k)[0]); s = z['score'] - z['threshold']; q = {b: 0. for b in np.unique(l)}; ok = keep & np.isfinite(s)
        elif k == 'ours': s = o['score']; q = {b: float(np.quantile(s[cal & (l == b)], .99)) if (cal & (l == b)).sum() >= 8 else 1e9 for b in np.unique(l)}; ok = keep & np.isin(l, np.unique(l[cal]))
        else: z = np.load(files(d, k)[0]); s = z['score']; q = {b: float(np.quantile(s[cal & (l == b)], .99)) if (cal & (l == b)).sum() >= 8 else 1e9 for b in np.unique(l)}; ok = keep & np.isin(l, np.unique(l[cal]))
        D[d] = link_eval(s[ok], y[ok], l[ok], q); r = rule(o['shuffled'], l); T[d] = link_eval(o['score'][ok], y[ok], l[ok], r)
    return D, T


def own_all(k):
    """a network of the other receivers with a threshold from the first half of the empty windows of the tested link, averaged over its initializations"""
    D = {}
    for d in DS:
        L = []
        for f in files(d, k):
            z = np.load(f); s, y, l = z['score'], z['y'], z['link']; keep, cal = second_half(y, l); q = {b: float(np.quantile(s[cal & (l == b)], .99)) if (cal & (l == b)).sum() >= 8 else 1e9 for b in np.unique(l)}; ok = keep & np.isin(l, np.unique(l[cal])); L.append(link_eval(s[ok], y[ok], l[ok], q))
        D[d] = merge(L)
    return D


def quiet(k='acf_gain', n0=30):
    """statistic in standard deviations from its mean over the first 120 s of the empty room, threshold from the normalized empty windows of the other receivers"""
    N = {}
    for d in DS:
        z = np.load(files(d, k)[0]); s, y, l = z['score'].astype(float), z['y'], z['link']; u, ok = np.full(len(s), np.nan), np.zeros(len(s), bool)
        for b in np.unique(l):
            e = np.flatnonzero((l == b) & (y == 0)); c = e[:min(n0, len(e) // 2)]
            if len(c) < 8: continue
            m = l == b; u[m] = (s[m] - s[c].mean()) / (s[c].std() + 1e-9); ok[m] = True; ok[c] = False
        N[d] = (u, y, l, ok)
    D, T = {}, {}
    for d in DS:
        e = np.concatenate([(lambda v: v[np.linspace(0, len(v) - 1, min(len(v), 2000)).astype(int)])(np.sort(N[c][0][N[c][3] & (N[c][1] == 0)])) for c in DS if c != d]); q = float(np.quantile(e, .99)); u, y, l, ok = N[d]; L = np.unique(l[ok]); D[d] = link_eval(u[ok], y[ok], l[ok], {b: q for b in L}); o = O[d]; T[d] = link_eval(o['score'][ok], y[ok], l[ok], rule(o['shuffled'], l))
    return D, T


def past(h, l):
    """threshold from the shuffled windows before the current one, zero for the first 20 windows of a link"""
    q = np.zeros(len(h))
    for b in np.unique(l): k = np.flatnonzero(l == b); v = h[k]; q[k] = [max(np.quantile(v[:i], .99), 0) if i >= 20 else 0 for i in range(len(k))]
    return q


def otsu(v, bins=256):
    """threshold that maximizes the variance between the two groups that it separates"""
    v = np.asarray(v, float); h, e = np.histogram(v, bins); c = (e[1:] + e[:-1]) / 2; w = np.cumsum(h); m = np.cumsum(h * c); W, M = w[-1], m[-1]; b = np.where((w > 0) & (w < W), (M * w / W - m) ** 2 / (w * (W - w) + 1e-12), 0); return float(e[1:][np.argmax(b)])


def unlabeled(k, how):
    """thresholds without labels on the tested link: Otsu on all its windows, or a baseline of the quiet windows that follows the link (after AR-Alarm) with one threshold from the other receivers"""
    if how == 'otsu':
        D = {}
        for d in DS: z = np.load(files(d, k)[0]); s, y, l = z['score'].astype(float), z['y'], z['link']; D[d] = link_eval(s, y, l, {b: otsu(s[l == b]) for b in np.unique(l)})
        return D
    def follow(s, delta, n=15):                                              # ratio to the largest value of the last n windows that were judged as static
        q, r = list(s[:1]), np.empty(len(s))
        for i, v in enumerate(s): r[i] = v / (max(q[-n:]) + 1e-12); q += [v] if r[i] <= delta else []
        return r
    def ratios(delta):
        N = {}
        for d in DS:
            z = np.load(files(d, k)[0]); s, y, l = z['score'].astype(float), z['y'], z['link']; u = np.empty(len(s))
            for b in np.unique(l): m = np.flatnonzero(l == b); u[m] = follow(s[m], delta)
            N[d] = (u, y, l)
        return N
    best = {}
    for d in DS:                                                             # delta is chosen on the other receivers: largest margin
        c = []
        for delta in GRID:
            N = CACHE.setdefault((k, delta), None) or CACHE.__setitem__((k, delta), ratios(delta)) or CACHE[k, delta]; E = [link_eval(*N[o], {b: delta for b in np.unique(N[o][2])}) for o in DET if o != d]; c.append(np.mean([np.nanmean([x[1] for x in e.values()]) - np.nanmean([x[0] for x in e.values()]) for e in E]))
        j = GRID[int(np.argmax(c))]; BESTD[d] = j; N = CACHE[k, j]; best[d] = link_eval(*N[d], {b: j for b in np.unique(N[d][2])})
    return best


GRID, CACHE, BESTD = [.6, .7, .8, .9, 1., 1.1, 1.2, 1.3, 1.5, 2., 3.], {}, {}


def paired(a, b, n=20000, seed=0):
    """difference of (detection - false alarms) per link; interval from resampling receivers and, inside them, links"""
    G = []
    for d in DET:
        v = [100 * ((a[d][l][1] - a[d][l][0]) - (b[d][l][1] - b[d][l][0])) for l in a[d] if l in b[d] and np.isfinite([a[d][l][1], a[d][l][0], b[d][l][1], b[d][l][0]]).all()]
        if v: G.append(np.array(v))
    x = np.concatenate(G); r = np.random.default_rng(seed); L = x[r.integers(len(x), size=(n, len(x)))].mean(1)
    H = np.empty(n)
    for i in range(n): H[i] = np.concatenate([G[j][r.integers(len(G[j]), size=len(G[j]))] for j in r.integers(len(G), size=len(G))]).mean()
    R = np.array([g.mean() for g in G]); HR = np.array([np.mean([G[j][r.integers(len(G[j]), size=len(G[j]))].mean() for j in r.integers(len(G), size=len(G))]) for _ in range(n)])
    return dict(gain=float(x.mean()), links=len(x), link=(float(np.quantile(L, .025)), float(np.quantile(L, .975))), nested=(float(np.quantile(H, .025)), float(np.quantile(H, .975))), rgain=float(R.mean()), receiver=(float(np.quantile(HR, .025)), float(np.quantile(HR, .975))), per_receiver=R.round(1).tolist(), diff=x)


NETS = [('MLP', 'MLP'), ('LeNet', 'LeNet'), ('ResNet', 'ResNet'), ('ResNet, raw amplitude', 'raw_ResNet'), ('GRU', 'GRU'), ('BiLSTM', 'BiLSTM'), ('CNN+GRU', 'CNN+GRU'), ('TCN', 'TCN'), ('ViT', 'ViT'), ('DANN', 'dg_DANN'), ('CORAL', 'dg_CORAL'), ('MixStyle', 'dg_MixStyle'), ('AdaBN', 'tta_AdaBN'), ('TENT', 'tta_TENT'), ('T3A', 'tta_T3A')]      # name in the tables, name of the score files
