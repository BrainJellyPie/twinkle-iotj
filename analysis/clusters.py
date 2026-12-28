"""Intervals and corrected tests of the main comparison when links that recorded the same person at the same time count as one unit (four RippleSign boards, three links in office B of Intel 5300).
usage: python clusters.py   after main_tables.py"""
from common import *
from scipy.stats import wilcoxon
S = json.load(open(FIGDATA + 'summary.json'))['methods']; num = lambda v: np.nan if v is None else float(v); T = ours()
UNIT = {'rip': lambda l: 'router' if l.startswith('router') else l, 'i5300': lambda l: 'office B' if l.startswith('260') else l}


def boot(a, b, units, n=20000, seed=0):
    """mean gain in margin, its interval from resampling receivers and the units inside them, and the gain of every unit"""
    G = []
    for d in DET:
        g = {}
        for l in a[d]:
            if l in b[d] and np.isfinite([*a[d][l][:2], *b[d][l][:2]]).all(): g.setdefault(UNIT[d](l) if units and d in UNIT else l, []).append(100 * ((a[d][l][1] - a[d][l][0]) - (b[d][l][1] - b[d][l][0])))
        G.append([np.array(v) for v in g.values()])
    r = np.random.default_rng(seed); o = np.empty(n)
    for i in range(n): o[i] = np.mean([np.concatenate([G[j][k] for k in r.integers(len(G[j]), size=len(G[j]))]).mean() for j in r.integers(len(G), size=len(G))])
    return np.mean([np.concatenate(g).mean() for g in G]), np.quantile(o, .025), np.quantile(o, .975), [np.mean(v) for g in G for v in g]


P = {}; shift = 0
for q, E in S.items():
    if q.startswith('ours'): continue
    k, t = q.split('|'); D = {d: {r['link']: (num(r['far']), num(r['det'])) for r in E[d]} for d in DS}; me = quiet(k)[1] if t == 'quiet' else own_room(k)[1] if t == 'own' else T
    a, c = boot(me, D, False), boot(me, D, True); P[q] = float(wilcoxon(c[3]).pvalue); shift = max(shift, abs(a[1] - c[1]), abs(a[2] - c[2])); print('%-22s links %5.1f [%5.1f, %5.1f]   units %5.1f [%5.1f, %5.1f]' % (q, *a[:3], *c[:3]), flush=True)
o = sorted(P, key=P.get); c = 0
for i, q in enumerate(o): c = max(c, min(1, P[q] * (len(o) - i))); print('%-22s p with Holm correction, units: %.3f' % (q, c))
print('largest shift of an interval end %.1f points' % shift)
