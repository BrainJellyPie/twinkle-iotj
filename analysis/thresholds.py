"""Sources of the threshold: order of the windows when the threshold comes from past windows, effect of the shuffled quantile (Table S4), nominal rates (Table S3), noise settings (Table S1), and five sources of the threshold for the other detectors (Table S14).
usage: python thresholds.py   after main_tables.py and settings.py"""
from common import *
def f1p(v): return round(100 * float(v), 1)


def in_order(z, order):
    """threshold from the earlier windows when the classes are processed in the given order"""
    q = np.zeros(len(z['score'])); l = z['link']
    for b in np.unique(l): k = np.flatnonzero(l == b); k = k[np.argsort([order[y] for y in z['y'][k]], kind='stable')]; q[k] = past(z['shuffled'][k], np.zeros(len(k)))
    return q


T = ours(); zero = lambda l: dict.fromkeys(np.unique(l), 0.)
for nm, o in (('moving first', {2: 0, 1: 1, 3: 1, 0: 2}), ('empty first', {0: 0, 1: 1, 3: 1, 2: 2})): D = {d: link_eval(z['score'] - in_order(z, o), z['y'], z['link'], zero(z['link'])) for d, z in O.items()}; print('past windows,', nm, 'false alarms', f1p(avg(D, 0)), 'detected', f1p(avg(D, 1)))
# quantile and lower bound of zero
QT = []
for d in DET:
    z = O[d]; q = {b: float(np.quantile(z['shuffled'][z['link'] == b], .99)) for b in np.unique(z['link'])}; QT.append('%s & %d of %d & %s & %s \\\\' % (NAMES[d], sum(v > 0 for v in q.values()), len(q), f1(recv(ours('zero'), d, 0)), f1(recv(ours(), d, 0)))); print('quantile', d, {k: round(v, 2) for k, v in q.items()}, 'links above zero', sum(v > 0 for v in q.values()), 'of', len(q), 'FAR zero only', f1(recv(ours('zero'), d, 0)), 'rule', f1(recv(ours(), d, 0)))
QT += ['\\midrule', 'Mean & & %s & %s \\\\' % (f1(avg(ours('zero'), 0)), f1(avg(ours(), 0)))]; table('sup_quantile', QT)
# nominal rates
A = [.001, .003, .01, .03, .1]; X = []
for a in A:
    D = {d: link_eval(z['score'], z['y'], z['link'], rule(z['shuffled'], z['link'], a, 0.)) for d, z in O.items()}; E = {d: link_eval(z['score'], z['y'], z['link'], rule(z['shuffled'], z['link'], a, -1e9)) for d, z in O.items()}; X.append('%g & %s & %s & %s & %s \\\\' % (100 * a, f1(avg(D, 0)), f1(avg(D, 1)), f1(avg(E, 0)), f1(avg(E, 1))))
table('sup_rate', X)
# settings of the noise measurement
SF = {d: json.load(open(B + f'settings_{d}.json')) for d in DET}; X = []; mean = lambda s, i: np.mean([np.nanmean([np.nan if v[i] is None else v[i] for v in SF[d][s].values()]) for d in DET])
for s, n in dict(base='As in the main paper', band_low='Noise band from 0.4 to 0.8', band_high='Noise band from 0.6 to 0.95', memory_5='Memory of $\\mathbf{R}$ of 5 windows', memory_30='Memory of $\\mathbf{R}$ of 30 windows', mean_5='Local mean of 5 packets', mean_17='Local mean of 17 packets').items(): X.append('%s & %s & %s \\\\' % (n, f1(mean(s, 0)), f1(mean(s, 1))) + ('\n\\midrule' if s == 'base' else ''))
table('sup_settings', X)
# networks: threshold from receivers that the scoring network has not seen
CV = {}
for n, k in NETS:
    D = {}
    for d in DS:
        L = []
        for i in range(len(files(d, k))):
            e = []
            for c in DS:
                if c == d or c == 'intel': continue
                Fc = files(c, k); z = np.load(Fc[min(i, len(Fc) - 1)]); x = np.sort(z['score'][z['y'] == 0]); e.append(x[np.linspace(0, len(x) - 1, 300).astype(int)] if len(x) else x)
            q = float(np.quantile(np.concatenate(e), .99)); z = np.load(files(d, k)[i]); L.append(link_eval(z['score'], z['y'], z['link'], {b: q for b in np.unique(z['link'])}))
        D[d] = merge(L)
    CV[n] = (f1p(avg(D, 0)), f1p(avg(D, 1)), round(weakest(D)[0], 1)); print('threshold from unseen receivers', n, CV[n])
# detection at 5 % false alarms on the same link, all windows
def at5(score):
    D = {}
    for d in DET: s, y, l = score(d); D[d] = np.nanmean([(s[(l == b) & (y == 2)] > np.quantile(s[(l == b) & (y == 0)], .95)).mean() if min(((l == b) & (y == 0)).sum(), ((l == b) & (y == 2)).sum()) >= 8 else np.nan for b in np.unique(l)])
    return f1p(np.mean(list(D.values()))), {d: f1p(v) for d, v in D.items()}
A5 = {'TWINKLE': at5(lambda d: (O[d]['score'], O[d]['y'], O[d]['link']))[0]}; print('at 5 %: TWINKLE', A5['TWINKLE'])
for n, k in [('WiDetect', 'acf_gain')] + NETS:
    r = [at5(lambda d: (lambda z: (z['score'].astype(float), z['y'], z['link']))(np.load(files(d, k)[min(i, len(files(d, k)) - 1)]))) for i in range(min(len(files(d, k)) for d in DET))]; A5[n] = round(float(np.mean([x[0] for x in r])), 1); print('at 5 %:', n, A5[n])
S = json.load(open(FIGDATA + 'summary.json'))['rule_on_others']; L = []; g = lambda v, *k: ['%.1f' % v[x] if x in v else '' for x in k]
for n, v in S.items():
    if n == 'TWINKLE': L.append('\\midrule')
    L.append(' & '.join([n] + g(v, 'source_far', 'source_det') + (['%.1f' % x for x in CV[n][:2]] if n in CV else ['', '']) + g(v, 'rule_far', 'rule_det', 'own_far', 'own_det') + ['%.1f' % A5[n]]) + ' \\\\')
table('sup_thresholds', L)
