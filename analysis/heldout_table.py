"""All methods on the held-out links: Tables S20 and S21 and the numbers behind Fig. 7(d) (results/heldout_all.json).
usage: python heldout_table.py   after collect.py and heldout.py"""
from common import *
C = json.load(open(B + 'results.json'))['heldout']; HELD = ('c_tp', 'c_asus', 'c_i5300'); H = {}; row = lambda k: {d + '|' + r['link']: (r['far'], r['det']) for d in HELD for r in (C[d]['mean']['rule'] if k == 'ours' else C[d][k])}
H['TWINKLE'], H['WiDetect'], H['WiDetect, theory'] = row('ours'), row('acf_source'), row('acf_theory'); H.update(json.load(open(B + 'heldout_networks.json')))
# detectors that use the tested link: Otsu and AR-Alarm without labels, WiDetect calibrated with the first half of the empty windows
unlabeled('var_gain', 'follow'); delta = float(np.median(list(BESTD.values()))); KEYS = [a + '_' + n for n in ('raw', 'gain') for a in ('acf', 'var', 'turb', 'eig')]; N = {'WiDetect, Otsu': {}, 'AR-Alarm': {}, 'WiDetect, empty room': {}}; PAST = {}
for d in HELD:
    F = np.load(FE + d + '.npz'); y, l = F['y'], F['link']
    for b in np.unique(l):
        m = np.flatnonzero(l == b); yy = y[m]; det = lambda a: float(a[yy == 2].mean()) if (yy == 2).sum() >= 8 else None; s = F['stat'][m, KEYS.index('acf_gain')].astype(float); a = s > otsu(s); N['WiDetect, Otsu'][f'{d}|{b}'] = (float(a[yy == 0].mean()), det(a))
        v = F['stat'][m, KEYS.index('var_gain')].astype(float); q, r = list(v[:1]), np.empty(len(v))
        for i, x in enumerate(v): r[i] = x / (max(q[-15:]) + 1e-12); q += [x] if r[i] <= delta else []
        N['AR-Alarm'][f'{d}|{b}'] = (float((r[yy == 0] > delta).mean()), det(r > delta)); e = np.flatnonzero(yy == 0); a = s > np.quantile(s[e[:len(e) // 2]], .99); N['WiDetect, empty room'][f'{d}|{b}'] = (float(a[e[len(e) // 2:]].mean()), det(a))
    Z = np.load(RS + f'ours_{d}.npz'); a = Z['score'] > past(Z['shuffled'], Z['link'])
    for b in np.unique(l): k = l == b; PAST[f'{d}|{b}'] = (float(a[k & (y == 0)].mean()), float(a[k & (y == 2)].mean()) if (k & (y == 2)).sum() >= 8 else None)
H.update(N); json.dump(H, open(B + 'heldout_all.json', 'w')); num = lambda v: np.nan if v is None else float(v)
def summary(D): f, p = [num(v[0]) for v in D.values()], [num(v[1]) for v in D.values()]; return f1(np.mean(f)), f1(max(f)), f1(np.nanmean(p))
order = ['WiDetect', 'WiDetect, theory', 'WiDetect, Otsu', 'AR-Alarm'] + [n for n in H if n not in ('TWINKLE', 'WiDetect', 'WiDetect, theory', 'WiDetect, Otsu', 'AR-Alarm', 'WiDetect, empty room')] + ['WiDetect, empty room']; L = ['%s & %s & %s & %s \\\\' % ({'raw:ResNet': 'ResNet, raw amplitude'}.get(n, n.split(':')[-1]), *summary(H[n])) for n in order]
table('sup_heldout', L + ['\\midrule', 'TWINKLE & %s & %s & %s \\\\' % summary(H['TWINKLE'])]); print('TWINKLE, past windows', summary(PAST)); L = []; o = {k: 100 * np.mean([num(v[l][1]) - num(v[l][0]) for l in v if l.startswith('c_i5300')]) for k, v in H.items()}; print('margin in the two offices with a moving person', {k: round(float(v), 1) for k, v in sorted(o.items(), key=lambda x: -x[1])[:5]})
for d, n in (('c_tp', 'ESP32-S3, board %d'), ('c_asus', 'Asus AX, 20 MHz, day %d'), ('c_i5300', 'Intel 5300, office %s')):
    for i, r in enumerate(C[d]['mean']['rule']): L.append(n % ('CD'[i] if d == 'c_i5300' else i + 1) + ' & %d & %d & ' % (r['n_empty'], r['n_moving']) + ' & '.join('%s\\,/\\,%s' % (f1(x['far']), f1(x['det'])) for x in (r, C[d]['acf_theory'][i], C[d]['acf_source'][i])) + ' \\\\')
table('sup_confirm', L)
