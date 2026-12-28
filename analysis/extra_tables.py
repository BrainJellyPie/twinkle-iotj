"""Further tables of the supplement: threshold variants (S6), separate reference and test windows (S8), links (S10), groups of receivers (S11), initializations (S12), all windows processed (S16), added motion (S17 to S19), and packet rates (S22).
usage: python extra_tables.py   after main_tables.py, limits.py, alarm_rules.py, all_eval.py, reference_split.py and rate.py"""
from common import *
T = ours(); fd = lambda a, b: '%.1f\\,/\\,%.1f' % (a, b)
DN = {n: method(k, 'source') for n, k in NETS}; DN = {'WiDetect': method('acf_gain', 'source'), 'WiDetect, theory': method('acf_gain', 'theory'), 'WiDetect, Otsu': unlabeled('acf_gain', 'otsu'), 'AR-Alarm': unlabeled('var_gain', 'follow'), **DN}
# threshold variants
def variant(mode):
    D = {}
    for d in DS:
        z = O[d]; y, l, s = z['y'], z['link'], z['score']; D[d] = {}
        for b in np.unique(l):
            k = np.flatnonzero(l == b); h = z['shuffled'][k]; e, p = y[k] == 0, y[k] == 2
            if mode == 'past': Q = [past(h, np.zeros(len(k)))]
            else: Q = [np.full(len(k), max(np.quantile(h[i:i + mode], .99), 0)) for i in np.unique(np.linspace(0, max(len(k) - mode, 0), 20).astype(int))]
            D[d][str(b)] = tuple(float(np.mean([(s[k][m] > q[m]).mean() for q in Q])) if m.sum() >= 8 else np.nan for m in (e, p)) + (T[d][str(b)][2],)
    return D
V = [('Shuffled windows of the past only', variant('past')), ('25 consecutive shuffled windows', variant(25)), ('100 consecutive shuffled windows', variant(100))]
J = json.load(open(B + 'results.json')); lk = lambda E: {str(r['link']): (np.nan if r['far'] is None else r['far'], np.nan if r['det'] is None else r['det'], np.nan if r['auroc'] is None else r['auroc']) for r in E}
V2 = [(f'Network {i + 1} of 3 alone', {d: lk(J['ours'][d][f's{i}']['rule']) for d in DS}) for i in range(3)]
rows = lambda L: '\n'.join('%s & %s & %s & %s \\\\' % (n, *(f1(avg(D, i)) for i in range(3))) for n, D in L); table('sup_variants', [rows(V), '\\midrule', rows(V2)])
# receivers used for the choice of the settings against the others, and averages that include Intel AX
S3, R4 = ['wall', 'do3', 'rip'], ['bed', 'rpi', 'i5300', 'asus']; g = lambda D, ds: '%s\\,/\\,%s' % (f1(avg(D, 0, ds)), f1(avg(D, 1, ds))); Y = ['%s & %s & %s & %s \\\\' % (n, g(D, S3), g(D, R4), g(D, DS)) for n, D in DN.items()] + ['\\midrule', 'TWINKLE & %s & %s & %s \\\\' % (g(T, S3), g(T, R4), g(T, DS))]
table('sup_groups', Y); mg = lambda D, ds: 100 * (avg(D, 1, ds) - avg(D, 0, ds))
for nm, ds in (('settings', S3), ('other', R4), ('all eight', DS), ('seven', DET)): o = sorted(((mg(D, ds), n) for n, D in DN.items()), reverse=True); print(nm, 'TWINKLE %.1f' % mg(T, ds), 'next', [(n, round(v, 1)) for v, n in o[:3]])
for out in DET: ds = [d for d in DET if d != out]; o = sorted(((mg(D, ds), n) for n, D in DN.items()), reverse=True); print('without', out, 'TWINKLE %.1f' % mg(T, ds), 'next', o[0][1], round(o[0][0], 1), 'better in both', [n for n, D in DN.items() if avg(D, 0, ds) <= avg(T, 0, ds) and avg(D, 1, ds) >= avg(T, 1, ds)])
# single initializations
Z = []
for n, k in NETS:
    m = min(len(files(d, k)) for d in DET)
    if m < 2: continue
    r = []
    for i in range(m):
        D = {}
        for d in DS:
            F = files(d, k); z = np.load(F[min(i, len(F) - 1)]); q = float(np.quantile(z['source_empty'], .99)); D[d] = link_eval(z['score'], z['y'], z['link'], {b: q for b in np.unique(z['link'])})
        r.append((100 * avg(D, 0), 100 * avg(D, 1)))
    Z.append('%s & ' % n + ' & '.join('%.1f\\,/\\,%.1f' % v for v in r) + ' \\\\')
Z += ['\\midrule', 'TWINKLE & ' + ' & '.join('%.1f\\,/\\,%.1f' % (100 * avg(D, 0), 100 * avg(D, 1)) for n, D in V2) + ' \\\\']; table('sup_init', Z)
# noise reference and test on separate windows
R = {d: json.load(open(B + f'reference_split_{d}.json')) for d in DET}; M = np.array([[[100 * np.mean([x[k][r] for x in R[d].values()]) for r in ('far', 'det')] for k in ('empty', 'moving', 'moving25')] for d in DET])
table('sup_split', [n + ' & ' + ' & '.join(fd(*x) for x in v) + ' \\\\' for n, v in zip([NAMES[d] for d in DET], M)] + ['\\midrule', 'Mean & ' + ' & '.join(fd(*x) for x in M.mean(0)) + ' \\\\'])
# every link
LN = {'LOS_BQ': 'line of sight, biquad', 'LOS_PIFA': 'line of sight, PIFA', 'NLOS_BQ': 'through wall, biquad', 'NLOS_PIFA': 'through wall, PIFA', 'd1': 'day 1', 'd2': 'day 2', 'd3': 'day 3', **{f'router_B{i}': f'router, board {i}' for i in range(1, 5)}, **{f'refap_B{i}': f'access point, board {i}' for i in range(1, 5)}, 'R1': 'room 1', 'R2': 'room 2', 'R3': 'room 3', 'flat': 'apartment', '20MHz': '20 MHz, set 1', '20MHz_b': '20 MHz, set 2', '128a-54': 'office A', '260-4': 'office B, receiver 1', '260-6': 'office B, receiver 2', '260-8': 'office B, receiver 3', 'office': 'office'}; L = []
for d in DS:
    for i, r in enumerate(J['ours'][d]['mean']['rule']): L.append('%s & %s & %d & %d & %s & %s & %s \\\\' % (NAMES[d] if i == 0 else '', LN[r['link']], r['n_empty'], r['n_moving'], f1(r['far']), f1(r['det']), f1(r['auroc'])))
table('sup_links', L)
# every window processed
A, AL = json.load(open(B + 'all_windows.json')), json.load(open(B + 'alarm_rules.json')); MAIN = {'WiDetect, Otsu': DN['WiDetect, Otsu'], 'AR-Alarm': DN['AR-Alarm'], 'TWINKLE': T, 'TWINKLE, past windows': variant('past')}; L = []
for n, D in MAIN.items():
    if n == 'TWINKLE': L.append('\\midrule')
    L.append(' & '.join([n, fd(100 * avg(D, 0), 100 * avg(D, 1)), fd(A[n]['far'], A[n]['det']), fd(*AL[n]['3'][:2]), fd(*A[n]['alarms']['3'][:2])]) + ' \\\\')
table('sup_all', L)
# added motion of known depth
Z = json.load(open(B + 'limits.json')); K = [('ours', 'TWINKLE'), ('acf', 'WiDetect'), ('ResNet', 'ResNet'), ('CNN+GRU', 'CNN+GRU'), ('BiLSTM', 'BiLSTM')]
for t, x in (('sup_inject', 'simulated'), ('sup_real', 'real')): table(t, ['%g & ' % round(p, 2) + ' & '.join('%.1f' % (100 * np.mean([r[i] for r in Z[x][k]])) for k, _ in K) + ' \\\\' for i, p in enumerate(Z['depth_percent'])])
table('sup_depth90', [n + ' & ' + ' & '.join('$>$25' if Z['depth_at_90'][d][k] is None else '%.1f' % Z['depth_at_90'][d][k] for d in DET) + ' \\\\' for k, n in K])
# lower packet rates
P = {d: json.load(open(B + f'rate_{d}.json')) for d in DET}; RT = ['100', '50', '33', '25']; m = lambda r, f: 100 * float(np.mean([np.nanmean([np.nan if f(v) is None else f(v) for v in P[d][r].values()]) for d in DET]))
table('sup_packets', ['TWINKLE (FAR\\,/\\,Det.) & ' + ' & '.join(fd(m(r, lambda v: v['far']), m(r, lambda v: v['det'])) for r in RT) + ' \\\\', '\\midrule', '\\multicolumn{5}{@{}l}{\\textit{Det. at a FAR of 5\\%}} \\\\'] + ['\\quad ' + n + ' & ' + ' & '.join('%.1f' % m(r, lambda v: v['at5'][k]) for r in RT) + ' \\\\' for k, n in (('ours', 'TWINKLE'), ('acf', 'WiDetect'), ('LeNet', 'LeNet'), ('ResNet', 'ResNet'), ('CNN+GRU', 'CNN+GRU'), ('BiLSTM', 'BiLSTM'), ('ViT', 'ViT'))])
