"""Main comparison: Table III, the tables S5, S7, S9 and S13 of the supplement, the rates of the common threshold rule for Table S14, and the numbers behind Figs. 2(d), 4 and 6 (results/figdata/summary.json).
usage: python main_tables.py   after collect.py, absolute.py, synth_nets.py and reference.py"""
from common import *
from scipy.stats import wilcoxon
J = json.load(open(B + 'results.json')); T = ours()
G = [('Threshold from the other receivers', [('acf_gain', 'source', 'WiDetect', 'stat')]), ('Threshold from noise theory', [('acf_gain', 'theory', 'WiDetect, theory', 'stat')]),
     ('Threshold from the unlabeled test windows', [('acf_gain', 'otsu', 'WiDetect, Otsu', 'stat'), ('var_gain', 'follow', 'AR-Alarm', 'stat')]),
     ('Networks trained on the other receivers', [(k, 'source', n, 'net') for k, n in (('MLP', 'MLP'), ('LeNet', 'LeNet'), ('ResNet', 'ResNet'), ('raw_ResNet', 'ResNet, raw amplitude'), ('GRU', 'GRU'), ('BiLSTM', 'BiLSTM'), ('CNN+GRU', 'CNN+GRU'), ('TCN', 'TCN'), ('ViT', 'ViT'))]),
     ('Domain generalization on ResNet', [('dg_' + n, 'source', n, 'dg') for n in ('DANN', 'CORAL', 'MixStyle')]), ('Adaptation of ResNet to unlabeled test windows', [('tta_' + n, 'source', n, 'tta') for n in ('AdaBN', 'TENT', 'T3A')]),
     ('Calibrated in the empty test room', [('ocsvm_cal', 'own', 'SVM$^{c}$', 'cal'), ('acf_gain', 'own', 'WiDetect$^{c}$', 'cal'), ('acf_gain', 'quiet', 'WiDetect, quiet period$^{c}$', 'cal'), ('ours', 'own', 'TWINKLE$^{c}$', 'cal')])]
sg = lambda v: ('$-$%.1f' % -v) if v < -.05 else '%.1f' % abs(v)


def get(k, t):
    if t == 'own': return own_room(k)
    if t == 'quiet': return quiet(k)
    if t in ('otsu', 'follow'): return unlabeled(k, t), T
    return method(k, t), T


ALL = {}; L = []
for title, rows in G:
    L.append('\\multicolumn{6}{@{}l}{\\textit{%s}} \\\\' % title)
    for k, t, n, fam in rows:
        D, me = get(k, t); r = paired(me, D); ALL[k, t] = (n, fam, D, me, r); L.append('\\quad %s & %s & %s & %s & %s & %s [%s, %s] \\\\' % (n, f1(avg(D, 0)), f1(avg(D, 1)), f1(avg(D, 2)), sg(weakest(D)[0]), sg(r['rgain']), sg(r['receiver'][0]), sg(r['receiver'][1])))
SN = json.load(open(B + 'synth_nets_LeNet.json'))['LeNet']; NN_ = lambda v: np.nan if v is None else float(v); SD = {d: {str(x[0]): (NN_(x[4]), NN_(x[5]), NN_(x[3])) for x in SN[d]['rule']} for d in DS}; r = paired(T, SD); L += ['\\multicolumn{6}{@{}l}{\\textit{Trained on the synthetic rooms, threshold rule}} \\\\', '\\quad LeNet & %s & %s & %s & %s & %s [%s, %s] \\\\' % (f1(avg(SD, 0)), f1(avg(SD, 1)), f1(avg(SD, 2)), sg(weakest(SD)[0]), sg(r['rgain']), sg(r['receiver'][0]), sg(r['receiver'][1]))]
L += ['\\midrule', 'TWINKLE & %s & %s & %s & %s & \\\\' % (f1(avg(T, 0)), f1(avg(T, 1)), f1(avg(T, 2)), sg(weakest(T)[0]))]; PV = {d: {b: v[:2] + (T[d][b][2],) for b, v in link_eval(z['score'] - past(z['shuffled'], z['link']), z['y'], z['link'], dict.fromkeys(np.unique(z['link']), 0.)).items()} for d, z in O.items()}
L.append('TWINKLE, past windows & %s & %s & %s & %s & \\\\' % (f1(avg(PV, 0)), f1(avg(PV, 1)), f1(avg(PV, 2)), sg(weakest(PV)[0]))); table('main_rows', L)
# signed-rank tests over links with Holm correction, all comparisons
P = {}
for q, v in ALL.items():
    if q == ('ours', 'own'): continue
    x = v[4]['diff']; P[q] = float(wilcoxon(x).pvalue)
o = sorted(P, key=P.get); c = 0; HO = {}
for i, q in enumerate(o): c = max(c, min(1, P[q] * (len(o) - i))); HO[q] = c
print(len(P), 'comparisons'); strip = lambda n: n.replace('$^{c}$', ', empty room' if 'quiet' not in n else '')
S = []
for q in ALL:
    if q == ('ours', 'own'): continue
    n, fam, D, me, r = ALL[q]; x = r['diff']; S.append('%s & %s & %s & %s & %s [%s, %s] & %d/%d & %s \\\\' % (strip(n), f1(avg(D, 0)), f1(avg(D, 1)), f1(avg(D, 2)), sg(r['gain']), sg(r['link'][0]), sg(r['link'][1]), (x > 1e-9).sum(), (x < -1e-9).sum(), '$<$0.001' if HO[q] < .001 else '%.3f' % HO[q]))
nets = [q for q in ALL if ALL[q][1] in ('net', 'dg', 'tta')]; M = {d: {l: tuple(float(np.mean([ALL[q][2][d][l][i] for q in nets])) for i in range(3)) for l in T[d]} for d in DS}; r = paired(T, M); x = r['diff']; pm = wilcoxon(x).pvalue
S += ['\\midrule', 'Mean of the 15 networks & %s & %s & %s & %s [%s, %s] & %d/%d & $<$0.001$^{a}$ \\\\' % (f1(avg(M, 0)), f1(avg(M, 1)), f1(avg(M, 2)), sg(r['gain']), sg(r['link'][0]), sg(r['link'][1]), (x > 1e-9).sum(), (x < -1e-9).sum())]; print('mean of networks', len(nets), 'p', pm); table('sup_tests', S)
# per receiver
cell = lambda D, d: '%s\\,/\\,%s' % (f1(recv(D, d, 0)), f1(recv(D, d, 1))); R = [strip(v[0]) + ' & ' + ' & '.join(cell(v[2], d) for d in DS) + ' \\\\' for v in ALL.values()] + ['\\midrule', 'TWINKLE & ' + ' & '.join(cell(T, d) for d in DS) + ' \\\\']; table('sup_receivers', R)
# the same threshold rule on the other methods
O_ = {}
for q, (n, fam, D, me, r) in ALL.items():
    if q[1] != 'source' or q[0] not in [z[0] for z in nets] + ['acf_gain']: continue
    E, W = method(q[0], 'rule0'), own_all(q[0]); O_[strip(n)] = dict(family=fam, source_far=100 * avg(D, 0), source_det=100 * avg(D, 1), rule_far=100 * avg(E, 0), rule_det=100 * avg(E, 1), own_far=100 * avg(W, 0), own_det=100 * avg(W, 1))
W = own_room('ours')[0]; O_['TWINKLE'] = dict(rule_far=100 * avg(T, 0), rule_det=100 * avg(T, 1), own_far=100 * avg(W, 0), own_det=100 * avg(W, 1))
# components
NN = lambda v: np.nan if v is None else float(v)
lk = lambda E: {d: {r['link']: (NN(r['far']) if r['n_empty'] >= 8 else np.nan, NN(r['det']) if r['n_moving'] >= 8 else np.nan, NN(r['auroc'])) for r in E[d]} for d in DS}
la = lambda E: {d: {str(r[0]): (NN(r[4]), NN(r[5]), NN(r[3])) for r in E[d]} for d in DS}
aj = json.load(open(B + 'absolute.json'))
en = {}
for d in DS:
    F = np.load(FE + d + '.npz'); t = np.abs(np.arange(-16, 16) * .05) <= .301; e = lambda E: np.log(np.asarray(E, 'float32')[:, 1:20][:, :, t].mean((1, 2))); en[d] = link_eval(e(F['E']), F['y'], F['link'], rule(e(F['S']), F['link'], .01, -1e9))
sp = method('spec', 'rule'); CD = [('Complete method', T, 'o'), ('Noise in the spectrum only', ours('zero'), 'q'), ('Noise in the threshold only', la({d: v['rule'] for d, v in aj.items()}), 'q'), ('Noise unused', la({d: v['zero'] for d, v in aj.items()}), 'q'), ('One noise level for all subcarriers', lk(J['ablation']['none']), 's'), ('No whitening', lk(J['ablation']['diag']), 's'), ('No absolute strength', lk(J['ablation']['nolevel']), 's'), ('No lower bound', ours('surrogate'), 's'), ('No network', en, 't'), ('No device effects', lk(J['ablation']['nochip']), 't'), ('Real training rooms', sp, 't')]
C = []; X = []
for n, D, kd in CD:
    w = None if kd == 'o' else paired(T, D); v = tuple(100 * avg(D, i) for i in range(3)); C.append((n, *v, kd)); X.append('%s & %.1f & %.1f & %.1f & %s \\\\' % (n, *v, '' if w is None else '%s [%s, %s]' % (sg(w['rgain']), sg(w['receiver'][0]), sg(w['receiver'][1]))) + ('\n\\midrule' if kd == 'o' else ''))
SY = json.load(open(B + 'synth_nets_LeNet.json')); Y = []
for k, v in SY.items():
    for t, nt in (('zero', ''), ('rule', ' and rule')): D = la(v[t] if t in v else {d: v[d][t] for d in DS}); w = paired(T, D); Y.append('%s, synthetic rooms%s & %.1f & %.1f & %.1f & %s [%s, %s] \\\\' % (k, nt, *(100 * avg(D, i) for i in range(3)), sg(w['rgain']), sg(w['receiver'][0]), sg(w['receiver'][1])))
table('sup_synth', Y); table('sup_components', X)
# reference learned in one state
RF = dict(empty={}, moving={}, empty_det={}, moving_det={}, level={})
for d in DET:
    a = []
    for v in np.load(B + f'reference_{d}.npy', allow_pickle=True).item().values(): q, qe = max(np.quantile(v['moving_shuffled'], .99), 0), max(np.quantile(v['empty_shuffled'], .99), 0); a.append(((v['empty_with_moving_reference'] > q).mean(), (v['moving'] > q).mean(), (v['empty'] > qe).mean(), (v['moving_with_empty_reference'] > qe).mean(), np.median(v['empty_level']), np.median(v['moving_level'])))
    a = 100 * np.array(a, float).mean(0); RF['moving'][d], RF['moving_det'][d], RF['empty'][d], RF['empty_det'][d], RF['level'][d] = a[0], a[1], a[2], a[3], [a[4], a[5]]
m_ = lambda k: np.mean([RF[k][d] for d in DET])
U = ['%s & %.1f & %.1f & %.1f\\,/\\,%.1f & %.1f\\,/\\,%.1f \\\\' % (NAMES[d], *RF['level'][d], RF['empty'][d], RF['empty_det'][d], RF['moving'][d], RF['moving_det'][d]) for d in DET] + ['\\midrule', 'Mean & & & %.1f\\,/\\,%.1f & %.1f\\,/\\,%.1f \\\\' % (m_('empty'), m_('empty_det'), m_('moving'), m_('moving_det'))]; table('sup_reference', U)
ROWSD = {f'{k}|{t}': {d: [dict(link=l, far=v[0], det=v[1], auroc=v[2]) for l, v in ALL[k, t][2][d].items()] for d in DS} for k, t in ALL}; ROWSD['ours|rule'] = {d: [dict(link=l, far=v[0], det=v[1], auroc=v[2]) for l, v in T[d].items()] for d in DS}
json.dump(dict(methods=ROWSD, reference=RF, rule_on_others=O_, ours=dict(far=100 * avg(T, 0), det=100 * avg(T, 1)), components=[dict(name=c[0], far=c[1], det=c[2], auroc=c[3], kind=c[4]) for c in C], det_floor=80), open(FIGDATA + 'summary.json', 'w'))
