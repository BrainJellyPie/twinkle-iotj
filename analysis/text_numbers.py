"""Single numbers that the text of the paper and the supplement quotes without a table. Prints them; "S-V" to "S-XI" name the section of the supplement.
usage: python text_numbers.py   after main_tables.py and alarm_rules.py"""
from common import *
from alarm_rules import M6, REC, stretches

T = ours(); num = lambda v: np.nan if v is None else float(v); pct = lambda v: round(100 * float(v), 1)
REF = {d: np.load(B + f'reference_{d}.npy', allow_pickle=True).item() for d in DET}
q99 = lambda v: float(np.quantile(v, .99))

# S-V: quantile of the shuffled windows from a moving person against that from the empty room, for the links with both classes
Q = [(d, l, q99(v['moving_shuffled']), q99(v['empty_shuffled'])) for d in DET for l, v in REF[d].items()]
print('S-V   quantile larger with a moving person: %d of %d links, smaller in' % (sum(a > b for *_, a, b in Q), len(Q)), [(d, l) for d, l, a, b in Q if a <= b])
# S-V: slow changes of the empty rooms, 99 % quantile of the spectrum from 0.25 to 1.5 Hz against the shuffled windows
r = {}
for d in DS: F = np.load(FE + d + '.npz'); e = F['y'] == 0; r[d] = round(q99(F['E'][e][:, :3].astype('float32')) / q99(F['S'][e][:, :3].astype('float32')), 1)
print('S-V   empty rooms against shuffled windows below 1.5 Hz', r)
print('S-V   largest false alarm rate of a receiver at a nominal rate of 10 %%: %.1f' % max(pct(recv({d: link_eval(O[d]['score'], O[d]['y'], O[d]['link'], rule(O[d]['shuffled'], O[d]['link'], .1)) for d in DET}, d, 0)) for d in DET))
# S-VI: versions with one changed component, false alarms and detection by receiver, single networks
J = json.load(open(B + 'results.json')); mean = lambda E, k, n: pct(np.nanmean([num(x[k]) if x[n] >= 8 else np.nan for x in E]))
for nm, E in (('complete, seed 0', {d: J['ours'][d]['s0']['rule'] for d in DET}), ('no whitening', J['ablation']['diag']), ('no device effects', J['ablation']['nochip'])): print('S-VI ', nm, {d: (mean(E[d], 'far', 'n_empty'), mean(E[d], 'det', 'n_moving')) for d in DET})
# S-VII: detection with a fixed threshold of zero under either noise reference, and separate windows without office B of Intel 5300
for d in ('rpi', 'rip'): print('S-VII', d, 'detection at zero, reference from a moving person %.1f, from the empty room %.1f' % tuple(pct(np.mean([(v[k] > 0).mean() for v in REF[d].values()])) for k in ('moving', 'moving_with_empty_reference')))
R = {d: {l: v for l, v in json.load(open(B + f'reference_split_{d}.json')).items() if not (d == 'i5300' and l.startswith('260'))} for d in DET}
print('S-VII separate windows without office B', {k: tuple(pct(np.mean([np.mean([x[k][a] for x in R[d].values()]) for d in DET])) for a in ('far', 'det')) for k in ('empty', 'moving')})
# S-VIII and S-XI: walks and hours of empty rooms, the four boards of RippleSign counted once
al = {d: np.ones(len(O[d]['y']), bool) for d in M6}; W = {d: sum(len(s) >= 6 for s in stretches(d, 2, al[d])) for d in M6}; H = {d: sum(len(s) for s in stretches(d, 0, al[d])) * 4 / 3600 for d in M6}
print('S-VIII walks', W, sum(W.values()), 'without overlap', sum(W.values()) - W['rip'] * 3 // 4, 'hours %.1f, without overlap %.1f' % (sum(H.values()), sum(H.values()) - H['rip'] * 3 / 4))
A = json.load(open(B + 'alarm_rules.json')); print('S-XI  fewest alarms per hour of a network that detects 99 %% of the walks: %.1f' % min(v[0] for n, _ in NETS for v in A[n].values() if v[1] >= 99))
# S-VIII: held-out offices, every second window of 4 s is used
Z = np.load(RS + 'ours_c_i5300.npz'); a = Z['score'] > np.array([rule(Z['shuffled'], Z['link'])[l] for l in Z['link']]); e = Z['y'] == 0; run, c = 0, {3: 0, 5: 0}
for i in range(len(a)):
    follows = i > 0 and e[i - 1] and Z['rec'][i] == Z['rec'][i - 1] and Z['link'][i] == Z['link'][i - 1] and abs(Z['t0'][i] - Z['t0'][i - 1] - 8) < .1
    run = (run if follows else 0) + 1 if e[i] and a[i] else 0
    for n in c: c[n] += run == n
print('S-VIII held-out offices: %.1f h of empty rooms, alarms after three and five windows' % (e.sum() * 8 / 3600), c)
# S-XI: people at rest, share of windows above the threshold
for d in ('rpi', 'bed', 'i5300', 'do3', 'rip', 'asus'):
    y, l = O[d]['y'], O[d]['link']; q = rule(O[d]['shuffled'], l); a = O[d]['score'] > np.array([q[b] for b in l]); print('S-XI  at rest', d, 'mean of the links %.1f' % pct(np.mean([a[(y == 1) & (l == b)].mean() for b in np.unique(l) if ((y == 1) & (l == b)).sum() >= 8])), 'all windows %.1f' % pct(a[y == 1].mean()))
