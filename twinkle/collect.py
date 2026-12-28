"""Scores and link rates of TWINKLE: every seed and the mean score of the three seeds, the versions with one changed component, and the held-out links.
Writes data/scores/ours_<dataset>.npz and results/results.json. usage: python collect.py"""
import json, numpy as np, torch, net
from evaluate import DS, link_metrics, shuffle_threshold
from paths import FEAT as FE, SCORES as RS, RESULTS
torch.set_num_threads(1); HELD = ['c_tp', 'c_i5300', 'c_asus']; R = {'ours': {}, 'ablation': {}, 'heldout': {}}


def pack(rows): return [dict(link=r[0], n_empty=r[1], n_moving=r[2], auroc=r[3], far=r[4], det=r[5], det1=r[6]) for r in rows]
def rule(h, link, a=.01, floor=0.): return {l: max(t, floor) for l, t in shuffle_threshold(h, link, a).items()}


M = net.load()
for d in DS + HELD:
    F = np.load(FE + d + '.npz'); y, l, n0, E, H = [F[k] for k in ('y', 'link', 'n0', 'E', 'S')]; S = [(net.score(m, E, n0), net.score(m, H, n0)) for m in M]; mean = tuple(np.mean([s[i] for s in S], 0) for i in (0, 1)); o = {}
    for nm, (s, h) in [(f's{i}', q) for i, q in enumerate(S)] + [('mean', mean)]: o[nm] = {'rule': pack(link_metrics(s, y, l, rule(h, l))), 'shuffled': pack(link_metrics(s, y, l, shuffle_threshold(h, l))), 'zero': pack(link_metrics(s, y, l, 0.))}
    R['heldout' if d in HELD else 'ours'][d] = o
    np.savez(f'{RS}ours_{d}.npz', score=mean[0], shuffled=mean[1], y=y, link=l, rec=F['rec'], t0=F['t0'], n0=n0, act=F['act'])
    if d in HELD:                                  # WiDetect on the held-out links: threshold of its theory and threshold from the main receivers
        N = list(F['stat_names']); a = F['stat'][:, N.index('acf_gain')]; n = F['rate'] * 4; o['acf_theory'] = pack(link_metrics(a - (-1 / n + 2.326 / np.sqrt(n * 50 * F['looks'])), y, l, 0.)); q = []
        for b in DS: Z = np.load(FE + b + '.npz'); q.append(Z['stat'][Z['y'] == 0][:, N.index('acf_gain')][:900])
        o['acf_source'] = pack(link_metrics(a, y, l, float(np.quantile(np.concatenate(q), .99))))
for tag, feat, kw in (('none', '_none', {}), ('diag', '_diag', {}), ('nochip', '', {}), ('nolevel', '', dict(use_level=False))):
    m = net.load(tag, (0,), **kw)[0]
    for d in DS: F = np.load(FE + d + feat + '.npz'); s, h = net.score(m, F['E'], F['n0']), net.score(m, F['S'], F['n0']); R['ablation'].setdefault(tag, {})[d] = pack(link_metrics(s, F['y'], F['link'], rule(h, F['link'])))
json.dump(R, open(RESULTS + 'results.json', 'w'), indent=0)
f = lambda E, k: np.nanmean([r[k] for r in E]) if np.isfinite([r[k] for r in E]).any() else np.nan
for d, v in list(R['ours'].items()) + list(R['heldout'].items()): print('%-8s false alarms %5.1f %%  detected %5.1f %%' % (d, 100 * f(v['mean']['rule'], 'far'), 100 * f(v['mean']['rule'], 'det')))
