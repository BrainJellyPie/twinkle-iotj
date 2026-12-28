"""Figure 6: scores and thresholds on every receiver, the same threshold rule on other detectors, and what each part of the method contributes."""
import json, os, numpy as np, matplotlib.pyplot as plt, matplotlib.patheffects as pe
from scipy.stats import gaussian_kde
import figstyle as S; from figstyle import *; from evaluate import NAMES, DS
DS = [d for d in DS if d != 'intel']; S.setup(); J = json.load(open(DATA + 'summary.json')); H = 2.46; fig = plt.figure(figsize=(W, H)); bot, top = .150, .985
# a ridges: shuffled packets, real empty room, person moving
a = fig.add_axes([.096, bot, .240, top - bot]); x = np.linspace(-13, 15, 600); squash = lambda s: np.clip(s, -12.5, 14.5)
for i, d in enumerate(DS):
    Z = np.load(SCORES + f'ours_{d}.npz'); b = len(DS) - 1 - i; q = [max(np.quantile(Z['shuffled'][Z['link'] == l], .99), 0) for l in np.unique(Z['link'])]
    for nm, v, c, z in (('shuffled', Z['shuffled'], SLATE, 1), ('empty', Z['score'][Z['y'] == 0], NAVY, 2), ('moving', Z['score'][Z['y'] == 2], BRICK, 3)):
        if len(v) < 8 or (d == 'intel' and nm == 'moving'): continue
        y = gaussian_kde(squash(v), .22)(x); y = y / y.max() * 1.32; zz = 10 * i + z
        if nm == 'shuffled': a.fill_between(x, b, b + y, color=tint(SLATE, .35), lw=0, zorder=zz)
        else: a.fill_between(x, b, b + y, color=c, alpha=.55, lw=0, zorder=zz); a.plot(x, b + y, color='white', lw=1.3, zorder=zz + .1); a.plot(x, b + y, color=c, lw=.8, zorder=zz + .2)
    a.plot([x[0], x[-1]], [b, b], color='#C9CFD6', lw=.5, zorder=10 * i); a.plot([np.median(q)] * 2, [b, b + 1.02], color=INK, lw=1, zorder=10 * i + 8, solid_capstyle='butt'); a.text(x[0] - .4, b + .24, NAMES[d], ha='right', va='center', fontsize=8, color=INK, zorder=200)
a.set_xlim(x[0], x[-1]); a.set_ylim(-.04, 7.40); a.set_yticks([]); a.spines['left'].set_visible(False);  a.set_xticks([-10, 0, 10])
[a.text(u, -.098, w, transform=a.transAxes, color=c, fontsize=8.5, fontweight='medium' if c != INK else 'normal', ha='left', va='top') for u, w, c in ((-.075, 'Score', INK), (.155, 'empty', NAVY), (.395, 'shuffled', '#8A939E'), (.725, 'moving', BRICK))]
# b the threshold of the other receivers against the threshold rule of the method, on the other detectors
b = fig.add_axes([.396, bot, .222, .965 - bot]); LX = np.log10; x0, x1 = LX(.17), LX(45)
gx, gy = np.meshgrid(np.linspace(x0, x1, 240), np.linspace(48, 101, 200)); im = np.exp(-(((gx - LX(1.2)) / .55) ** 2 + ((gy - 101) / 18) ** 2)); b.imshow(im, extent=(x0, x1, 48, 101), origin='lower', aspect='auto', cmap=LinearSegmentedColormap.from_list('m', ['#FFFFFF', '#FBEFD6']), zorder=0)
FAM = dict(net=(NAVY, 's', 4.6), dg=(TEAL, '^', 5.2), tta=(OCHRE, 'D', 4.4), stat=(SLATE, 'o', 5.2))
for k, v in J['rule_on_others'].items():
    if k == 'TWINKLE': continue
    c, m, ms = FAM[v['family']]; f0, d0, f1, d1 = v['source_far'], v['source_det'], v['rule_far'], v['rule_det']; p, q = (LX(f0), d0), (LX(max(f1, .19)), d1)
    b.annotate('', q, p, arrowprops=dict(arrowstyle='-|>,head_length=.32,head_width=.16', lw=.75, color=tint(c, .62), shrinkA=2.2, shrinkB=2.6), zorder=3)
    b.plot(*p, m, ms=ms, mfc='white', mec=c, mew=.8, zorder=4); b.plot(*q, m, ms=ms, mfc=tint(c, .6), mec=c, mew=.8, zorder=5)
o = J['ours']; b.plot(LX(o['far']), o['det'], '*', ms=16, mfc=BRICK, mec='white', mew=.9, zorder=9); halo = [pe.withStroke(linewidth=2, foreground='white', alpha=.85)]
b.text(LX(o['far']) - .13, o['det'] + 1.1, 'TWINKLE', color=BRICK, fontsize=8, fontweight='bold', ha='right', va='center', path_effects=halo, zorder=10); w = J['rule_on_others']['WiDetect']; b.text(LX(w['rule_far']) + .04, w['rule_det'] + 4.4, 'WiDetect', color=GREY, fontsize=8, ha='center', va='center', path_effects=halo, zorder=10)
b.set_xlim(x0, x1); b.set_ylim(48, 101); b.set_xticks(LX([.2, 1, 5, 25])); b.set_xticklabels(['0.2', '1', '5', '25']); b.set_yticks([50, 60, 70, 80, 90, 100]); b.set_xlabel('False alarms (%)', labelpad=2); b.set_ylabel('Detected (%)', labelpad=0)
for y_, mf, tx in ((55.6, 'white', 'from other receivers'), (51.3, tint(NAVY, .6), 'rule of TWINKLE')): b.plot(LX(.62), y_, 's', ms=4.6, mfc=mf, mec=NAVY, mew=.8, zorder=6); b.text(LX(.78), y_, tx, fontsize=8, va='center', color=INK, zorder=6)
# c parts of the method
SHORT = {'Noise in the spectrum only': 'Noise in spectrum only', 'Noise in the threshold only': 'Noise in threshold only'}
AB = [(SHORT.get(r['name'], r['name']), r['far'], r['det'], dict(o=BRICK, s=TEAL, t=NAVY, q=PLUM)[r['kind']]) for r in J['components'] if not r['name'].startswith('One noise')]; XN = .834; f = fig.add_axes([XN, bot, .070, .985 - bot]); g = fig.add_axes([XN + .092, bot, .062, .985 - bot]); full = AB[0]
for ax, k, tr in ((f, 1, np.log10), (g, 2, lambda v: v)):
    ax.axvline(tr(full[k]), color=tint(BRICK, .5), lw=.9, zorder=1)
    for i, r in enumerate(AB): v = tr(r[k]); c = r[3]; ax.plot([tr(full[k]), v], [i, i], color=tint(c, .45), lw=2.6, zorder=2, solid_capstyle='butt'); ax.plot(v, i, '*' if i == 0 else 'o', ms=11 if i == 0 else 6, mfc=c if i == 0 else tint(c, .6), mec='white' if i == 0 else c, mew=.8, zorder=5, clip_on=False)
    ax.set_ylim(len(AB) - .5, -.55); ax.set_yticks([])
f.set_yticks(range(len(AB))); f.set_yticklabels([r[0] for r in AB], fontsize=8); f.tick_params(axis='y', length=0); [t.set_color({TEAL: DTEAL}.get(r[3], r[3])) for t, r in zip(f.get_yticklabels(), AB)]; f.get_yticklabels()[0].set_fontweight('bold')
f.set_xlim(np.log10(1.1), np.log10(26)); f.set_xticks(np.log10([2, 5, 20])); f.set_xticklabels(['2', '5', '20']); f.set_xlabel('False alarms', labelpad=2, fontsize=8); lo = J['det_floor']; g.set_xlim(lo, 101); g.set_xticks([lo, 100]); g.set_xticklabels(['%d' % lo, '100']); g.set_xlabel('Detected', labelpad=2, fontsize=8); g.spines['left'].set_visible(False)
for x_, s_ in ((.004, 'a'), (.346, 'b'), (.632, 'c')): fig.text(x_, .935, s_, fontsize=10, fontweight='bold')
S.save(fig, 'fig6_parts')
