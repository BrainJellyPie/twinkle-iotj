"""Figure 2: noise of eight receivers, in the empty room and while a person walks, and the false alarms that follow from either reference."""
import json, os, numpy as np, matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import figstyle as S; from figstyle import *; from evaluate import NAMES, CHIP, DS
S.setup(); D = np.load(DATA + 'spectra.npz'); H = 1.92; fig = plt.figure(figsize=(W, H))
C = RC; bot, top = .200, .905
# a ridge of noise levels
a = fig.add_axes([.124, bot, .136, .985 - bot]); x = np.linspace(-2.45, -.3, 300)
for i, d in enumerate(DS):
    v = np.log10(np.maximum(D[d + '_n0'], 1e-4)); v = v + np.random.default_rng(0).normal(0, .012, len(v)); y = gaussian_kde(v, .25)(x); y = y / y.max() * 1.55; b = len(DS) - 1 - i
    g = a.imshow(np.linspace(0, 1, 100)[:, None] @ np.ones((1, 2)), extent=(x[0], x[-1], b, b + 1.6), origin='lower', aspect='auto', cmap=LinearSegmentedColormap.from_list('q', [tint(C[d], .25), tint(C[d], .95)]), zorder=3 * i + 1); p = a.fill_between(x, b, b + y, color='none', zorder=3 * i + 1); g.set_clip_path(p.get_paths()[0], transform=a.transData); a.plot(x, b + y, color='white', lw=1.6, zorder=3 * i + 2); a.plot(x, b + y, color=C[d], lw=.8, zorder=3 * i + 2.2); a.plot([x[0] - .40, x[0] - .10], [b + .30] * 2, color=C[d], ls=RL[d], lw=1.4, clip_on=False, zorder=60); a.plot(x[0] - .25, b + .30, RM[d] or 'None', ms=3.6, mfc='white', mec=C[d], mew=.9, clip_on=False, zorder=61); a.text(x[0] - .46, b + .28, NAMES[d], ha='right', va='center', fontsize=8, color=INK, zorder=60)
    Z = np.load(SCORES + f'ours_{d}.npz'); m = np.log10(np.maximum(Z['n0'][Z['y'] == 2], 1e-4)); m = m + np.random.default_rng(0).normal(0, .012, len(m)); ym = gaussian_kde(m, .3)(x); ym = ym / ym.max() * 1.25; a.plot(x, b + ym, color='white', lw=2.0, zorder=3 * i + 2.4); a.plot(x, b + ym, color=INK, lw=.8, ls=(0, (2.2, 1)), zorder=3 * i + 2.5)
a.set_xlim(x[0], x[-1]); a.set_ylim(-.05, 8.65); a.set_yticks([]); a.spines['left'].set_visible(False); a.set_xticks([-2, -1]); a.set_xticklabels(['1', '10']); a.set_xticks(np.log10(np.r_[.004:.01:.001, .02:.1:.01, .2:.5:.1]), minor=True); a.tick_params(axis='x', which='minor', length=1.6, width=.5); a.set_xlabel('Noise level (%)')
# b noise correlation
x0, y0, s, gx, gy = .294, bot - .035, .0745, .0085, .115; sh = s * W / H; row = [top - sh + .0, bot - .0]
for i, d in enumerate(DS):
    r, c = divmod(i, 4); y = (top - sh) if r == 0 else top - 2 * sh - .082; b_ = fig.add_axes([x0 + c * (s + gx), y, s, sh]); R = D[d + '_R']; im = b_.imshow(R, cmap=INKWASH, vmin=-1, vmax=1, interpolation='nearest'); b_.set_xticks([]); b_.set_yticks([]); [q.set_visible(True) for q in b_.spines.values()]; b_.set_title(NAMES[d], fontsize=8, pad=2, color=INK)
xb = x0; wb = 4 * s + 3 * gx; cx = fig.add_axes([xb + wb * .56, .118, wb * .34, .036]); cb = fig.colorbar(im, cax=cx, orientation='horizontal'); cb.set_ticks([]); cb.outline.set_linewidth(.5); fig.text(xb + wb * .55, .134, '−1', ha='right', va='center', fontsize=8); fig.text(xb + wb * .91, .134, '+1', ha='left', va='center', fontsize=8); fig.text(xb, .134, 'Noise correlation', ha='left', va='center', fontsize=8.5)
# c Q-Q of the normalized spectrum
a = fig.add_axes([.672, bot, .110, .965 - bot]); a.plot([.03, 30], [.03, 30], color=SLATE, lw=.8, zorder=1)
for i, d in enumerate(DS):
    u, v = D[d + '_ccdf_s'], D[d + '_ccdf']; a.plot(u, v, color=C[d], ls=RL[d], lw=1.3, zorder=3)
    if RM[d]: k = [int(np.argmin(np.abs(np.log(np.maximum(u, 1e-6) / z)))) for z in np.array([.12, .9, 5.]) * (1 + .22 * (i - 5))]; a.plot(u[k], v[k], RM[d], ms=3.4, mfc='white', mec=C[d], mew=.9, zorder=4)
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(.05, 12); a.set_ylim(.05, 12); a.set_xticks([.1, 1, 10]); a.set_yticks([.1, 1, 10]); a.set_xticklabels(['0.1', '1', '10']); a.set_yticklabels(['0.1', '1', '10']); a.minorticks_off(); a.set_xlabel('Shuffled'); a.set_ylabel('Real empty room', labelpad=0)
# d false alarms with a reference learned in the empty room or while a person walks
a = fig.add_axes([.900, bot, .092, .985 - bot]); J = json.load(open(DATA + 'summary.json'))['reference']; D7 = [d for d in DS if d != 'intel']; tr = lambda v: np.log10(np.maximum(v, .1))
for i, d in enumerate(D7):
    e, m = tr(J['empty'][d]), tr(J['moving'][d]); a.plot([e, m], [i, i], color='#D5DAE0', lw=4.2, solid_capstyle='round', zorder=1); a.plot(e, i, 's', ms=4.6, mfc=tint(NAVY, .55), mec=NAVY, mew=.8, zorder=3, clip_on=False); a.plot(m, i, 'o', ms=5.0, mfc=tint(BRICK, .75), mec=BRICK, mew=.8, zorder=4, clip_on=False)
a.set_ylim(len(D7) - .4, -1.98); a.spines['left'].set_bounds(len(D7) - .4, -.45); a.set_yticks(range(len(D7))); a.set_yticklabels([NAMES[d] for d in D7], fontsize=8); a.tick_params(axis='y', length=0); a.set_xlim(-1.08, 1.3); a.set_xticks([-1, 0, 1]); a.set_xticklabels(['≤0.1', '1', '10']); a.set_xlabel('False alarms (%)', labelpad=2); a.xaxis.set_label_coords(.30, -.135)
for y_, m_, c, t in ((-1.66, 's', NAVY, 'empty room'), (-.95, 'o', BRICK, 'person moving')): a.plot(-2.16, y_, m_, ms=4.8, mfc=tint(c, .6), mec=c, mew=.8, clip_on=False); a.text(-1.84, y_, t, fontsize=8, va='center', color=INK)
for x, s in ((.004, 'a'), (.274, 'b'), (.628, 'c'), (.792, 'd')): fig.text(x, .921, s, fontsize=10, fontweight='bold')
S.save(fig, 'fig2_null')
