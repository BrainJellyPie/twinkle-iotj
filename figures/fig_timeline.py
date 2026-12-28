"""Figure 5: fifty-two minutes in one bedroom."""
import numpy as np, matplotlib.pyplot as plt
import figstyle as S; from figstyle import *
S.setup(); D = np.load(DATA + 'timeline.npz'); H = 2.40; fig = plt.figure(figsize=(W, H)); L, R = .066, .924; t0 = D['t'].min(); X = lambda t: (t - t0) / 60; end = X(D['t'].max() + 4)
CL = {0: (SLATE, 'Empty', None), 1: (TEAL, 'Still', '....'), 3: (OCHRE, 'In bed', '////'), 2: (BRICK, 'Walking', None)}
def ax(y, h): a = fig.add_axes([L, y, R - L, h]); a.set_xlim(0, end); [s.set_visible(True) for s in a.spines.values()]; a.set_xticks([]); return a
# a raw amplitudes
a = ax(.755, .232); g = D['raw'].T.copy(); im1 = a.imshow(g, cmap=INKWASH.with_extremes(bad='white'), vmin=-.24, vmax=.24, aspect='auto', origin='lower', extent=(X(D['t_raw'][0] - 1), X(D['t_raw'][-1] + 1), 0, 52), interpolation='nearest'); a.set_yticks([]); a.set_ylabel('Subcarrier', labelpad=5)
# b Doppler against time: every window is one column, windows without a single label stay white
b = ax(.418, .318); n = int(round((D['t'].max() + 4 - t0) / 4)); M = np.full((40, n), np.nan); M[:, ((D['t'] - t0) / 4).round().astype(int)] = D['doppler'].T; im2 = b.imshow(M, cmap=PAPER.with_extremes(bad='white'), vmin=0, vmax=2.2, aspect='auto', origin='lower', extent=(0, n * 4 / 60, 0, 20), interpolation='nearest'); b.set_yticks([0, 10, 20]); b.set_yticklabels(['0', '10', '20']); b.set_ylabel('Doppler (Hz)', labelpad=0)
# c score above and below the threshold
c = ax(.273, .125); s = np.full(n, np.nan); s[((D['t'] - t0) / 4).round().astype(int)] = D['score'] - D['q']; x = (np.arange(n) + .5) * 4 / 60; hi = np.nanmax(np.abs(s)); s = np.clip(s, -9, 9)
c.bar(x, np.maximum(s, 0), 4 / 60, color=BRICK, lw=0); c.bar(x, np.minimum(s, 0), 4 / 60, color=tint(NAVY, .55), lw=0); c.axhline(0, color=INK, lw=.7); c.set_ylim(-9.6, 9.6); c.set_yticks([]); c.text(1.006, .5, '$q$', transform=c.transAxes, fontsize=9, va='center', ha='left', color=INK); c.set_ylabel('Score', labelpad=9); c.tick_params(axis='y', length=0)
# d truth
d = ax(.149, .104); y = D['y']; t = D['t']; i = 0
while i < len(y):
    j = i
    while j + 1 < len(y) and y[j + 1] == y[i] and t[j + 1] - t[j] < 30: j += 1
    u, v = X(t[i]), X(t[j] + 4); col, nm, ht = CL[int(y[i])]; d.add_patch(plt.Rectangle((u, 0), v - u, 1, fc=tint(col, .55 if nm == 'Walking' else .34), ec=tint(col, .75), hatch=ht, lw=0)); d.add_patch(plt.Rectangle((u, 0), v - u, 1, fc='none', ec='white', lw=.6)); w = {'Empty': 3.0, 'Still': 2.5, 'In bed': 3.2, 'Walking': 3.9}[nm]
    if v - u > w: d.text((u + v) / 2, .47, nm, ha='center', va='center', fontsize=8, color=INK, fontweight='medium', bbox=dict(fc=tint(col, .34), ec='none', pad=1) if ht else None)
    i = j + 1
d.set_ylim(0, 1); d.set_yticks([]); d.set_xticks(range(0, 51, 10)); d.set_xlabel('Time (min)', labelpad=1); fig.text(L - .008, .149 + .052, 'Label', ha='right', va='center', fontsize=8)
for im, (y0, h), tk, lb, tt in ((im1, (.755, .232), [-.2, 0, .2], ['−20%', '0', '20%'], ''), (im2, (.418, .318), [0, 1, 2], ['1×', '10×', '100×'], '')):
    cx = fig.add_axes([R + .008, y0, .010, h]); cb = fig.colorbar(im, cax=cx); cb.set_ticks(tk); cb.set_ticklabels(lb); cb.outline.set_linewidth(.6); cx.tick_params(length=2, pad=1.5); None
for yy, s_ in ((.930, 'a'), (.708, 'b'), (.358, 'c'), (.231, 'd')): fig.text(.004, yy, s_, fontsize=10, fontweight='bold')
S.save(fig, 'fig5_timeline')
