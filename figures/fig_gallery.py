"""Figure 3: one moving person and one empty room as seen by seven receivers."""
import numpy as np, matplotlib.pyplot as plt
import figstyle as S; from figstyle import *; from evaluate import NAMES, CHIP
S.setup(); D = np.load(DATA + 'spectra.npz'); ds = ['wall', 'do3', 'rip', 'bed', 'rpi', 'i5300', 'asus']; H = 2.44
fig = plt.figure(figsize=(W, H)); L, R, g = .078, .922, .009; w = (R - L - g * 6) / 7; rows = [(.682, .200), (.412, .253), (.142, .253)]
for j, d in enumerate(ds):
    x = L + j * (w + g); a = fig.add_axes([x, rows[0][0], w, rows[0][1]]); Z = D[d + '_dyn']; s = 2.2 * np.std(Z); t = D[d + '_dyn_t']; nb = 100; b = np.minimum((t / t.max() * nb).astype(int), nb - 1); Q = np.array([Z[b == k].mean(0) if (b == k).any() else np.full(Z.shape[1], np.nan) for k in range(nb)]); ok = np.isfinite(Q[:, 0]); Q = np.array([np.interp(np.arange(nb), np.flatnonzero(ok), Q[ok, k]) for k in range(Q.shape[1])]); s = 2.2 * Q.std()
    ima = a.imshow(Q / s, cmap=INKWASH, vmin=-1, vmax=1, aspect='auto', origin='lower', extent=(0, t.max(), -8.75, 8.75), interpolation='bilinear'); a.set_xticks([]); a.plot([t.max() - 1.12, t.max() - .12], [-7.2, -7.2], color=INK, lw=2, solid_capstyle='butt'); a.set_ylim(-8.75, 8.75); a.set_yticks([-5, 0, 5]); a.set_title(NAMES[d], fontsize=9, pad=11.5, color=INK); a.text(.5, 1.015, CHIP[d], transform=a.transAxes, ha='center', va='bottom', fontsize=8, color=GREY)
    for i, k in ((1, 'moving'), (2, 'empty')):
        b_ = fig.add_axes([x, rows[i][0], w, rows[i][1]]); M = np.log10(np.maximum(D[f'{d}_{k}_med'] / .77 if d not in ('rpi', 'i5300', 'asus') else D[f'{d}_{k}_med'] / .93, 1e-2))
        im = b_.imshow(M, cmap=PAPER, vmin=0, vmax=2.6, aspect='auto', origin='lower', extent=(-.8, .8, 0, 20), interpolation='bilinear'); b_.set_yticks([0, 10] if i == 2 else [0, 10, 20]); b_.set_xticks([-.5, 0, .5]); b_.set_xticklabels(['−0.5', '0', '0.5'] if i == 2 else [])
        if i == 1: b_.set_xticklabels([])
        for sp in b_.spines.values(): sp.set_visible(True)
        if j: b_.set_yticklabels([])
        b_.text(.05, .93, 'moving' if i == 1 else 'empty', transform=b_.transAxes, fontsize=8, va='top', color=BRICK if i == 1 else NAVY, fontweight='medium')
    for sp in a.spines.values(): sp.set_visible(True)
    if j: a.set_yticklabels([])
    a.tick_params(axis='x', pad=1)
fig.text(.034, rows[0][0] + rows[0][1] / 2, 'Offset (MHz)', rotation=90, ha='center', va='center', fontsize=8.5); fig.text(.034, (rows[2][0] + rows[1][0] + rows[1][1]) / 2, 'Doppler (Hz)', rotation=90, ha='center', va='center', fontsize=8.5); fig.text(L + w * .985, rows[0][0] + .042, '1 s', ha='right', va='bottom', fontsize=8)
fig.text((L + R) / 2, .016, 'Delay (µs)', ha='center', fontsize=8.5)
c = fig.add_axes([.930, rows[2][0], .010, rows[1][0] + rows[1][1] - rows[2][0]]); cb = fig.colorbar(im, cax=c); cb.set_ticks([0, 1, 2]); cb.set_ticklabels(['1', '10', '100']); cb.outline.set_linewidth(.6); c.tick_params(length=2, pad=1.5); fig.text(.987, (rows[2][0] + rows[1][0] + rows[1][1]) / 2, 'Multiple of receiver noise', rotation=90, ha='center', va='center', fontsize=8.5)
c = fig.add_axes([.930, rows[0][0], .010, rows[0][1]]); cb = fig.colorbar(ima, cax=c); cb.set_ticks([-2 / 2.2, 0, 2 / 2.2]); cb.set_ticklabels(['−2', '0', '2']); cb.outline.set_linewidth(.6); c.tick_params(length=2, pad=1.5); fig.text(.987, rows[0][0] + rows[0][1] / 2, 'SD', rotation=90, ha='center', va='center', fontsize=8.5)
for y, s in ((rows[0][0] + rows[0][1] + .062, 'a'), (rows[1][0] + rows[1][1] - .046, 'b'), (rows[2][0] + rows[2][1] - .046, 'c')): fig.text(.004, y, s, fontsize=10, fontweight='bold')
S.save(fig, 'fig3_gallery')
