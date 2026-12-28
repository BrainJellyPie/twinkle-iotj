"""Figure 1: the method. Every thumbnail is drawn from the simulator; no recording and no result appears here."""
import numpy as np, matplotlib.pyplot as plt, matplotlib.patches as mp, matplotlib.path as mpath, matplotlib.patheffects as pe
from matplotlib.transforms import Affine2D
import figstyle as S, sim, spec
from figstyle import *
S.setup(); H_ = 2.46
fig = plt.figure(figsize=(W, H_)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H_); ax.axis('off')
halo = [pe.withStroke(linewidth=2.6, foreground='white')]


# ---------- helpers
def txt(x, y, s, c=INK, z=8, w='normal', ha='center', va='center', h=False, **k): return ax.text(x, y, s, color=c, fontsize=z, fontweight=w, ha=ha, va=va, zorder=30, path_effects=halo if h else None, **k)


def panel(x, y, w, h, fc, ec, r=.07, lw=.8, z=1, a=1): p = mp.FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f'round,pad={r},rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z, alpha=a); ax.add_patch(p); return p


def grad(x, y, w, h, c0, c1, z=0, r=.09, ec=None, lw=.8, vertical=False):
    g = np.linspace(0, 1, 128); im = np.array(to_rgb(c0))[None] * (1 - g[:, None]) + np.array(to_rgb(c1))[None] * g[:, None]; im = im[:, None] if vertical else im[None]
    p = mp.FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f'round,pad={r},rounding_size={r}', fc='none', ec=ec or 'none', lw=lw, zorder=z + .1); ax.add_patch(p); i = ax.imshow(im, extent=(x, x + w, y, y + h), origin='lower', aspect='auto', zorder=z, interpolation='bilinear'); i.set_clip_path(p)


def thumb(im, x, y, w, h, cmap, vmin=None, vmax=None, ec=INK, z=6, lw=.7, interp='nearest'): i = ax.imshow(im, extent=(x, x + w, y, y + h), origin='lower', aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, zorder=z, interpolation=interp); ax.add_patch(mp.Rectangle((x, y), w, h, fc='none', ec=ec, lw=lw, zorder=z + .2)); return i


def wire(P, c, lw=1.25, ls='-', head=True, z=12, al=1, hs=5.5):
    """smooth connector through points, each segment leaves horizontally or vertically as given: P = [(x, y), 'h' or 'v', (x, y), ...]"""
    pts = P[::2]; how = P[1::2]; V, C = [pts[0]], [mpath.Path.MOVETO]
    for (a, b), m in zip(zip(pts, pts[1:]), how):
        if m == 'l': V.append(b); C.append(mpath.Path.LINETO); continue
        if m == 'h': c1, c2 = ((a[0] + b[0]) / 2, a[1]), ((a[0] + b[0]) / 2, b[1])
        if m == 'v': c1, c2 = (a[0], (a[1] + b[1]) / 2), (b[0], (a[1] + b[1]) / 2)
        if m == 'hv': c1, c2 = (a[0] + .6 * (b[0] - a[0]), a[1]), (b[0], a[1] + .4 * (b[1] - a[1]))
        if m == 'vh': c1, c2 = (a[0], a[1] + .6 * (b[1] - a[1])), (a[0] + .4 * (b[0] - a[0]), b[1])
        V += [c1, c2, b]; C += [mpath.Path.CURVE4] * 3
    p = mpath.Path(V, C); ax.add_patch(mp.PathPatch(p, fc='none', ec='white', lw=lw + 2.2, zorder=z - .2, capstyle='round')); ax.add_patch(mp.FancyArrowPatch(path=p, arrowstyle=f'-|>,head_length={hs*.62},head_width={hs*.36}' if head else '-', color=c, lw=lw, ls=ls, zorder=z, alpha=al, shrinkA=0, shrinkB=0, mutation_scale=1, joinstyle='round', capstyle='round'))


def node(x, y, s, c, r=.115, z=16, fs=8, fc='white'): ax.add_patch(mp.Circle((x, y), r, fc=fc, ec=c, lw=1.1, zorder=z)); ax.text(x, y - .004, s, fontsize=fs, ha='center', va='center', color=c, zorder=z + 1, fontweight='medium')


def person(x, y, s=1, c=BRICK, a=1, z=9, rot=0):
    t = Affine2D().rotate_deg(rot).translate(x, y) + ax.transData
    for p in (mp.Ellipse((0, 0), .20 * s, .085 * s, fc=tint(c, .55), ec=c, lw=.8), mp.Circle((0, .006 * s), .042 * s, fc=tint(c, .9), ec=c, lw=.8)): p.set_transform(t); p.set_zorder(z); p.set_alpha(a); ax.add_patch(p)


def router(x, y, s=1, c=NAVY, z=9):
    for dx in (-.045, 0, .045): ax.plot([x + dx * s, x + dx * 1.5 * s], [y + .02 * s, y + .095 * s], color=c, lw=1.1, zorder=z, solid_capstyle='round')
    ax.add_patch(mp.FancyBboxPatch((x - .075 * s, y - .03 * s), .15 * s, .055 * s, boxstyle=f'round,pad=0,rounding_size={.018*s}', fc=tint(c, .25), ec=c, lw=.9, zorder=z + 1))


def chip(x, y, s=1, c=NAVY, z=9):
    for k in (-.04, 0, .04):
        ax.plot([x - .085 * s, x + .085 * s], [y + k * s] * 2, color=c, lw=.8, zorder=z); ax.plot([x + k * s] * 2, [y - .085 * s, y + .085 * s], color=c, lw=.8, zorder=z)
    ax.add_patch(mp.Rectangle((x - .06 * s, y - .06 * s), .12 * s, .12 * s, fc=tint(c, .22), ec=c, lw=.9, zorder=z + 1))


# ---------- simulated material
rng = np.random.default_rng(11); T = 4.; t = (np.arange(400) + .5) / 100; sc = sim.GRIDS[0]; f = sc * 1e6; look = np.zeros(56)
np.random.seed(0)
for sd in range(200):
    r_ = np.random.default_rng(sd); H = sim.room(r_, 2, t, T, f, .123, 1); mi = sim.modulation(H)
    if .12 < mi < .2: break
X = np.abs(H[0][0] + .035 * (rng.standard_normal((400, 56)) + 1j * rng.standard_normal((400, 56)))); X0 = np.abs(H[0][1][None] + .035 * (rng.standard_normal((900, 56)) + 1j * rng.standard_normal((900, 56))))
sg = np.where(rng.random(900) < .5, 1, -1); X0 = X0 * (1 + .05 * sg[:, None] * np.cos(2 * np.pi * f * 200e-9)); X0 = .6 * X0 + .2 * np.roll(X0, 1, 1) + .2 * np.roll(X0, -1, 1)
z = spec.loggain(X); z = z - z.mean(1, keepdims=True); dyn = z - z.mean(0); R = spec.noise_corr((lambda q: q - q.mean(0))(spec.loggain(X0) - spec.loggain(X0).mean(1, keepdims=True)))
rx = spec.Receiver(sc, look); rx.R[0] = spec.noise_corr((lambda q: q - q.mean(0) - (q - q.mean(0)).mean(1, keepdims=True))(rng.standard_normal((900, 56)))); E, n0 = rx(X, t, T, 100., update=False); sur = spec.surrogate(X, look, rng); E0, _ = rx(sur, t, T, 100., update=False, logged=True)

# ---------- lanes
LT, LM, LB = (1.722, .738), (.762, .942), (.0, .744)
grad(0, LT[0], W, LT[1], MINT, '#F6FAF9'); grad(0, LM[0], W, LM[1], SKY, '#F8FAFD'); grad(0, LB[0], W, LB[1], ROSE, '#FDF7F5')
for (y, h), c, s in ((LT, TEAL, 'Train'), (LM, NAVY, 'Sense'), (LB, BRICK, 'Calibrate')): ax.text(.125, y + h / 2, s, rotation=90, fontsize=9, fontweight='bold', color=c, ha='center', va='center', zorder=30)

# ---------- A room (sense)
x0, y0, w0, h0 = .28, .835, .94, .80
ax.add_patch(mp.Rectangle((x0, y0), w0, h0, fc='white', ec='#8D97A3', lw=2.2, zorder=3)); ax.plot([x0 + .28, x0 + .50], [y0, y0], color='white', lw=2.6, zorder=3.2); ax.plot([x0 + .28, x0 + .40], [y0, y0 + .13], color='#8D97A3', lw=.8, zorder=3.3)
tx, rx_, pp = (x0 + .13, y0 + .60), (x0 + .82, y0 + .20), (x0 + .58, y0 + .54)
for k in range(1, 6): ax.add_patch(mp.Arc(tx, .17 * k, .17 * k, theta1=-75, theta2=12, color=NAVY, lw=.7, alpha=.62 - .1 * k, zorder=4))
ax.plot([tx[0], rx_[0]], [tx[1], rx_[1]], color=NAVY, lw=1.2, zorder=5)
for b in ((x0 + .42, y0 + h0), (x0 + .36, y0), (x0 + w0, y0 + .47)): ax.plot([tx[0], b[0], rx_[0]], [tx[1], b[1], rx_[1]], color=tint(NAVY, .55), lw=.65, zorder=4.5)
ax.plot([tx[0], pp[0], rx_[0]], [tx[1], pp[1], rx_[1]], color=BRICK, lw=1.1, ls=(0, (3, 1.4)), zorder=6)
s_ = np.linspace(0, 1, 40); px = x0 + .26 + .32 * s_; py = y0 + .30 + .24 * s_ + .05 * np.sin(7 * s_); ax.plot(px, py, color=BRICK, lw=1.1, ls=(0, (.6, 1.6)), zorder=5.5, dash_capstyle='round')
person(px[8], py[8], .75, a=.35, rot=35); person(px[22], py[22], .85, a=.6, rot=30); person(*pp, 1.05, rot=25); router(*tx, .95); chip(*rx_, .85)

# ---------- B dynamic spectrum
bx, by, bw, bh = 1.54, .925, .76, .57; ym = by + bh / 2
thumb(dyn[::2].T, bx, by, bw, bh, INKWASH, -.32, .32); txt(bx + bw / 2, by + bh + .105, 'Log amplitude', NAVY, 9, 'medium'); txt(bx + bw / 2 + .06, by - .085, 'packet time', GREY, 8.2); txt(bx - .07, by + bh / 2, 'subcarrier', GREY, 8.2, rotation=90)
wire([(x0 + .82 + .075, y0 + .20), 'h', (bx - .135, by + .09)], NAVY, hs=4.5)

# ---------- C Doppler split
cx, cy, cw, ch = 2.74, .925, .70, .57
ax.add_patch(mp.Rectangle((cx, cy), cw * .56, ch, fc=tint(NAVY, .13), ec='none', zorder=4)); ax.add_patch(mp.Rectangle((cx + cw * .60, cy), cw * .40, ch, fc=tint(OCHRE, .28), ec='none', zorder=4))
u = np.linspace(0, 1, 160); pw = .10 + .74 * np.exp(-u * 7.5) + .022 * np.random.default_rng(2).standard_normal(160)
ax.fill_between(cx + cw * u, cy, cy + ch * pw, color=tint(NAVY, .35), lw=0, zorder=5); ax.plot(cx + cw * u, cy + ch * pw, color=NAVY, lw=1, zorder=6); ax.plot([cx, cx + cw], [cy, cy], color=INK, lw=.7, zorder=6); ax.plot([cx, cx], [cy, cy + ch], color=INK, lw=.7, zorder=6)
txt(cx + cw * .315, cy + ch * .60, 'motion', NAVY, 7.5, 'medium'); txt(cx + cw * .80, cy + ch * .60, 'noise', DOCHRE, 7.5, 'medium'); txt(cx + cw / 2, cy + ch + .105, 'Doppler bands', NAVY, 9, 'medium'); txt(cx + cw / 2, cy - .085, r'Doppler $\nu$', GREY, 8.2)
wire([(bx + bw + .01, ym), 'l', (cx - .015, ym)], NAVY, hs=4.5); node(bx + bw + .118, ym, 'log', NAVY, .087, fs=7); node(bx + bw + .312, ym, r'$-g$', NAVY, .08, fs=7.5)

# ---------- D noise model
dx, dy, ds = 3.76, .925, .345
thumb(np.clip(R, -1, 1), dx, dy, ds, ds, INKWASH, -1, 1); k_ = np.linspace(dx + .01, dx + ds - .01, 16); lv = .03 + .062 * np.abs(np.sin(np.linspace(.3, 5.3, 16))) ** 1.5
for a, b in zip(k_, lv): ax.plot([a, a], [dy + ds + .028, dy + ds + .028 + b], color=OCHRE, lw=1.4, zorder=7, solid_capstyle='butt')
txt(dx + ds / 2, by + bh + .105, 'Noise', DOCHRE, 9, 'medium'); txt(dx + ds / 2 - .02, dy - .085, r'$\mathbf{R}$, level $d$', DOCHRE, 8.2)
wire([(cx + cw, cy + ch * .32), 'h', (dx - .02, dy + ds * .5)], OCHRE, hs=4.5)
ax.add_patch(mp.Arc((dx + ds + .085, dy + .055), .115, .115, theta1=-150, theta2=130, color=OCHRE, lw=1.1, zorder=13)); ax.add_patch(mp.Polygon([(dx + ds + .012, dy + .082), (dx + ds + .058, dy + .128), (dx + ds + .062, dy + .068)], fc=OCHRE, ec='none', zorder=14))

# ---------- E secondary spectrum
ex, ey, ew, eh = 4.68, .925, .70, .57; wx = 4.40
thumb(np.log10(np.maximum(E[:26], .5)), ex, ey, ew, eh, PAPER, 0, 2.5, interp='bilinear')
txt(ex + ew / 2, by + bh + .105, 'Secondary spectrum', NAVY, 9, 'medium'); txt(ex + ew / 2, ey - .085, r'delay $\tau$', GREY, 8.2); txt(ex + .065, ey + eh - .075, r'$\nu$', INK, 8, h=True)
node(wx, ym + .13, r'$\mathbf{W}$', NAVY, .10, fs=8.5); node(wx, ym - .14, r'$\mathcal{F}$', NAVY, .10, fs=8.5)
wire([(cx + cw, cy + ch * .955), 'l', (dx + ds + .02, cy + ch * .955), 'h', (wx - .10, ym + .165)], NAVY, hs=4.5); wire([(dx + ds + .015, dy + .24), 'h', (wx - .10, ym + .09)], OCHRE, hs=4.5); wire([(wx, ym + .03), 'l', (wx, ym - .037)], NAVY, hs=4); wire([(wx + .10, ym - .14), 'l', (ex - .012, ym - .14)], NAVY, hs=4.5)

# ---------- F network
fx = 5.60
for j, im in enumerate((np.log10(np.maximum(E[:26], .5)), np.log10(np.maximum(E[:26], .5)) * .7 + .25)): thumb(im, fx, 1.265 - .33 * j, .21, .26, PAPER if j == 0 else COOL, 0, 2.5, z=7 + j, interp='bilinear')
wire([(ex + ew, 1.395), 'h', (fx - .01, 1.395)], NAVY, hs=4.5); wire([(ex + ew, 1.065), 'h', (fx - .01, 1.065)], TEAL, hs=4.5)
cols = [tint(NAVY, .16), tint(NAVY, .26), tint(NAVY, .38)]; xx = fx + .30; nx0 = xx
for j, (h, n) in enumerate(((.54, 4), (.38, 5), (.24, 6))):
    for q in range(n): ax.add_patch(mp.Polygon([(xx, 1.205 - h / 2), (xx + .045, 1.205 - h / 2 + .045), (xx + .045, 1.205 + h / 2 + .045), (xx, 1.205 + h / 2)], fc=cols[j], ec=NAVY, lw=.5, zorder=9 + .01 * j)); xx += .025
    xx += .032
for q in range(4): ax.add_patch(mp.Circle((xx + .035, 1.205 - .105 + .07 * q), .021, fc=tint(NAVY, .5), ec=NAVY, lw=.5, zorder=10))
nx1 = xx + .06; txt(nx0 + .53, by + bh + .085, 'Network', NAVY, 9, 'medium')
for yy_ in (1.395, 1.065): wire([(fx + .215, yy_), 'h', (nx0 - .012, 1.205 + (yy_ - 1.205) * .45)], NAVY, hs=3.8, lw=1)

# ---------- G decision
gx, gy = 6.68, 1.205
ax.add_patch(mp.Polygon([(gx - .11, gy + .17), (gx + .15, gy), (gx - .11, gy - .17)], closed=True, fc='white', ec=NAVY, lw=1.2, zorder=15, joinstyle='round')); ax.text(gx - .035, gy - .003, r'$>$', fontsize=9.5, color=NAVY, ha='center', va='center', zorder=17, fontweight='bold')
wire([(nx1 + .01, gy + .06), 'l', (gx - .12, gy + .06)], NAVY, hs=4.2); txt((nx1 + gx - .12) / 2 - .01, gy + .15, r'$s$', NAVY, 8.5)
for k, (yy_, c) in enumerate(((gy + .30, BRICK), (gy - .27, SLATE))):
    ax.add_patch(mp.FancyBboxPatch((6.875, yy_ - .085), .19, .17, boxstyle='round,pad=0,rounding_size=.03', fc='white', ec=c, lw=1, zorder=14)); wire([(gx + .15, gy), 'hv', (6.97, yy_ + (-.095 if k == 0 else .095))], c, hs=4)
    if k == 0: person(6.97, yy_, .72, rot=20, z=16)

# ---------- train lane
yT = LT[0] - .047; rs = np.random.default_rng(4); q = .28; ty = yT + .697
for j in range(3):
    ww, hh = ((.50, .40), (.38, .50), (.54, .44))[j]; yb = yT + .09 + (.50 - hh) / 2; ax.add_patch(mp.Rectangle((q, yb), ww, hh, fc='white', ec=tint(TEAL, .75), lw=1.5, zorder=4)); a, b = (q + .08, yb + hh * rs.uniform(.2, .8)), (q + ww - .08, yb + hh * rs.uniform(.2, .8)); m_ = (q + ww * rs.uniform(.35, .65), yb + hh * (.78 if j != 1 else .55))
    ax.plot([a[0], b[0]], [a[1], b[1]], color=TEAL, lw=.9, zorder=5); ax.plot([a[0], q + ww * .45, b[0]], [a[1], yb, b[1]], color=tint(TEAL, .5), lw=.6, zorder=5); ax.plot([a[0], q + ww * .55, b[0]], [a[1], yb + hh, b[1]], color=tint(TEAL, .35), lw=.6, zorder=4.8)
    if j != 1: ax.plot([a[0], m_[0], b[0]], [a[1], m_[1], b[1]], color=BRICK, lw=.8, ls=(0, (3, 1.4)), zorder=6); person(*m_, .8, rot=rs.uniform(-40, 40))
    for p_, r_ in ((a, 'o'), (b, 's')): ax.plot(*p_, r_, ms=4, mfc=tint(TEAL, .3), mec=TEAL, mew=.8, zorder=8)
    q += ww + .07
RX = q; txt((.28 + RX - .07) / 2, ty, 'Synthetic rooms and walkers', DTEAL, 9, 'medium')
ce = [('drift', 0), ('two states', 1), ('noise', 2), ('rounding', 3)]; ox = RX + .22; tw, th = .42, .35
for nm, j in ce:
    x_ = ox + j * (tw + .075); y_ = yT + .235; ax.add_patch(mp.FancyBboxPatch((x_, y_), tw, th, boxstyle='round,pad=0,rounding_size=.04', fc='white', ec=tint(TEAL, .7), lw=.8, zorder=5)); g_ = np.linspace(0, 1, 60); rr = np.random.default_rng(j + 5)
    if j == 0: yy = np.cumsum(rr.standard_normal(60)); yy = (yy - yy.min()) / np.ptp(yy); ax.plot(x_ + .04 + (tw - .08) * g_, y_ + .06 + (th - .12) * yy, color=TEAL, lw=1, zorder=6)
    if j == 1:
        st = rr.random(26) < .5
        for k, (a, s__) in enumerate(zip(np.linspace(x_ + .04, x_ + tw - .04, 26), st)): ax.plot([a, a], [y_ + (.20 if s__ else .055), y_ + (.30 if s__ else .155)], color=TEAL if s__ else OCHRE, lw=1, zorder=6)
    if j == 2: i_ = ax.imshow(rr.standard_normal((14, 17)), extent=(x_ + .035, x_ + tw - .035, y_ + .035, y_ + th - .035), cmap=COOL, vmin=-3, vmax=3, zorder=6, aspect='auto')
    if j == 3: yy = .5 + .42 * np.sin(6.5 * g_); ax.plot(x_ + .04 + (tw - .08) * g_, y_ + .05 + (th - .10) * yy, color=tint(TEAL, .4), lw=.8, zorder=5.5); ax.step(x_ + .04 + (tw - .08) * g_, y_ + .05 + (th - .10) * np.round(yy * 5) / 5, color=TEAL, lw=1, zorder=6, where='mid')
    txt(x_ + tw / 2, yT + .13, nm, GREY, 8.2)
CE1 = ox + 4 * tw + 3 * .075; txt((ox + CE1) / 2, ty, 'Device effects', DTEAL, 9, 'medium'); wire([(RX - .055, yT + .40), 'l', (ox - .025, yT + .40)], TEAL, hs=4.5)
sx = CE1 + .24
for j in range(4):
    r_ = np.random.default_rng(20 + j); e_ = np.log10(np.maximum(np.exp(-((np.linspace(-1, 1, 32)[None] / (.12 + .10 * j)) ** 2) - np.linspace(0, 1, 26)[:, None] * (3 + 2 * j)) * 10 ** (2.4 - .5 * (3 - j)) + r_.exponential(1, (26, 32)), .5)); thumb(e_, sx + .085 * (3 - j), yT + .10 + .042 * (3 - j), .34, .36, PAPER, 0, 2.5, z=5 + j, ec=TEAL, interp='bilinear')
wire([(CE1 + .025, yT + .40), 'l', (sx - .02, yT + .40)], TEAL, hs=4.5); txt(sx + .30, ty, 'Spectra', DTEAL, 9, 'medium')
mx = sx + .84; mw = 1.06; seg = [(0, .30, tint(SLATE, .35)), (.30, .46, 'white'), (.46, 1, tint(BRICK, .5))]
for a, b, c in seg: ax.add_patch(mp.Rectangle((mx + mw * a, yT + .235), mw * (b - a), .125, fc=c, ec=TEAL, lw=.8, zorder=6, hatch='////' if c == 'white' else None))
txt(mx + mw * .15, yT + .13, 'negative', GREY, 8.2); txt(mx + mw * .38, yT + .13, 'unused', GREY, 8.2) if False else None; txt(mx + mw * .73, yT + .13, 'positive', BRICK, 8.2); txt(mx + mw / 2, ty, 'Modulation depth', DTEAL, 9, 'medium')
g_ = np.linspace(0, 1, 160); ax.plot(mx + mw * g_, yT + .485 + (.012 + .075 * g_) * np.sin(2 * np.pi * 13 * g_), color=TEAL, lw=.9, zorder=6); wire([(sx + .60, yT + .30), 'l', (mx - .02, yT + .30)], TEAL, hs=4.5)
lx0 = mx + mw + .30; lx = np.linspace(0, 1, 60); lw_ = 7.02 - lx0; txt(lx0 + lw_ / 2, ty, 'Training', DTEAL, 9, 'medium'); ax.plot([lx0, lx0, lx0 + lw_], [yT + .59, yT + .13, yT + .13], color=INK, lw=.7, zorder=6); ax.fill_between(lx0 + lw_ * lx, yT + .13, yT + .16 + .38 * np.exp(-4 * lx) + .012 * np.sin(40 * lx) * np.exp(-2 * lx), color=tint(TEAL, .22), lw=0, zorder=5.5); ax.plot(lx0 + lw_ * lx, yT + .16 + .38 * np.exp(-4 * lx) + .012 * np.sin(40 * lx) * np.exp(-2 * lx), color=TEAL, lw=1.2, zorder=6); wire([(mx + mw + .02, yT + .30), 'l', (lx0 - .02, yT + .30)], TEAL, hs=4.5)
wire([(lx0 + .10, yT + .125), 'v', (nx0 + .09, 1.555)], TEAL, ls=(0, (3, 1.5)), hs=4.5)

# ---------- calibrate lane
yB = LB[0] - .045; bt = yB + .708; ux, uw = .30, .86; g_ = np.linspace(0, 1, 240); slow = .13 * np.sin(5.2 * g_ + .4) + .05 * np.sin(13 * g_); fast = .034 * np.random.default_rng(1).standard_normal(240)
ax.add_patch(mp.Rectangle((ux, yB + .10), uw, .51, fc='white', ec=INK, lw=.7, zorder=4)); ax.plot(ux + uw * g_, yB + .39 + .72 * (slow + fast), color=tint(INK, .55), lw=.6, zorder=5); ax.plot(ux + uw * g_, yB + .39 + .72 * slow, color=BRICK, lw=1.2, zorder=6); ax.plot([ux, ux + uw], [yB + .215] * 2, color=tint(INK, .25), lw=.5, zorder=4.5); ax.plot(ux + uw * g_, yB + .165 + .72 * fast, color=NAVY, lw=.6, zorder=5)
txt(ux + uw / 2 + .08, bt, 'Remove slow part', BRICK, 9, 'medium'); wire([(bx + .0, by - .02), 'vh', (ux + uw + .02, yB + .50)], BRICK, hs=4.5)
nb = 15; col = [INKWASH(v) for v in np.linspace(.04, .96, nb)]; perm = np.random.default_rng(5).permutation(nb); sx0, bwid = 1.64, .064
for j in range(nb):
    jj = list(perm).index(j); ax.add_patch(mp.Rectangle((sx0 + j * bwid, yB + .45), bwid * .8, .16, fc=col[j], ec=INK, lw=.4, zorder=8)); x_ = sx0 + bwid * jj; ax.add_patch(mp.Rectangle((x_, yB + .10), bwid * .8, .16, fc=col[j], ec=INK, lw=.4, zorder=8))
    a, b = (sx0 + j * bwid + bwid * .4, yB + .445), (x_ + bwid * .4, yB + .265); ax.add_patch(mp.PathPatch(mpath.Path([a, (a[0], yB + .355), (b[0], yB + .355), b], [1, 4, 4, 4]), fc='none', ec=tint(INK, .5), lw=.6, zorder=7))
SE = sx0 + nb * bwid; txt((sx0 + SE) / 2, bt, 'Shuffle packets', BRICK, 9, 'medium'); wire([(ux + uw, yB + .165), 'h', (sx0 - .02, yB + .53)], NAVY, hs=4.5)
ix, iy, iw, ih = 2.88, yB + .10, .66, .51
thumb(sur[::2].T, ix, iy, iw, ih, INKWASH, -.18, .18); txt(ix + iw / 2, bt, 'Shuffled window', BRICK, 9, 'medium'); wire([(SE + .005, yB + .18), 'h', (ix - .02, iy + .22)], BRICK, hs=4.5)
wa, wb = 3.90, 4.18; node(wa, yB + .40, r'$\mathbf{W}$', BRICK, .10, fs=8.5); node(wb, yB + .40, r'$\mathcal{F}$', BRICK, .10, fs=8.5); wire([(ix + iw, yB + .40), 'l', (wa - .11, yB + .40)], BRICK, hs=4.5); wire([(wa + .10, yB + .40), 'l', (wb - .105, yB + .40)], BRICK, hs=3.5); wire([(dx + ds * .5 - .02, dy - .155), 'v', (wa, yB + .51)], OCHRE, ls=(0, (3, 1.5)), hs=4.5); txt((wa + wb) / 2, yB + .19, 'same steps', GREY, 8.2)
nxx = 4.48; thumb(np.log10(np.maximum(E0[:26], .5)), nxx, iy, .62, ih, PAPER, 0, 2.5, interp='bilinear'); txt(nxx + .31, bt, 'Noise spectrum', BRICK, 9, 'medium'); wire([(wb + .105, yB + .40), 'l', (nxx - .015, yB + .40)], BRICK, hs=4.5)
hx, hy, hw, hh = 5.62, yB + .10, 1.40, .55; g_ = np.linspace(-3, 3.4, 160); pdf = np.exp(-.5 * (g_ + .9) ** 2 / .8 ** 2); X_ = lambda v: hx + hw * (np.asarray(v) + 3) / 6.4; ax.fill_between(X_(g_), hy, hy + hh * .95 * pdf, color=tint(BRICK, .28), lw=0, zorder=5); ax.plot(X_(g_), hy + hh * .95 * pdf, color=BRICK, lw=1.1, zorder=6); ax.plot([hx, hx + hw], [hy, hy], color=INK, lw=.7, zorder=6)
qv = 1.35; qx = float(X_(qv)); k = g_ > qv; ax.fill_between(X_(g_[k]), hy, hy + hh * .95 * pdf[k], color=BRICK, lw=0, zorder=6.5); txt(qx + .10, hy + hh * .36, r'$q$', BRICK, 9)
wire([(nxx + .62, yB + .40), 'hv', (fx + .10, .922)], BRICK, hs=4.5); wire([(nx0 + .17, .885), 'v', (float(X_(-.9)), hy + hh * .98)], BRICK, hs=4.5); txt(float(X_(-.9)), hy + .105, 'scores', BRICK, 8.2, 'medium'); ax.plot([qx, qx], [hy, hy + hh * .8], color=BRICK, lw=1.1, ls=(0, (3, 1.4)), zorder=7); wire([(qx, hy + hh * .8), 'v', (gx - .03, gy - .125)], BRICK, hs=4.5)
S.save(fig, 'fig1_method')
