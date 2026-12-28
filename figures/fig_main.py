"""Figure 4: false alarms and detection of every method on receivers it was never fitted to."""
import json, warnings, numpy as np, matplotlib.pyplot as plt, matplotlib.patheffects as pe
import figstyle as S; from figstyle import *; from evaluate import NAMES, DS
warnings.simplefilter('ignore'); S.setup(); RV = json.load(open(DATA + 'summary.json')); ORD = ['wall', 'do3', 'rip', 'bed', 'rpi', 'i5300', 'asus']; DET = [d for d in DS if d != 'intel']; DS = DET; H = 2.90
FAM = dict(stat=(SLATE, 'o', GREY), net=(NAVY, 's', NAVY), dg=(TEAL, '^', DTEAL), tta=(OCHRE, 'D', DOCHRE), cal=(PLUM, 'P', PLUM), ours=(BRICK, '*', BRICK))
ROWS = [('acf_gain', 'source', 'WiDetect', 'stat'), ('acf_gain', 'theory', 'WiDetect, theory', 'stat'), ('acf_gain', 'otsu', 'WiDetect, Otsu', 'stat'), ('var_gain', 'follow', 'AR-Alarm', 'stat'), ('LeNet', 'source', 'LeNet', 'net'), ('ResNet', 'source', 'ResNet', 'net'), ('BiLSTM', 'source', 'BiLSTM', 'net'), ('CNN+GRU', 'source', 'CNN+GRU', 'net'), ('ViT', 'source', 'ViT', 'net'),
        ('dg_DANN', 'source', 'DANN', 'dg'), ('dg_CORAL', 'source', 'CORAL', 'dg'), ('dg_MixStyle', 'source', 'MixStyle', 'dg'), ('tta_AdaBN', 'source', 'AdaBN', 'tta'), ('tta_TENT', 'source', 'TENT', 'tta'), ('tta_T3A', 'source', 'T3A', 'tta'), ('ocsvm_cal', 'own', 'SVM, empty room', 'cal'), ('acf_gain', 'quiet', 'WiDetect, quiet period', 'cal'), ('acf_gain', 'own', 'WiDetect, empty room', 'cal'), ('ours', 'rule', 'TWINKLE', 'ours')]
MORE = [('MLP', 'source', 'net'), ('GRU', 'source', 'net'), ('TCN', 'source', 'net'), ('raw_ResNet', 'source', 'net')]


def table(k, t):
    """receiver -> link rows; network scores are averaged over the training seeds"""
    return RV['methods'][k + '|' + t]


def per(E, d, m): v = [r[m] for r in E.get(d, [])]; return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
def mean(E, ds, m): return float(np.nanmean([per(E, d, m) for d in ds]))


T = {(k, t): table(k, t) for k, t in [(r[0], r[1]) for r in ROWS] + [(r[0], r[1]) for r in MORE]}; P = {q: (100 * mean(E, DS, 'far'), 100 * mean(E, DET, 'det'), len(E)) for q, E in T.items() if E}
fig = plt.figure(figsize=(W, H)); bot, top = .130, .982
# a the plane of false alarms and detection
a = fig.add_axes([.058, bot, .272, top - bot]); LX = lambda v: np.log10(np.maximum(v, .42)); x0 = np.log10(.40)
gx, gy = np.meshgrid(np.linspace(x0, 2, 240), np.linspace(52, 101, 200)); im = np.exp(-(((gx - np.log10(1.2)) / .62) ** 2 + ((gy - 101) / 20) ** 2)); a.imshow(im, extent=(x0, 2, 52, 101), origin='lower', aspect='auto', cmap=LinearSegmentedColormap.from_list('m', ['#FFFFFF', '#FBEFD6']), zorder=0)
for q, (f, d, n) in P.items():
    if n < 7: continue
    fam = [r[-1] for r in ROWS + MORE if (r[0], r[1]) == q][0]; c, m, _ = FAM[fam]; a.plot(LX(f), d, m, ms=dict(ours=17, cal=8, net=5.6, stat=6.2, dg=6.4, tta=5.4)[fam], mfc=c if fam == 'ours' else tint(c, .55), mec='white' if fam == 'ours' else c, mew=.9, zorder=9 if fam == 'ours' else 5)
a.set_xlim(x0, 1.80); a.set_ylim(52, 101); a.set_yticks([60, 70, 80, 90, 100]); a.set_xticks(np.log10([1, 3, 10, 30])); a.set_xticklabels(['1', '3', '10', '30']); a.set_xticks(np.log10(np.r_[.4:1:.1, 2:10, 20:60:10]), minor=True); a.tick_params(axis='x', which='minor', length=1.5, width=.5); a.set_xlabel('False alarms (%)'); a.set_ylabel('Detected (%)', labelpad=1)
def lab(q, s, dx, dy, c, ha='center', w='medium'):
    if q in P: a.text(LX(P[q][0]) + dx, P[q][1] + dy, s, fontsize=8, color=c, ha=ha, va='center', fontweight=w, zorder=20, linespacing=1.0, path_effects=[pe.withStroke(linewidth=2, foreground='white', alpha=.75)])
# names of the points, placed by hand (offsets in decades and per cent)
G = GREY; lab(('ours', 'rule'), 'TWINKLE', -.35, 1.6, BRICK, w='bold'); lab(('ocsvm_cal', 'own'), 'SVM,\nempty room', .07, 4.6, PLUM, ha='left'); lab(('acf_gain', 'own'), 'WiDetect,\nempty room', -.08, .2, PLUM, ha='right'); lab(('acf_gain', 'quiet'), 'WiDetect,\nquiet period', -.02, -5.0, PLUM)
lab(('acf_gain', 'source'), 'WiDetect', -.02, 2.9, G); lab(('acf_gain', 'theory'), 'theory', -.03, -3.6, G, ha='right'); lab(('acf_gain', 'otsu'), 'Otsu', .06, 1.9, G, ha='left'); lab(('var_gain', 'follow'), 'AR-Alarm', .08, -.2, G, ha='left'); lab(('MLP', 'source'), 'MLP', .09, -.4, NAVY, ha='left')
# b every method on every receiver: area = detection, colour = false alarms
n = len(ROWS); b = fig.add_axes([.522, .006, .310, .988]); b.set_xlim(-.5, len(DS) - .5); b.set_ylim(n - .5, -2.38); b.axis('off'); cm = LinearSegmentedColormap.from_list('fa', ['#FFFFFF', '#FBE3B8', '#E9A04B', '#C4532E', '#7E1F2D']); norm = lambda f: np.clip((np.log10(max(f, .001)) + 2.52) / 2.52, 0, 1)
b.axhspan(n - 1.5, n - .5, xmin=-4.35 / len(DS), color=tint(BRICK, .10), lw=0, zorder=0, clip_on=False); g0 = None
for i, (k, t, nm, fam) in enumerate(ROWS):
    E = T[k, t]; c, m, tc = FAM[fam]; b.text(-4.33, i, nm, ha='left', va='center', fontsize=8, color=tc, fontweight='bold' if fam == 'ours' else 'medium'); b.plot(-4.62, i, m, ms=dict(ours=10, cal=6, net=4.6, stat=5, dg=5.2, tta=4.4)[fam], mfc=c if fam == 'ours' else tint(c, .55), mec=c, mew=.8, clip_on=False)
    if i and fam != g0: b.plot([-4.85, len(DS) - .5], [i - .5] * 2, color='#C9CFD6', lw=.6, zorder=.5, clip_on=False)
    g0 = fam
    for j, d in enumerate(ORD):
        if d not in E: b.text(j, i, '·', ha='center', va='center', color=SLATE); continue
        f, q = per(E, d, 'far'), per(E, d, 'det') if d != 'intel' else np.nan; col = cm(norm(f))
        if d == 'intel': b.plot(j, i, 's', ms=5.2, mfc=col, mec=INK, mew=.55, zorder=4); continue
        b.scatter(j, i, s=70, fc='none', ec='#CDD3DA', lw=.6, zorder=3); b.scatter(j, i, s=max(70 * q, 1.2), fc=col, ec=INK, lw=.55, zorder=4)
for j, s in enumerate(['Wall-\nhack', '3DO', 'Ripple\nSign', 'Bed-\nroom', 'RPi\n4', 'Intel\n5300', 'Asus\nAX']): b.text(j, -.66, s, ha='center', va='bottom', fontsize=8, color=INK, linespacing=.95)
# c, d every link of three methods
SEL = [('acf_gain', 'source', 'WiDetect', SLATE), ('tta_T3A', 'source', 'T3A', OCHRE), ('ocsvm_cal', 'own', 'SVM', PLUM), ('ours', 'rule', 'TWINKLE', BRICK)]
kx = fig.add_axes([.858, .955, .118, .026]); kx.imshow(np.linspace(0, 1, 200)[None], cmap=cm, aspect='auto', extent=(-2.52, 0, 0, 1)); kx.set_yticks([]); kx.set_xticks([-2, -1, 0]); kx.set_xticklabels(['1', '10', '100']); [s.set_visible(True) for s in kx.spines.values()]; kx.tick_params(length=2, pad=1); kx.set_xlabel('False alarms (%)', labelpad=0)
def strip(ax, m, ds, f):
    for i, (k, t, nm, col) in enumerate(SEL):
        v = np.sort([100 * r[m] for d in ds for r in T[k, t].get(d, []) if np.isfinite(r[m])]); 
        if not len(v): continue
        ax.plot(i + np.linspace(-.34, .34, len(v)), f(v), 'o', ms=2.8, mfc=tint(col, .45), mec=col, mew=.5, zorder=4, clip_on=False); ax.plot([i - .4, i + .4], [f(np.mean(v))] * 2, color=INK, lw=1.3, solid_capstyle='butt', zorder=5)
    ax.set_xlim(-.5, len(SEL) - .5)
c = fig.add_axes([.904, .560, .090, .245]); strip(c, 'det', DET, lambda v: v); c.set_ylim(0, 103); c.set_yticks([0, 50, 100]); c.set_xticks([]); c.set_ylabel('Detected (%)', labelpad=0)
d_ = fig.add_axes([.904, .236, .090, .262]); strip(d_, 'far', DS, lambda v: np.log10(np.maximum(v, .1))); d_.set_ylim(-1.1, 2); d_.set_yticks([-1, 0, 1, 2]); d_.set_yticklabels(['≤0.1', '1', '10', '100']); d_.set_xticks(range(len(SEL))); d_.set_xticklabels([s[2] for s in SEL], rotation=52, ha='right', rotation_mode='anchor', fontsize=8); d_.set_ylabel('False alarms (%)', labelpad=0); d_.yaxis.set_label_coords(-.50, .33); d_.tick_params(axis='x', length=0, pad=1)
for x, y, s in ((.004, .935, 'a'), (.352, .935, 'b'), (.838, .780, 'c'), (.838, .503, 'd')): fig.text(x, y, s, fontsize=10, fontweight='bold')
S.save(fig, 'fig4_main')
