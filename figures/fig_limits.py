"""Figure 7: detection of simulated and real walkers of known modulation depth, the smallest detected depth, and all methods on the held-out collections."""
import json, numpy as np, matplotlib.pyplot as plt, matplotlib.patheffects as pe
import figstyle as S; from figstyle import *; from evaluate import NAMES
S.setup(); H = 2.02; fig = plt.figure(figsize=(W, H)); DD = ['wall', 'do3', 'rip', 'bed', 'rpi', 'i5300', 'asus']
MT = [('BiLSTM', 'BiLSTM', '#7C96BB', (0, (1.2, 1)), 1.2), ('CNN+GRU', 'CNN+GRU', '#4F7CB0', (0, (4.5, 1.4)), 1.2), ('ResNet', 'ResNet', NAVY, (0, (5, 1.2, 1.1, 1.2)), 1.2), ('acf', 'WiDetect', '#7A8594', '-', 1.5), ('ours', 'TWINKLE', BRICK, '-', 1.8)]; MK = dict(ours='*', acf='o', ResNet='s', BiLSTM='v'); MK['CNN+GRU'] = 'p'
halo = [pe.withStroke(linewidth=2.2, foreground='white')]
Z = json.load(open(RESULTS + 'limits.json')); assert Z['receivers'] == DD; dep = np.array(Z['depth_percent']); lx = np.log10(dep); CV, CR = [{k: np.array(v) for k, v in Z[x].items()} for x in ('simulated', 'real')]; b0, h0 = .190, .690
for px, V, tt in ((.052, CV, 'simulated'), (.236, CR, 'real')):
    a = fig.add_axes([px, b0, .156, h0])
    for k, nm, c, ls, lw in MT:
        m = 100 * V[k].mean(0)
        if k == 'ours': q = 100 * np.quantile(V[k], [.15, .85], 0); a.fill_between(lx, *q, color=BRICK, alpha=.13, lw=0)
        a.plot(lx, m, color='white', lw=lw + 1.6, zorder=4 + (k == 'ours')); a.plot(lx, m, color=c, lw=lw, ls=ls, zorder=4.1 + (k == 'ours'), marker=MK[k], ms=8 if k == 'ours' else 3.4, mfc=c if k == 'ours' else 'white', mec='white' if k == 'ours' else c, mew=.6 if k == 'ours' else .9, clip_on=False)
    a.set_xlim(lx[0] - .04, lx[-1] + .05); a.set_ylim(0, 103); a.set_xticks(np.log10([.3, 1, 3, 10])); a.set_xticklabels(['0.3', '1', '3', '10']); a.set_yticks([0, 50, 100]); a.text(.985, .035, tt, transform=a.transAxes, ha='right', fontsize=8, color=GREY)
    if px > .1: a.set_yticklabels([]); fig.text(px - .014, .012, 'Modulation depth (%)', ha='center', fontsize=8.5)
    else: a.set_ylabel('Detected (%)', labelpad=0, fontsize=8.5)
# b depth at which nine of ten windows are noticed
b = fig.add_axes([.468, b0, .222, h0])
for i, d in enumerate(DD):
    v = {k: np.nan if Z['depth_at_90'][d][k] is None else np.log10(Z['depth_at_90'][d][k]) for k, *_ in MT}; f = [x if np.isfinite(x) else np.log10(34) for x in v.values()]; b.plot([min(f), max(f)], [i, i], color='#D5DAE0', lw=5, solid_capstyle='round', zorder=1)
    dy = dict.fromkeys(v, 0.); fin = sorted((x, k) for k, x in v.items() if np.isfinite(x)); grp = [[fin[0]]] if fin else []
    for z in fin[1:]: grp[-1].append(z) if z[0] - grp[-1][-1][0] < .062 else grp.append([z])                  # symbols that would cover each other are shifted a little up or down
    for g_ in grp:
        for z, o in zip(g_, np.linspace(-.19, .19, 2) if len(g_) == 2 else np.linspace(-.29, .29, len(g_)) if len(g_) > 2 else [0.]): dy[z[1]] = o * (-1) ** i
    ms_ = [k for k, *_ in MT if not np.isfinite(v[k])]; dx = dict(zip(ms_, .062 * (np.arange(len(ms_)) - (len(ms_) - 1) / 2)))    # and side by side in the open class '>25'
    for k, nm, c, ls, lw in MT:
        x = v[k]; miss = not np.isfinite(x); x = np.log10(34) + dx[k] if miss else x; b.plot(x, i + dy[k], MK[k], ms=11 if k == 'ours' else 4.9, mfc=c if k == 'ours' else 'white' if miss else tint(c, .55), mec='white' if k == 'ours' else c, mew=.9, zorder=6 if k == 'ours' else 4 + .5 * (dy[k] != 0), clip_on=False)
b.set_ylim(len(DD) - .45, -.95); b.set_yticks(range(len(DD))); b.set_yticklabels([NAMES[d] for d in DD]); b.tick_params(axis='y', length=0); b.set_xlim(np.log10(.45), np.log10(42)); b.set_xticks([np.log10(v) for v in (.5, 1, 3, 10)] + [np.log10(34)]); b.set_xticklabels(['0.5', '1', '3', '10', '>25']); b.set_xlabel('Smallest detected depth (%)', labelpad=1)
for x in np.log10([.5, 1, 3, 10]): b.axvline(x, color='#E8EBEF', lw=.6, zorder=0)
# key above the first two panels
xs = [.046, .168, .288, .388, .534]
for (k, nm, c, ls, lw), x in zip(MT[::-1], xs):
    y = .945; fig.add_artist(plt.Line2D([x, x + .030], [y, y], color=c, lw=lw, ls=ls)); fig.add_artist(plt.Line2D([x + .015], [y], color=c, marker=MK[k], ms=10 if k == 'ours' else 5, mfc=c if k == 'ours' else tint(c, .55), mec='white' if k == 'ours' else c, mew=.8)); fig.text(x + .036, y - .004, nm, fontsize=8.5, va='center', color=INK if k != 'ours' else BRICK, fontweight='bold' if k == 'ours' else 'medium')
# d every method on the held-out collections
K = json.load(open(RESULTS + 'heldout_all.json')); lk = [q for q in K['TWINKLE']]; FAM = dict(net=(NAVY, 's', 4.6), dg=(TEAL, '^', 5.2), tta=(OCHRE, 'D', 4.4), stat=('#7A8594', 'o', 5.4), cal=(PLUM, 'P', 6.2)); fam = lambda k: 'cal' if 'empty room' in k else 'stat' if k.startswith(('WiD', 'AR-')) else 'dg' if 'dg:' in k else 'tta' if 'tta:' in k else 'net'
h = fig.add_axes([.762, b0, .232, .985 - b0]); Q = {k: (100 * np.mean([v[q][0] for q in lk]), 100 * np.nanmean([np.nan if v[q][1] is None else v[q][1] for q in lk])) for k, v in K.items()}; lg = np.log10
gx, gy = np.meshgrid(np.linspace(lg(.6), 2, 240), np.linspace(25, 103, 200)); h.imshow(np.exp(-(((gx - lg(1.2)) / .60) ** 2 + ((gy - 101) / 26) ** 2)), extent=(lg(.6), 2, 25, 103), origin='lower', aspect='auto', cmap=LinearSegmentedColormap.from_list('m', ['#FFFFFF', '#FBEFD6']), zorder=0)
for k, (f, d_) in Q.items():
    if k == 'TWINKLE': h.plot(lg(f), d_, '*', ms=16, mfc=BRICK, mec='white', mew=.9, zorder=9); continue
    c, m, ms = FAM[fam(k)]; h.plot(lg(f), d_, m, ms=ms, mfc=tint(c, .55), mec=c, mew=.9, zorder=4)
L_ = lambda k, s_, dx, dy, c, ha='center', w='medium': h.text(lg(Q[k][0]) + dx, Q[k][1] + dy, s_, fontsize=8, color=c, ha=ha, va='center', fontweight=w, zorder=20, path_effects=halo)
L_('TWINKLE', 'TWINKLE', -.12, 5.8, BRICK, w='bold'); L_('WiDetect', 'WiDetect', .10, -.2, GREY, ha='left'); L_('WiDetect, Otsu', 'Otsu', .08, -.4, GREY, ha='left'); L_('AR-Alarm', 'AR-Alarm', .08, 2.0, GREY, ha='left'); L_('WiDetect, empty room', 'empty room', .10, -.2, PLUM, ha='left'); L_('WiDetect, theory', 'theory', -.02, -6.2, GREY); L_('MLP', 'MLP', .09, .4, NAVY, ha='left')
h.set_xlim(lg(.6), 2); h.set_ylim(25, 103); h.set_yticks([40, 60, 80, 100]); h.set_xticks([0, lg(3), 1, lg(30)]); h.set_xticklabels(['1', '3', '10', '30']); h.set_xlabel('False alarms (%)', labelpad=1); h.set_ylabel('Detected (%)', labelpad=0, fontsize=8.5)
for x, s_ in ((.004, 'a'), (.2135, 'b'), (.402, 'c'), (.706, 'd')): fig.text(x, .930 if s_ == 'd' else .842 if s_ == 'c' else .830, s_, fontsize=10, fontweight='bold')
S.save(fig, 'fig7_limits')
