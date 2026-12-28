"""Receivers and recordings (Table II): links, views, packet rate, noise level of the empty windows, numbers of windows. usage: python data_table.py"""
from common import *
tot = np.zeros(2, int)
for d in DS + ['c_tp', 'c_asus', 'c_i5300']:
    F = np.load(FE + d + '.npz'); y = F['y']; n = [int((y == 0).sum()), int((y == 2).sum()), int(((y == 1) | (y == 3)).sum())]; tot[int(d.startswith('c_'))] += len(y)
    print('%-8s links %d, views %d, packets/s %.0f, noise level %.1f %%, windows empty %d, moving %d, other %d' % (d, len(np.unique(F['link'])), np.max(F['looks']), np.median(F['rate']), 100 * np.median(F['n0'][y == 0]), *n))
print('windows of the main comparison %d, held-out %d' % tuple(tot))
