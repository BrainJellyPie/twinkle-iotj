"""Detection of added motion of known modulation depth at 5 % false alarms, and the depth that is detected in 90 % of the windows: numbers behind Fig. 7(a) to (c) (results/limits.json).
usage: python limits.py   after inject.py and inject_real.py"""
from common import *
KEYS = ('BiLSTM', 'CNN+GRU', 'ResNet', 'acf', 'ours')


def curve(J, k, a=.95):
    """share of windows above the threshold for every depth, average of the links"""
    v = np.array(J['score'][k]); L = np.array(J['link']); return np.mean([[(v[L == l][:, j] > np.quantile(v[L == l][:, 0], a)).mean() for j in range(v.shape[1])] for l in np.unique(L)], 0)


def cross(y, x, p=.9):
    """depth at which the curve reaches p, interpolated on a logarithmic scale"""
    y = np.maximum.accumulate(y)
    if y[-1] < p: return None
    i = int(np.argmax(y >= p)); return float(10 ** (x[0] if i == 0 else np.interp(p, [y[i - 1], y[i]], [x[i - 1], x[i]])))


I = {d: json.load(open(B + f'inject_{d}.json')) for d in DET}; OTHER = [d for d in DET if d != 'do3']; IR = {d: json.load(open(B + f'inject_real_{d}.json')) for d in OTHER}; dep = np.array(I['wall']['depth'][1:]) * 100
sim_, real = {k: [curve(I[d], k)[1:].tolist() for d in DET] for k in KEYS}, {k: [curve(IR[d], k)[1:].tolist() for d in OTHER] for k in KEYS}
json.dump(dict(depth_percent=dep.tolist(), receivers=DET, simulated=sim_, real_receivers=OTHER, real=real, depth_at_90={d: {k: cross(np.array(sim_[k][i]), np.log10(dep)) for k in KEYS} for i, d in enumerate(DET)}), open(B + 'limits.json', 'w'))
for k in KEYS: print(k, 'simulated', np.round(100 * np.mean(sim_[k], 0), 1).tolist(), 'real', np.round(100 * np.mean(real[k], 0), 1).tolist())
