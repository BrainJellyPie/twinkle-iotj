"""Detector without any knowledge of the receiver noise: the network sees only the power of the log amplitude in absolute units, not its ratio to the noise. Same synthetic rooms, same architecture, same threshold rule."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle')); import net, sim
from paths import SIM as SM, FEAT as FE, MODELS, RESULTS
import torch.nn as nn, torch.nn.functional as F
from evaluate import DS, link_metrics, shuffle_threshold
torch.set_num_threads(1)


class Absolute(net.Twinkle):
    def forward(s, E, n0):
        L = torch.log(E.clamp(.05, 3e4)); A = (L + 2 * torch.log(n0.clamp(1e-3, 1.))[:, None, None] + 6) / 2; v = torch.linspace(-1, 1, L.shape[1])[None, :, None].expand_as(L); u = torch.linspace(-1, 1, L.shape[2])[None, None].expand_as(L)
        h = F.avg_pool2d(F.gelu(s.n1(s.a(torch.stack([0 * L, A, v, u.abs()], 1)))), 2); h = F.avg_pool2d(F.gelu(s.n2(s.b(h))), 2); h = F.gelu(s.n3(s.c(h))); return s.d((h.mean(3) + h.amax(3)).flatten(1))


net.Twinkle = Absolute
Z = [np.load(f'{SM}none_{k}.npz') for k in 'ab']; E, n0, y, mi = [np.concatenate([z[k] for z in Z]) for k in ('E', 'n0', 'y', 'mi')]; l = sim.labels(y, mi); k = l >= 0; print(len(l), k.sum(), flush=True)
m = net.train(E[k], n0[k], l[k], 0, 8, log=True); torch.save(m.state_dict(), MODELS + 'absolute_s0.pt'); O = {}
for d in DS:
    f = np.load(f'{FE}{d}_none.npz'); s, h = net.score(m, f['E'], f['n0']), net.score(m, f['S'], f['n0']); q = {a: max(t, 0) for a, t in shuffle_threshold(h, f['link']).items()}
    O[d] = {'rule': link_metrics(s, f['y'], f['link'], q), 'zero': link_metrics(s, f['y'], f['link'], 0.)}; print(d, [(r[0], r[3], r[4], r[5]) for r in O[d]['rule']], flush=True)
json.dump(O, open(RESULTS + 'absolute.json', 'w'))
