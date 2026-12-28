"""Detector on the secondary spectrum. Two views of the same Doppler x delay plane enter: excess over the receiver's noise, log E, and modulation of the channel
in absolute terms, log(E n0^2), where n0 is the noise level of the log amplitude. One logit: does someone move?"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


class Twinkle(nn.Module):
    def __init__(s, c=24, out=1, use_level=True):
        super().__init__(); s.lv = use_level; s.a = nn.Conv2d(4, c, (3, 5), padding=(1, 2)); s.b = nn.Conv2d(c, 2 * c, 3, padding=1); s.c = nn.Conv2d(2 * c, 2 * c, 3, padding=1); s.n1, s.n2, s.n3 = nn.GroupNorm(4, c), nn.GroupNorm(4, 2 * c), nn.GroupNorm(4, 2 * c)
        s.d = nn.Sequential(nn.Linear(2 * c * 10, 64), nn.GELU(), nn.Dropout(.2), nn.Linear(64, out))
    def forward(s, E, n0):
        L = torch.log(E.clamp(.05, 3e4)); A = (L + 2 * torch.log(n0.clamp(1e-3, 1.))[:, None, None] + 6) / 2 * (1. if s.lv else 0.)
        v = torch.linspace(-1, 1, L.shape[1], device=E.device)[None, :, None].expand_as(L); u = torch.linspace(-1, 1, L.shape[2], device=E.device)[None, None].expand_as(L)
        h = F.avg_pool2d(F.gelu(s.n1(s.a(torch.stack([L, A, v, u.abs()], 1)))), 2); h = F.avg_pool2d(F.gelu(s.n2(s.b(h))), 2); h = F.gelu(s.n3(s.c(h)))
        return s.d((h.mean(3) + h.amax(3)).flatten(1))


def train(E, n0, y, seed=0, ep=8, bs=128, lr=2e-3, w=None, log=False, **kw):
    """y: 1 moving, 0 not; w: optional sampling weights"""
    torch.manual_seed(seed); m = Twinkle(**kw); o = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-2); X, N, t = torch.tensor(E, dtype=torch.float32), torch.tensor(n0, dtype=torch.float32), torch.tensor(y).float(); n = len(X); st = ep * (n // bs); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=st); m.train(); tot = 0
    for e in range(ep):
        P = torch.randperm(n) if w is None else torch.multinomial(torch.tensor(w, dtype=torch.float), n, replacement=True)
        for i in P[:n // bs * bs].split(bs):
            x = X[i]
            if torch.rand(1) < .5: x = torch.cat([x[:, :, :1], x[:, :, 1:].flip(2)], 2)                        # mirror of the delay axis: Doppler of the other sign
            l = F.binary_cross_entropy_with_logits(m(x, N[i])[:, 0], t[i]); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sch.step(); tot += l.item()
        if log: print('epoch', e, round(tot / (n // bs), 4), flush=True); tot = 0
    m.eval(); return m


def score(m, E, n0, bs=2048):
    with torch.no_grad(): return torch.cat([m(torch.tensor(np.asarray(E[i:i + bs], 'float32')), torch.tensor(np.asarray(n0[i:i + bs], 'float32')))[:, 0] for i in range(0, len(E), bs)]).numpy()


def load(tag='twinkle', seeds=(0, 1, 2), **kw):
    """trained detectors data/models/<tag>_s<seed>.pt; the score of the method is the mean of the three seeds"""
    from paths import MODELS
    o = []
    for i in seeds: m = Twinkle(**kw); m.load_state_dict(torch.load(f'{MODELS}{tag}_s{i}.pt')); m.eval(); o.append(m)
    return o
