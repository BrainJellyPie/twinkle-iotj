"""Leave-one-receiver-out comparison: every network learns 'empty' against 'someone moves' on all other receivers and is tested on the held-out one.
The alarm threshold is the 99 % quantile of the source receivers' empty rooms (a manufacturer has no recording of the new receiver); scores of time-shuffled target windows are stored as well.
usage: python baselines.py <target dataset> <seed> <method,method,...> [dataset left out of the training as well]
methods: MLP LeNet ResNet GRU BiLSTM CNN+GRU TCN ViT (gain and static profile removed), raw:<net> (amplitude as delivered),
         dg:DANN dg:CORAL dg:MixStyle (on ResNet), tta:AdaBN tta:TENT tta:T3A (on ResNet), spec (spectrum and network of TWINKLE, same real training data)
With a fourth argument the results go to data/scores_without_<dataset>/. Finished files are kept and skipped."""
import sys, os, json, time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net
torch.set_num_threads(1); torch.set_flush_denormal(True)
from paths import DATA, FEAT as FE, SCORES as RS
DS = ['wall', 'do3', 'rip', 'bed', 'rpi', 'intel', 'i5300', 'asus']


def nrm(A):                                                                    # gain alignment and static profile removal, [n, 200, 56]
    g = np.log(np.maximum(A, 0) / (np.median(A, 2, keepdims=True) + 1e-9) + .02); g = g - g.mean(2, keepdims=True); return (4 * (g - g.mean(1, keepdims=True))).astype('float32')


def raw(A): return (A / (A.mean((1, 2), keepdims=True) + 1e-9) - 1).astype('float32')   # scale of the whole window removed, otherwise as delivered


class Block(nn.Module):
    def __init__(s, a, b, st): super().__init__(); s.a, s.n1, s.b, s.n2, s.k = nn.Conv2d(a, b, 3, st, 1, bias=False), nn.BatchNorm2d(b), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.Conv2d(a, b, 1, st, bias=False)
    def forward(s, z): return F.relu(s.n2(s.b(F.relu(s.n1(s.a(z))))) + s.k(z))


class Net(nn.Module):
    """the CSI sensing benchmark networks at matched size, features() -> embedding, head -> 2 logits"""
    def __init__(s, k, c=64, out=2):
        super().__init__(); s.k = k; d = c; s.mix = False
        if k == 'MLP': s.n = nn.Sequential(nn.Flatten(), nn.Linear(200 * 56, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
        if k == 'LeNet': s.n = nn.Sequential(nn.Conv2d(1, 16, (7, 5), (3, 2)), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 48, 3), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 2)), nn.Flatten(), nn.Linear(384, 64), nn.ReLU())
        if k in ('GRU', 'BiLSTM'): s.r = getattr(nn, k.replace('Bi', ''))(56, c, 1, batch_first=True, bidirectional=k == 'BiLSTM'); d = c * (2 if k == 'BiLSTM' else 1)
        if k == 'CNN+GRU': s.e = nn.Sequential(nn.Conv1d(56, 64, 7, 2, 3), nn.ReLU(), nn.Conv1d(64, 64, 5, 2, 2), nn.ReLU()); s.r = nn.GRU(64, c, 1, batch_first=True)
        if k == 'ViT': s.p = nn.Conv2d(1, 64, (10, 8), (10, 8)); s.q = nn.Parameter(torch.randn(1, 141, 64) * .02); s.c = nn.Parameter(torch.zeros(1, 1, 64)); s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, batch_first=True, norm_first=True, dropout=0.), 2, enable_nested_tensor=False)
        if k == 'ResNet': s.i = nn.Conv2d(1, 16, (7, 5), (4, 2), (3, 2), bias=False); s.b = nn.ModuleList([Block(16, 16, 1), Block(16, 32, 2), Block(32, 64, 2)])
        if k == 'TCN': s.i = nn.Conv1d(56, 64, 1); s.b = nn.ModuleList([nn.Conv1d(64, 64, 3, padding=2 ** j, dilation=2 ** j) for j in range(6)])
        s.o = nn.Linear(d, out)
    def features(s, x):
        k = s.k
        if k in ('ResNet', 'TCN'):                                              # convolutions in bfloat16 where the processor has it, everything after them in float32
            with torch.autocast('cpu', torch.bfloat16): return s.conv(x).float()
        return s.rest(x)
    def rest(s, x):
        k = s.k
        if k == 'MLP': return s.n(x)
        if k == 'LeNet': return s.n(x[:, None])
        if k in ('GRU', 'BiLSTM'): return s.r(x)[0].mean(1)
        if k == 'CNN+GRU': return s.r(s.e(x.transpose(1, 2)).transpose(1, 2))[0].mean(1)
        if k == 'ViT': z = s.p(x[:, None]).flatten(2).transpose(1, 2); z = torch.cat([s.c.expand(len(z), -1, -1), z], 1) + s.q[:, :z.shape[1] + 1]; return s.t(z)[:, 0]
    def conv(s, x):
        if s.k == 'ResNet':
            z = F.relu(s.i(x[:, None].to(memory_format=torch.channels_last)))
            for j, b in enumerate(s.b):
                z = b(z)
                if s.mix and s.training and j < 2 and torch.rand(1) < .5:                                    # MixStyle: feature statistics of two samples are mixed
                    m, v = z.mean((2, 3), keepdim=True), z.std((2, 3), keepdim=True) + 1e-5; p = torch.randperm(len(z)); l = torch.distributions.Beta(.1, .1).sample((len(z), 1, 1, 1)); z = (z - m) / v * (l * v + (1 - l) * v[p]).detach() + (l * m + (1 - l) * m[p]).detach()
            return z.mean((2, 3))
        z = s.i(x.transpose(1, 2))
        for b in s.b: z = z + F.relu(b(z))
        return z.mean(2)
    def forward(s, x): return s.o(s.features(x))


class Rev(torch.autograd.Function):
    @staticmethod
    def forward(c, x, l): c.l = l; return x.view_as(x)
    @staticmethod
    def backward(c, g): return -c.l * g, None


def load(ds, amp=True, moving_only=True):
    z = np.load(FE + ds + '.npz'); y = z['y']; k = np.flatnonzero((y == 0) | (y == 2)) if moving_only else np.arange(len(y)); o = {a: z[a][k] for a in ('E', 'S', 'n0', 'y', 'link') + (('A',) if amp else ())}
    if amp: o['A'] = o['A'][:, :min(4, int(z['looks'].max()))].copy()
    return o


def source(tgt, amp, rng, cap=900):
    """per source receiver at most cap empty and cap moving windows, 10 % kept aside to set the threshold"""
    X, y, d, hold, lv = [], [], [], [], []
    for i, ds in enumerate(DS):
        if ds == tgt: continue
        q = load(ds, amp)
        for c in (0, 2):
            k = np.flatnonzero(q['y'] == c); k = rng.permutation(k)[:cap]
            if not len(k): continue
            X.append(q['A'][k, rng.integers(q['A'].shape[1], size=len(k))] if amp else q['E'][k]); lv.append(q['n0'][k]); y += [int(c == 2)] * len(k); d += [i] * len(k); hold += list(np.arange(len(k)) < .1 * len(k))
    return np.concatenate(X).astype('float32'), np.array(y), np.array(d), np.array(hold), np.concatenate(lv)


def fit(m, X, y, d, ep, seed, dg=None, bs=64, lr=1e-3):
    if m.k == 'ResNet': m = m.to(memory_format=torch.channels_last)
    torch.manual_seed(seed); X, Y, D = torch.tensor(X), torch.tensor(y), torch.tensor(d); n = len(X); u = torch.unique(D); cnt = {(int(a), c): int(((D == a) & (Y == c)).sum()) for a in u for c in (0, 1)}
    w = torch.tensor([1. / max(cnt[(int(a), int(c))], 1) for a, c in zip(D, Y)]); w = w / w.mean(); extra = []
    if dg == 'DANN': disc = nn.Sequential(nn.Linear(m.o.in_features, 64), nn.ReLU(), nn.Linear(64, len(DS))); extra = list(disc.parameters())
    if dg == 'MixStyle': m.mix = True
    o = torch.optim.AdamW(list(m.parameters()) + extra, lr, weight_decay=1e-2); st = ep * (n // bs); sch = torch.optim.lr_scheduler.OneCycleLR(o, 2 * lr, total_steps=st)
    for t in range(st):
        i = torch.multinomial(w, bs, replacement=True); x = X[i]; m.train(); h = m.features(x); z = m.o(h)
        l = F.cross_entropy(z, Y[i], reduction='none').mean()
        if dg == 'DANN': l = l + .3 * F.cross_entropy(disc(Rev.apply(h, 2 / (1 + np.exp(-10 * t / st)) - 1)), D[i])
        if dg == 'CORAL':
            C = [(h[D[i] == a].mean(0), torch.cov(h[D[i] == a].T)) for a in u if (D[i] == a).sum() > 3]; l = l + sum(((C[a][0] - C[b][0]) ** 2).mean() + ((C[a][1] - C[b][1]) ** 2).mean() for a in range(len(C)) for b in range(a)) / max(1, len(C) * (len(C) - 1) / 2)
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sch.step()
    m.eval(); return m


def logit(m, X, bs=512):
    with torch.no_grad(): z = torch.cat([m(torch.tensor(X[i:i + bs])) for i in range(0, len(X), bs)])
    return (z[:, 1] - z[:, 0]).numpy()


def empty_like(X, rng, k=5):
    """the surrogate empty room of spec.surrogate on the 20 ms grid: running mean removed, time steps shuffled"""
    p = k // 2; P = np.pad(X, ((0, 0), (p, p), (0, 0)), mode='reflect'); C = np.cumsum(np.concatenate([np.zeros_like(P[:, :1]), P], 1), 1); R = (X - (C[:, k:] - C[:, :-k]) / k) * np.sqrt(k / (k - 1)); return np.stack([r[rng.permutation(r.shape[0])] for r in R]) + X.mean(1, keepdims=True)


def looks(m, A, rep, shuffle=None):
    """mean score over the looks of a multi-antenna or wide-band receiver; with shuffle, scores of the surrogate empty rooms"""
    o = 0
    for l in range(A.shape[1]):
        X = A[:, l].astype('float32')
        X = rep(X); X = X if shuffle is None else empty_like(X, shuffle).astype('float32'); o = o + logit(m, X)
    return o / A.shape[1]


def adapt(m, X, how):
    """test-time adaptation on unlabeled target windows"""
    m = copy.deepcopy(m); B = [b for b in m.modules() if isinstance(b, nn.BatchNorm2d)]; X = torch.tensor(X)
    if how == 'AdaBN':
        for b in B: b.reset_running_stats(); b.momentum = None
        m.train()
        with torch.no_grad():
            for i in range(0, len(X), 256): m(X[i:i + 256])
        m.eval()
    if how == 'TENT':
        for p in m.parameters(): p.requires_grad_(False)
        P = [p for b in B for p in (b.weight, b.bias)]; [p.requires_grad_(True) for p in P]; o = torch.optim.Adam(P, 1e-3); m.train()
        for i in torch.randperm(len(X)).split(128):
            if len(i) > 8: p = m(X[i]).softmax(1); l = -(p * p.clamp_min(1e-8).log()).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
        m.eval()
    if how == 'T3A':
        with torch.no_grad():
            h = torch.cat([m.features(X[i:i + 512]) for i in range(0, len(X), 512)]); z = m.o(h); p = z.softmax(1); ent = -(p * p.clamp_min(1e-8).log()).sum(1); W = []
            for c in (0, 1): k = torch.nonzero(z.argmax(1) == c).flatten(); k = k[ent[k].argsort()[:100]]; W.append(F.normalize(torch.cat([m.o.weight[c:c + 1], h[k]]), dim=1).mean(0))
            m.o.weight.copy_(F.normalize(torch.stack(W), dim=1) * m.o.weight.norm(dim=1).mean()); m.o.bias.zero_()
    return m


if __name__ == '__main__':
    tgt, seed, M = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','); rng = np.random.default_rng(seed); t0 = time.time(); real = any(k != 'spec' for k in M)
    if len(sys.argv) > 4: DS = [d for d in DS if d != sys.argv[4]]; RS = os.path.join(DATA, 'scores_without_' + sys.argv[4], ''); os.makedirs(RS, exist_ok=True)
    T = load(tgt, real, moving_only=False); src = {}
    for k in M:
        fn = f'{RS}{tgt}__{k.replace(":", "_")}__s{seed}.npz'
        if os.path.exists(fn): continue
        amp = k != 'spec'
        if amp not in src: src[amp] = source(tgt, amp, np.random.default_rng(seed))
        X, y, d, h, lv = src[amp]; torch.manual_seed(seed); sh = np.random.default_rng(1)
        if k == 'spec':
            w = np.zeros(len(y))
            for i in np.unique(d):
                for c in (0, 1): w[(d == i) & (y == c)] = 1 / max(1, ((d == i) & (y == c)).sum())
            m = net.train(X[~h], lv[~h], y[~h], seed, 8, w=w[~h]); a, b, c = net.score(m, T['E'], T['n0']), net.score(m, T['S'], T['n0']), net.score(m, X[h & (y == 0)], lv[h & (y == 0)])
        else:
            rep = raw if k.startswith('raw:') else nrm; n = k.split(':')[-1]; base = n if n in ('MLP', 'LeNet', 'ResNet', 'GRU', 'BiLSTM', 'CNN+GRU', 'TCN', 'ViT') else 'ResNet'; R = rep(X); bank = f'{RS}bank_{tgt}_{base}_{rep.__name__}_s{seed}.pt'
            if k.startswith('tta:') or n == base:
                m = Net(base)
                if os.path.exists(bank): m.load_state_dict(torch.load(bank)); m.eval()
                else: m = fit(m, R[~h], y[~h], d[~h], 8, seed); torch.save(m.state_dict(), bank)
            else: m = fit(Net(base), R[~h], y[~h], d[~h], 8, seed, dg=n)
            if k.startswith('tta:'): m = adapt(m, rep(T['A'][:, 0].astype('float32')), n)
            a, b, c = looks(m, T['A'], rep), looks(m, T['A'], rep, sh), logit(m, R[h & (y == 0)])
        np.savez(fn, score=a, shuffled=b, source_empty=c, y=T['y'], link=T['link']); e = T['y'] == 0; p = T['y'] == 2; q = np.quantile(c, .99)
        print(tgt, k, 'source threshold: FAR %.3f det %.3f' % ((a[e] > q).mean(), (a[p] > q).mean() if p.any() else np.nan), round(time.time() - t0), 's', flush=True)
