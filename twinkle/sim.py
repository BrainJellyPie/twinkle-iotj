"""Synthetic rooms. A window is a static multipath channel, an optional person made of moving scatterers, and receiver noise.
Nothing here is taken from a recording: the ranges below are physical limits of rooms, bodies and Wi-Fi chips.
TW_WHITEN (full, diag, none) and TW_CHIP (1, 0) change the receiver or switch off the device effects for the versions with one changed component.
simulate(n, seed, kind) -> E [n, 40, 32], noise level, label (0 empty, 1 still person, 2 moving person), packet rate, looks, true modulation index"""
import os, numpy as np, spec

WH, CHIP = os.environ.get('TW_WHITEN', 'full'), os.environ.get('TW_CHIP', '1') == '1'

GRIDS = [np.r_[-28:0, 1:29] * .3125, np.r_[-26:0, 1:27] * .3125, np.array([-28, -26, -24, -22, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, -1, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28]) * .3125, np.arange(-28, 28) * .3125]


def packet_times(rng, T=4., rate=None):
    rate = rate or rng.choice([30., 55., 80., 100., 100., 100., 110.]); n = int(T * rate); t = (np.arange(n) + rng.uniform()) / rate
    t = t + rng.standard_normal(n) * rng.uniform(0, .2) / rate; keep = rng.random(n) > rng.choice([0, 0, .02, .1, .3]); t = np.sort(t[keep]); return t[(t >= 0) & (t < T)], rate


def smooth(rng, n, t, T, k):
    """n smooth unit-variance random curves over the window with k knots per window"""
    m = max(4, k + 3); K = rng.standard_normal((n, m)); u = t / T * (m - 3); i = np.clip(u.astype(int), 0, m - 4); f = u - i
    B = np.stack([(1 - f) ** 3, 3 * f ** 3 - 6 * f ** 2 + 4, -3 * f ** 3 + 3 * f ** 2 + 3 * f + 1, f ** 3]) / 6
    return 1.5 * sum(K[:, i + j] * B[j] for j in range(4))


def room(rng, y, t, T, f, lam, looks):
    """[(channel [packets, subcarriers], static channel [subcarriers]) per look] of a rectangular room, first-order wall images, optional person of eight body parts
    y: 0 nobody, 1 sits or lies still, 2 walks (two thirds) or moves in place"""
    W = rng.uniform(2.5, 9, 2); tx, rx = rng.uniform(.05, .95, (2, 2)) * W; N = len(t)
    im = lambda p: np.array([p, [-p[0], p[1]], [2 * W[0] - p[0], p[1]], [p[0], -p[1]], [p[0], 2 * W[1] - p[1]]])           # a point and its four wall images
    wallr = np.r_[1, rng.uniform(.2, .7, 4)]; I, J = im(tx), im(rx); d0 = np.hypot(*(tx - rx)) + .3; c = 3e8
    sd = np.hypot(*(I[:, None] - J[None]).transpose(2, 0, 1)).ravel() + .3; sa = np.outer(wallr, wallr).ravel() / sd; sa[0] *= 10 ** (-rng.choice([0, 0, rng.uniform(0, 25)]) / 20)   # direct path may cross a wall
    ex = rng.exponential(rng.uniform(5, 25), 12) + d0; sd = np.r_[sd, ex]; sa = np.r_[sa, rng.rayleigh(.4, 12) / ex]        # static paths: images and furniture
    if y:
        B = 8; p0 = rng.uniform(.05, .95, 2) * W; off = rng.standard_normal((B, 2)) * .18; rcs = rng.rayleigh(1, B); rcs = rcs / np.sqrt((rcs ** 2).sum()) * 10 ** (rng.uniform(-22, 14) / 20)
        if y == 2 and rng.random() < .33:                                                         # arms and torso move in place
            q = p0[None, :, None] + off[:, :, None] + (rng.uniform(.03, .35) * rng.uniform(.1, 1, B))[:, None, None] * smooth(rng, 2 * B, t, T, int(rng.integers(3, 12))).reshape(B, 2, N)
        elif y == 2:
            sp = np.abs(rng.uniform(.2, 1.2) * (1 + .4 * smooth(rng, 1, t, T, 4)[0])); th = rng.uniform(0, 6.28) + rng.uniform(0, 1.2) * smooth(rng, 1, t, T, 2)[0]; dt = np.diff(t, prepend=t[0])
            tr = p0[:, None] + np.stack([np.cumsum(sp * np.cos(th) * dt), np.cumsum(sp * np.sin(th) * dt)]); tr = W[:, None] - np.abs(np.mod(tr, 2 * W[:, None]) - W[:, None]); q = tr[None] + off[:, :, None]     # walks and turns at the walls
            sw = rng.uniform(0, .3, B) * (np.arange(B) >= 3); q = q + (sw[:, None] * np.sin(2 * np.pi * rng.uniform(.6, 1.2) * t[None] + rng.uniform(0, 6.28, (B, 1))))[:, None] * np.stack([np.cos(th), np.sin(th)])[None]   # limb swing
        else:
            br = rng.uniform(.002, .008) * np.sin(2 * np.pi * rng.uniform(.18, .45) * t + rng.uniform(0, 6.28)); u = rng.uniform(0, 6.28); e = np.array([np.cos(u), np.sin(u)])
            q = p0[None, :, None] + off[:, :, None] + (br * (np.arange(B) < 4)[:, None])[:, None] * e[None, :, None] + rng.uniform(0, .01) * smooth(rng, 2 * B, t, T, 4).reshape(B, 2, N)
        D1 = np.hypot(q[None, :, 0] - I[:, None, None, 0], q[None, :, 1] - I[:, None, None, 1]) + .3; D2 = np.hypot(q[None, :, 0] - J[:, None, None, 0], q[None, :, 1] - J[:, None, None, 1]) + .3
        pr = [(i, 0) for i in range(5)] + [(0, j) for j in range(1, 5)]; L = np.concatenate([D1[i] + D2[j] for i, j in pr]); G = np.concatenate([wallr[i] * wallr[j] * rcs[:, None] / (D1[i] * D2[j]) for i, j in pr])
        s_ = np.clip(((q[0] - tx[:, None]) * (rx - tx)[:, None]).sum(0) / ((rx - tx) ** 2).sum(), 0, 1); h = np.hypot(*(q[0] - tx[:, None] - (rx - tx)[:, None] * s_)); sh = 1 - rng.uniform(.2, .8) * np.exp(-(h / .35) ** 2)   # body shadows the direct path
    o = []
    for l in range(looks):
        ph = np.exp(2j * np.pi * rng.random(len(sd))); X = np.exp(-2j * np.pi * np.outer(sd, f) / c) * (sa * ph)[:, None]; S = X.sum(0)[None]
        if y:
            S = S + (sh - 1)[:, None] * X[0][None]; g = np.exp(2j * np.pi * (rng.random((len(L), 1)) - L / lam)) * G; S = S + g.T @ np.exp(-2j * np.pi * np.outer(L.mean(1), f) / c)
        c0 = np.sqrt((np.abs(X.sum(0)) ** 2).mean()); o.append((np.broadcast_to(S, (N, len(f))) / c0, X.sum(0) / c0))
    return o


def modulation(H):
    """true modulation index: standard deviation over time of the noise-free log amplitude, packet gain removed, median over subcarriers"""
    o = []
    for S, _ in H: z = np.log(np.abs(S) + 1e-9); z = z - z.mean(1, keepdims=True); o.append(np.median(z.std(0)))
    return float(np.mean(o))


def labels(y, mi):
    """1: a person modulates the channel more deeply than hardware drifts (2 % while moving, 4 % while still); 0: empty room, or a trace below 1 % as from a neighbouring flat; -1: in between, not used"""
    return np.where(y == 0, 0, np.where(mi < .01, 0, np.where(mi >= np.where(y == 2, .02, .04), 1, -1)))


def nuisance(rng, H, t, T, f, extra=300):
    """what a chip adds to the channel: slow drift (smooth, or a random walk as in flicker noise of oscillators and amplifiers), thermal noise, transmit states, corrupted packets, integer output, packet gain
    returns the window [packets, looks x subcarriers] and extra packets of the same static room, from which the receiver knows its noise correlation"""
    N, K = len(t), len(f); M = N + extra; o = []; snr = rng.uniform(12, 42); dr = 10 ** rng.uniform(-3.5, -1.5) if rng.random() < .5 else 0; kn = int(rng.integers(1, 6)); walk = rng.random() < .6
    flip = rng.uniform(.01, .25) if rng.random() < .2 else 0; sg = np.where(rng.random(M) < rng.uniform(.3, .7), 1, -1); q = rng.uniform(8, 60) if rng.random() < .3 else 0
    odd = rng.random(M) < (10 ** rng.uniform(-2.5, -1) if rng.random() < .3 else 0)                               # packets sent in another state with its own profile
    smf = rng.uniform(.1, .5) if rng.random() < .3 else 0                                                          # chip smooths neighbouring subcarriers
    if not CHIP: dr = flip = q = smf = 0; odd = np.zeros(M, bool)
    for X, X0 in H:
        X = np.concatenate([X, np.broadcast_to(X0, (extra, K))])
        if dr: dc = np.cumsum(rng.standard_normal(N)) / np.sqrt(N) if walk else smooth(rng, 1, t, T, kn)[0]; X = X * np.exp(dr * np.outer(np.r_[dc, np.zeros(extra)], np.cos(2 * np.pi * f * rng.uniform(0, 100e-9) + rng.uniform(0, 6.28))))
        X = X + 10 ** (-snr / 20) * (rng.standard_normal((M, K)) + 1j * rng.standard_normal((M, K))) / np.sqrt(2)
        if smf: X = (1 - smf) * X + smf / 2 * (np.concatenate([X[:, 1:], X[:, -1:]], 1) + np.concatenate([X[:, :1], X[:, :-1]], 1))
        Z = np.abs(X)
        if flip: Z = Z * (1 + flip * sg[:, None] * np.cos(2 * np.pi * f * 200e-9 + rng.uniform(0, 6.28))[None])
        if odd.any(): Z[odd] *= np.exp(rng.uniform(.05, .8) * np.cos(2 * np.pi * f * rng.uniform(20e-9, 200e-9) + rng.uniform(0, 6.28)))[None]
        if q: Z = np.rint(Z * q) / q
        o.append(Z)
    Z = np.concatenate(o, 1) * np.exp(rng.uniform(0, .3) * rng.standard_normal(M))[:, None]; return Z[:N], Z[N:]


def spectrum(Z, extra, t, T, sc, looks, rate, D):
    """secondary spectrum of a synthetic window with the noise correlation taken from the extra packets"""
    K = len(sc); r = spec.Receiver(np.tile(sc, looks), np.repeat(np.arange(looks), K), WH)
    for l in range(looks): z = spec.loggain(extra[:, l * K:(l + 1) * K]); z = z - z.mean(1, keepdims=True); r.R[l] = spec.noise_corr(z - z.mean(0))
    return r(Z, t, T, rate, update=False, D=D, perdelay=WH != 'none')


def batch(rng, b, T=4., looks=1, kind=None, t=None, rate=None, sc=None):
    """b windows that share packet times, subcarrier grid and number of looks"""
    if t is None: t, rate = packet_times(rng, T)
    sc = GRIDS[rng.integers(len(GRIDS))] if sc is None else sc; lam = 3e8 / rng.choice([2.44e9, 2.44e9, 5.2e9, 5.7e9]); f = sc * 1e6; D = spec.dft_t(t, T, rate)
    y = rng.choice([0, 1, 2], b, p=[.35, .15, .5]) if kind is None else np.full(b, kind); E, n0, mi = np.zeros((b, 40, 32), 'float32'), np.zeros(b, 'float32'), np.zeros(b, 'float32')
    for w in range(b): H = room(rng, y[w], t, T, f, lam, looks); mi[w] = modulation(H) if y[w] else 0; E[w], n0[w] = spectrum(*nuisance(rng, H, t, T, f), t, T, sc, looks, rate, D)
    return E, n0, y, np.full(b, rate), np.full(b, looks), mi


def simulate(n, seed, b=16, T=4., kind=None, looks=None):
    rng = np.random.default_rng(seed); O = []
    while sum(len(o[2]) for o in O) < n: O.append(batch(rng, b, T, looks or rng.choice([1, 1, 1, 2, 3, 4, 8]), kind))
    return [np.concatenate([o[i] for o in O])[:n] for i in range(6)]


def null(n, t, rate, sc, look, T, seed=0):
    """pure white noise at the packet times, subcarriers and looks of one receiver"""
    rng = np.random.default_rng(seed); D = spec.dft_t(t, T, rate); r = spec.Receiver(sc, look); O = []
    for l in r.ls: r.R[l] = np.eye((look == l).sum()) - 1 / (look == l).sum()
    for _ in range(n): O.append(r(rng.standard_normal((len(t), len(sc))).astype('float32'), t, T, rate, update=False, D=D, logged=True)[0])
    return np.array(O)
