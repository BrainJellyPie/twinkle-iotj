"""Secondary spectrum of a Wi-Fi channel in physical units (Doppler in Hz, delay in microseconds), measured in multiples of the receiver's own noise.

x[i,k] = log amplitude of packet i on subcarrier k
model  x = packet gain g[i] + static profile m[k] + scintillation + noise, white in time, with an unknown covariance across subcarriers
       (thermal noise is louder on faded subcarriers; chips smooth neighbouring subcarriers; packets sent in different transmit
       states, such as antenna, cyclic-shift sign or frame type, and corrupted packets add a few strong directions)
steps  (1) packet gain leaves before the logarithm, static profile is projected out exactly
       (2) the noise level d[k] of every subcarrier is read from a Doppler band that a person cannot fill, in the window itself;
           the noise correlation R[k,k'] is read from the same band and averaged over the receiver's previous windows
       (3) subcarriers are whitened with d and R, then a non-uniform Fourier sum over packet times and a Fourier sum over
           subcarriers give the power S(nu, tau)
       (4) every delay is divided by its mean power in the noise band -> E(nu, tau); E = 1 is the receiver's own noise
Looks (antennas, 20 MHz sub-bands) are processed one by one and averaged. No labels and no empty-room recording are used."""
import numpy as np

NU = np.arange(1, 81) * .25                  # Hz, 0.25 .. 20
TAU = np.arange(-16, 16) * .05               # microseconds, -0.8 .. 0.75
NB, NT = 40, 32                              # Doppler bins (0.5 Hz each) x delay bins (50 ns each)


def floor_band(rate, n=80):
    """Doppler rates between 0.5 and 0.9 of the Nyquist rate; 25..45 Hz for 100 packets per second"""
    ny = min(rate, 100.) / 2
    return np.linspace(.5 * ny, .9 * ny, n)


def tapers(t, T):
    return np.sin(np.pi * np.clip((t + .5 * T / max(len(t), 1)) / T, 0, 1)) ** 2


def dft_t(t, T, rate, nu=NU):
    """(nu + noise band) x packets matrix of the tapered non-uniform Fourier sum, orthogonal to a constant, unit noise gain"""
    w = tapers(t, T); w = w / np.sqrt((w ** 2).sum()); f = np.r_[nu, floor_band(rate)]
    D = np.exp(-2j * np.pi * f[:, None] * t[None]) * w[None]
    return (D - D.sum(1, keepdims=True) * (w / w.sum())[None]).astype('complex64')


def dft_f(sc):
    h = np.sin(np.pi * (sc - sc.min() + .3) / (np.ptp(sc) + .6))
    return h.astype('float32'), np.exp(2j * np.pi * sc[:, None] * TAU[None]).astype('complex64')


def loggain(X):
    return np.log(np.maximum(X, 0) / (np.median(X, -1, keepdims=True) + 1e-12) + .02).astype('float32')


def noise_corr(Q):
    """noise samples [n, subcarriers] -> scale-free correlation across subcarriers"""
    d = (np.abs(Q) ** 2).mean(0) + 1e-12; A = Q / np.sqrt(d); return (A.conj().T @ A).real / len(A)


def whitener(R, floor=.1):
    """symmetric inverse square root; directions quieter than a tenth of the median are left alone"""
    lam, U = np.linalg.eigh(R); keep = lam > .02 * np.median(lam); return ((U * np.where(keep, 1 / np.sqrt(np.maximum(lam, floor * np.median(lam))), 0)) @ U.T).astype('float32')


def look_power(z, D, h, F, m, R=None, whiten='full'):
    """z [packets, subcarriers] of one look -> power [doppler + noise band, delay], noise level (sd of log amplitude), noise samples"""
    Y = D @ (z - np.median(z, 1, keepdims=True)); K = z.shape[1]
    for _ in range(2):                                                            # gain is the noise-weighted mean over subcarriers
        d = (np.abs(Y[m:]) ** 2).mean(0) + 1e-12; w = 1 / np.maximum(d, .05 * np.median(d)); Y = Y - ((Y @ w) / w.sum())[:, None]
    d = (np.abs(Y[m:]) ** 2).mean(0) + 1e-12; d = np.maximum(d, .05 * np.median(d)); lev = float(np.sqrt(np.median(d))); Q = Y[m:]
    if whiten == 'none': B = Y / np.sqrt(d.mean())
    else:
        B = Y / np.sqrt(d)
        if whiten == 'full': B = B @ whitener(noise_corr(Q) if R is None else R)
    return np.abs((B * h) @ F) ** 2, lev, Q


def surrogate(X, look, rng, k=9):
    """an empty room made from any recording: slow variation (running mean over k packets) is removed from the log amplitudes and the packets are shuffled in time
    keeps the receiver's own noise distribution, its correlation across subcarriers and looks, and nothing that lasts longer than a packet"""
    Z = np.empty(X.shape, 'float32')
    for l in np.unique(look): z = loggain(X[:, look == l]); Z[:, look == l] = z - z.mean(1, keepdims=True)
    C = np.cumsum(np.vstack([np.zeros((1, X.shape[1])), Z]), 0); i = np.arange(len(X)); a, b = np.maximum(i - k // 2, 0), np.minimum(i + k // 2 + 1, len(X)); m = (b - a)[:, None]
    return (((Z - (C[b] - C[a]) / m) * np.sqrt(m / (m - 1.)))[rng.permutation(len(X))]).astype('float32')


class Receiver:
    """keeps the noise correlation of every look of one link, updated after each window"""
    def __init__(s, sc, look, whiten='full', memory=15):
        s.sc, s.look, s.wh, s.M = sc, look, whiten, memory; s.ls = [l for l in np.unique(look) if (look == l).sum() >= 12]; s.R = {l: None for l in s.ls}; s.n = 0; s.lev = {l: [] for l in s.ls}
        s.F = {l: dft_f(sc[look == l] - sc[look == l].mean()) for l in s.ls}
    def __call__(s, X, t, T, rate, update=True, D=None, logged=False, nu=NU, perdelay=True, bins=True):
        m = len(nu); D = dft_t(t, T, rate, nu) if D is None else D; O = 0; Lv = []; up = []
        for l in s.ls:
            z = X[:, s.look == l]; h, F = s.F[l]; P, lev, Q = look_power(z if logged else loggain(z), D, h, F, m, s.R[l], s.wh); q = P[m:].mean(0); q = .5 * q + .25 * np.roll(q, 1) + .25 * np.roll(q, -1) if perdelay else q.mean()
            O = O + P[:m] / (q + 1e-12); Lv.append(lev); up.append((l, Q, lev))
        if update:
            s.n += 1
            for l, Q, lev in up:
                s.lev[l].append(lev); C = noise_corr(Q); a = min(1., np.median(s.lev[l][-s.M:]) / lev) ** 2 / min(s.n, s.M); s.R[l] = C if s.R[l] is None else (1 - a) * s.R[l] + a * C      # windows with a loud noise band count less
        O = (O / len(s.ls)).astype('float32')
        return (O.reshape(m // 2, 2, -1).mean(1) if bins else O), float(np.mean(Lv))
