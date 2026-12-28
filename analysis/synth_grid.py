"""Synthetic rooms in the input format of the compared networks: log amplitudes on the common grid of time and frequency, one view per window. usage: python synth_grid.py <n> <seed> <name>   writes data/sim/<name>.npz"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle')); import sim, features
from paths import SIM
n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; rng = np.random.default_rng(seed); A, Y, M = [], [], []; T = 4.
while len(Y) < n:
    t, rate = sim.packet_times(rng, T); sc = sim.GRIDS[rng.integers(len(sim.GRIDS))]; lam = 3e8 / rng.choice([2.44e9, 2.44e9, 5.2e9, 5.7e9]); f = sc * 1e6
    if len(t) < 20: continue
    for y in rng.choice([0, 1, 2], 16, p=[.35, .15, .5]):
        H = sim.room(rng, y, t, T, f, lam, 1); m = sim.modulation(H) if y else 0; Z, _ = sim.nuisance(rng, H, t, T, f, extra=2); A.append(features.grid(Z, t, T, sc, np.zeros(len(sc), int), L=1)[0].astype('float16')); Y.append(y); M.append(m)
np.savez(SIM + out + '.npz', A=np.array(A[:n]), y=np.array(Y[:n]), mi=np.array(M[:n])); print(out, n, np.bincount(Y))
