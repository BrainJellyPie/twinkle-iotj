"""Write a pool of synthetic windows to data/sim/<name>.npz. usage: python gen.py <number of windows> <seed> <name>"""
import sys, numpy as np, sim
from paths import SIM
n, s, name = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
E, n0, y, r, L, mi = sim.simulate(n, s); np.savez(SIM + name + '.npz', E=np.clip(E, 1e-3, 6e4).astype('float16'), n0=n0, mi=mi, y=y, rate=r, looks=L); print(name, E.shape, np.bincount(y))
