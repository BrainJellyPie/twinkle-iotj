"""Train the detector on synthetic windows only. usage: python train.py <seed> <tag> [pools] [use_level 0/1]
Writes data/models/<tag>_s<seed>.pt. The complete method uses the pools train_a and train_b; use_level 0 removes the input with the absolute strength."""
import sys, numpy as np, torch, time, net, sim
from paths import SIM, MODELS
torch.set_num_threads(1); t0 = time.time(); seed, tag = int(sys.argv[1]), sys.argv[2]; pools = (sys.argv[3] if len(sys.argv) > 3 else 'train_a,train_b').split(','); lv = not (len(sys.argv) > 4 and sys.argv[4] == '0')
Z = [np.load(f'{SIM}{k}.npz') for k in pools]; E, n0, y, mi = [np.concatenate([z[k] for z in Z]) for k in ('E', 'n0', 'y', 'mi')]; l = sim.labels(y, mi); k = l >= 0
print('windows', len(l), 'positive', (l == 1).sum(), 'negative', (l == 0).sum(), flush=True)
m = net.train(E[k], n0[k], l[k], seed, 8, log=True, use_level=lv); torch.save(m.state_dict(), f'{MODELS}{tag}_s{seed}.pt'); print('done', round(time.time() - t0), 's', flush=True)
