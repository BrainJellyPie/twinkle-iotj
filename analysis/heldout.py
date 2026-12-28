"""Compared networks on the held-out collections. A network never saw a recording of the tested receiver: weights come from the comparison in which that receiver was left out (Asus AX for the 20-MHz captures, Intel 5300 for the two offices, and each of the three ESP32-S3 receivers in turn for the three boards).
usage: python heldout.py   writes results/heldout_networks.json"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'twinkle')); import baselines as b
from paths import RESULTS
torch.set_num_threads(1); torch.set_flush_denormal(True); RS, FE = b.RS, b.FE
FOLD = dict(c_asus=['asus'], c_i5300=['i5300'], c_tp=['wall', 'do3', 'rip'])
BASE = ['MLP', 'LeNet', 'ResNet', 'GRU', 'BiLSTM', 'CNN+GRU', 'TCN', 'ViT']; names = BASE + ['raw:ResNet', 'tta:AdaBN', 'tta:TENT', 'tta:T3A']
DATA = {}
for h in FOLD: z = np.load(FE + h + '.npz'); k = np.flatnonzero((z['y'] == 0) | (z['y'] == 2)); DATA[h] = (z['A'][k][:, :min(4, int(z['looks'].max()))].copy(), z['y'][k], z['link'][k])
O = {}
for tgt in sorted(set(sum(FOLD.values(), []))):
    for k in names:
        n = k.split(':')[-1]; rep = b.raw if k.startswith('raw:') else b.nrm; base = n if n in BASE else 'ResNet'
        torch.manual_seed(0); m = b.Net(base); m.load_state_dict(torch.load(f'{RS}bank_{tgt}_{base}_{rep.__name__}_s0.pt')); m.eval()
        q = float(np.quantile(np.load(f'{RS}{tgt}__{k.replace(":", "_")}__s0.npz')['source_empty'], .99))
        for h in FOLD:
            if tgt not in FOLD[h]: continue
            A, y_, l = DATA[h]; m_ = b.adapt(m, rep(A[:, 0].astype('float32')), n) if k.startswith('tta:') else m; s = b.looks(m_, A, rep)
            for li in np.unique(l): e, p = s[(l == li) & (y_ == 0)], s[(l == li) & (y_ == 2)]; O.setdefault(k, {}).setdefault(h + '|' + str(li), []).append((float((e > q).mean()), float((p > q).mean()) if len(p) >= 8 else None))
        print(tgt, k, flush=True)
R = {k: {l: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v])) if v[0][1] is not None else None) for l, v in D.items()} for k, D in O.items()}; json.dump(R, open(RESULTS + 'heldout_networks.json', 'w'))
for k, D in R.items(): print(k, {l: (round(100 * v[0], 1), None if v[1] is None else round(100 * v[1], 1)) for l, v in D.items()})
