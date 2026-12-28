"""LeNet and ViT trained without the few windows of Intel AX, compared with the same initialization of the main comparison.
usage: python without_intel.py   after "baselines.py <dataset> 0 LeNet,ViT intel" for the seven other receivers"""
from common import *
from paths import DATA
for k in ('LeNet', 'ViT'):
    for nm, folder in (('with Intel AX', RS), ('without Intel AX', os.path.join(DATA, 'scores_without_intel', ''))):
        D = {}
        for d in DET: z = np.load(f'{folder}{d}__{k}__s0.npz'); q = float(np.quantile(z['source_empty'], .99)); D[d] = link_eval(z['score'], z['y'], z['link'], {b: q for b in np.unique(z['link'])})
        print(k, nm, 'false alarms %s, detected %s' % (f1(avg(D, 0)), f1(avg(D, 1))))
