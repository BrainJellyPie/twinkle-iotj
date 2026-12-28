"""Metrics shared by all methods. A receiver is a dataset, a link is one antenna, room, board or day inside it.
For each link: AUROC (moving against empty), false-alarm rate and detection rate at a threshold, detection at 1 % false alarms on the link itself.
Thresholds: 'shuffle' = 99 % quantile of the scores of the link's own windows after their packets were shuffled in time (no labels); 'source' = 99 % quantile of the empty rooms of all other receivers."""
import numpy as np
from sklearn.metrics import roc_auc_score
DS = ['wall', 'do3', 'rip', 'bed', 'rpi', 'intel', 'i5300', 'asus']
NAMES = dict(wall='Wallhack', do3='3DO', rip='RippleSign', bed='Bedroom', rpi='RPi 4', intel='Intel AX', i5300='Intel 5300', asus='Asus AX')
CHIP = dict(wall='ESP32-S3', do3='ESP32-S3', rip='ESP32-S3', bed='ESP32-C5', rpi='BCM43455', intel='AX2xx', i5300='IWL5300', asus='BCM43684')


def auc(e, p): return float(roc_auc_score(np.r_[np.zeros(len(e)), np.ones(len(p))], np.r_[e, p])) if len(e) and len(p) else np.nan


def link_metrics(s, y, link, q, pos=2, minn=8):
    """s scores, q threshold (scalar or dict per link) -> per-link rows [link, n_empty, n_pos, auroc, far, det, det at 1 % own false alarms]"""
    R = []
    for l in np.unique(link):
        k = link == l; e, p = s[k & (y == 0)], s[k & (y == pos)]; t = q[l] if isinstance(q, dict) else q; R.append((str(l), len(e), len(p), auc(e, p) if min(len(e), len(p)) >= minn else np.nan, float((e > t).mean()) if len(e) >= minn else np.nan, float((p > t).mean()) if len(p) >= minn else np.nan, float((p > np.quantile(e, .99)).mean()) if min(len(e), len(p)) >= minn else np.nan))
    return R


def shuffle_threshold(h, link, a=.01): return {l: float(np.quantile(h[link == l], 1 - a)) for l in np.unique(link)}


def summary(R): return {k: float(np.nanmean([r[i] for r in R])) if np.isfinite([r[i] for r in R]).any() else np.nan for k, i in (('auroc', 3), ('far', 4), ('det', 5), ('det1', 6))}
