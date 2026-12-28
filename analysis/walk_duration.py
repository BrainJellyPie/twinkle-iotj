"""Alarms per hour of every receiver with thresholds from the complete recording and from past windows, and detection of walks by duration. usage: python walk_duration.py"""
from common import *
from alarm_rules import M6, alarms, rules, stretches
full, _ = alarms('ours', ''); PA = {d: O[d]['score'] > past(O[d]['shuffled'], O[d]['link']) for d in M6}; U = {d: np.ones(len(O[d]['y']), bool) for d in M6}
for nm, A in (('complete', full), ('past', PA)):
    r = rules(A, U); print(nm, {n: (round(v[0], 2), round(v[1], 1), v[2], v[3]) for n, v in r.items()}, M6)
    for n in (1, 2, 3):
        o = []
        for m in (1, 2, 3, 4, 6):
            if m < n: o.append(None); continue
            V = []
            for d in M6:
                P = {}
                for S in stretches(d, 2, U[d]):
                    a = A[d][S]; c = np.array([i >= n - 1 and a[i - n + 1:i + 1].all() for i in range(len(a))])
                    for i in range(0, len(a) - m + 1): P.setdefault(O[d]['link'][S[0]], []).append(bool(c[i + n - 1:i + m].any()))
                V.append(np.mean([np.mean(v) for v in P.values()]) if P else np.nan)
            o.append((4 * m, round(100 * np.nanmean(V), 1)))
        print('  ', nm, 'rule', n, 'detection by duration in s', o)
