"""Hyperparameter selection on the VALIDATION period only (targets in [T-1460, T-730)).
The test period (last 730 days) is never used here."""
import sys, json, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, sys.argv[3])
from data_prep import load, build, TEST_DAYS
from evolar import run_online

CITIES = ['LISBOA', 'PORTO', 'FARO', 'BRAGA', 'EVORA', 'COIMBRA']
d = load(sys.argv[1])
B = {}
for c in CITIES:
    for h in (1, 7):
        for ex in (False, True):
            B[(c, h, ex)] = build(d[d.zone == c], h, ex)

def val_rmse(args):
    c, h, ex, kind, prm = args
    b = B[(c, h, ex)]; T = b['T']; tgt = np.arange(T) + h
    val = (tgt >= T - 2 * TEST_DAYS) & (tgt < T - TEST_DAYS)
    pr, *_ = run_online(kind, b['Xant'], b['Phi'], b['target'], h, prm)
    e = b['y'][tgt[val]] - (pr[val] * b['sy'] + b['my'])
    return float(np.sqrt(np.mean(e ** 2)))

import os
if os.environ.get('GRID') == 'stage2':   # second stage: partition granularity and weighted distance
    grid_evo = [dict(kappa=k, rho=1.0, lam=1.0, M_max=48, wdist=w) for k, w in
                itertools.product([1.5, 2.0, 2.5, 3.0, 4.0], [False, True])]
    grid_rls = []
else:
    grid_evo = [dict(kappa=k, rho=r, lam=l, M_max=m) for k, r, l, m in
                itertools.product([1.5, 2.0, 2.5], [1.0, 2.0], [0.998, 0.999, 1.0], [24, 48])]
    grid_rls = [dict(lam=l) for l in (0.995, 0.998, 0.999, 1.0)]
if __name__ == '__main__':
    jobs = []
    for ex in (False, True):
        for prm in grid_rls:
            jobs += [(c, h, ex, 'rls', prm) for c in CITIES for h in (1, 7)]
        for prm in grid_evo:
            jobs += [(c, h, ex, 'evo', prm) for c in CITIES for h in (1, 7)]
    with Pool(2) as pool:
        res = pool.map(val_rmse, jobs, chunksize=4)
    out = [dict(city=j[0], h=j[1], exog=j[2], kind=j[3], prm=j[4], rmse=r) for j, r in zip(jobs, res)]
    json.dump(out, open(sys.argv[2], 'w'))
    print('done', len(out))
