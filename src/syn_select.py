"""Hyperparameter selection for the synthetic benchmark on VALIDATION seeds (100-104),
disjoint from the test seeds (0-9). Same candidate set as the energy experiment."""
import sys, json, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, sys.argv[2])
import synthetic as S
from evolar import run_online

CANDS = [dict(kappa=k, rho=1.0, lam=S.LAM, M_max=S.MMAX, wdist=w)
         for k, w in itertools.product([1.5, 2.0, 2.5, 3.0, 4.0], [False, True])]

def ratio(args):
    name, seed, ci = args
    y = S.generate(name, seed); L, Phi, tgt = S.embed(y)
    m, s = y[:S.START].mean(), y[:S.START].std()
    Ls = (L - m) / s; Phis = np.hstack([np.ones((S.N, 1)), Ls]); t = (tgt - m) / s
    idx = np.arange(S.START, S.N); r = []
    for kind, prm in (('rls', {'lam': S.LAM}), ('evo', CANDS[ci])):
        pr, *_ = run_online(kind, Ls, Phis, t, 1, prm)
        r.append(np.sqrt(np.mean((y[idx] - (pr[idx - 1] * s + m)) ** 2)))
    return r[1] / r[0]

if __name__ == '__main__':
    jobs = [(n, sd, ci) for n in S.SCEN for sd in range(100, 105) for ci in range(len(CANDS))]
    with Pool(2) as p:
        R = p.map(ratio, jobs, chunksize=5)
    score = {}
    for (n, sd, ci), r in zip(jobs, R):
        score.setdefault(ci, []).append(r)
    rank = sorted(score, key=lambda c: np.mean(score[c]))
    for c in rank:
        print(CANDS[c], round(np.mean(score[c]), 4))
    json.dump(dict(best=CANDS[rank[0]], table=[(CANDS[c], float(np.mean(score[c]))) for c in rank]), open(sys.argv[1], 'w'))
