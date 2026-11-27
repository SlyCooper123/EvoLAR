"""Controlled synthetic benchmark (one-step-ahead, prequential / periodic refit)."""
import sys, time, json, warnings
import numpy as np
from multiprocessing import Pool
warnings.filterwarnings("ignore")
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from evolar import run_online

N, P, LAM, MMAX, REFIT, START = 2200, 24, 0.999, 48, 192, 500
# EvoLAR hyperparameters: selected on validation seeds 100-104 (syn_select.py)
import os, json as _json
_sel = os.environ.get('SYN_CFG')
EVO = _json.load(open(_sel))['best'] if _sel else dict(kappa=1.5, rho=1.0, lam=LAM, M_max=MMAX)
A, B, C = (0.7, -0.2), (-0.5, 0.2), (0.3, 0.5)
SCEN = ['Stationary', 'Mean shift', 'AR dynamics shift', 'Gradual AR drift', 'ABAB', 'ABCA', 'SETAR']


def generate(name, seed):
    r = np.random.default_rng(seed)
    e = r.normal(0, 1, N + 200)
    x = np.zeros(N + 200)
    for t in range(2, N + 200):
        k = t - 200
        if name in ('Stationary', 'Mean shift'):
            ph = A
        elif name == 'AR dynamics shift':
            ph = A if k < N // 2 else B
        elif name == 'Gradual AR drift':
            a = min(max(k / N, 0), 1); ph = tuple((1 - a) * np.array(A) + a * np.array(B))
        elif name == 'ABAB':
            ph = (A, B)[(max(k, 0) // (N // 4)) % 2]
        elif name == 'ABCA':
            ph = (A, B, C, A)[min(max(k, 0) // (N // 4), 3)]
        elif name == 'SETAR':
            ph = A if x[t - 1] > 0 else B
        x[t] = ph[0] * x[t - 1] + ph[1] * x[t - 2] + e[t]
    y = x[200:]
    if name == 'Mean shift':
        y = y + np.where(np.arange(N) >= N // 2, 3.0, 0.0)
    return y


def embed(y):
    T = len(y)
    L = np.zeros((T, P))
    for j in range(P):
        L[j:, j] = y[:T - j]
    tgt = np.full(T, np.nan); tgt[:-1] = y[1:]
    return L, np.hstack([np.ones((T, 1)), L]), tgt


def batch_preds(y, kind):
    """One-step forecasts for targets START..N-1, parameters refitted every REFIT obs."""
    out = np.full(N, np.nan); cost = []
    for s in range(START, N, REFIT):
        e = min(s + REFIT, N)
        t0 = time.perf_counter()
        if kind == 'AutoReg':
            par = AutoReg(y[:s], lags=P).fit().params
            for t in range(s, e):
                out[t] = par[0] + par[1:] @ y[t - 1::-1][:P]
        else:
            res = ARIMA(y[:s], order=(2, 0, 1)).fit()
            res2 = res.apply(y[:e])
            out[s:e] = res2.predict(start=s, end=e - 1)
        cost.append((time.perf_counter() - t0) / (e - s))
    return out, float(np.mean(cost) * 1000)


def one(args):
    name, seed = args
    y = generate(name, seed)
    L, Phi, tgt = embed(y)
    # inputs are standardized with statistics of the first START observations (no leakage)
    m, s = y[:START].mean(), y[:START].std()
    Ls, Phis, tgts = (L - m) / s, np.hstack([np.ones((N, 1)), (L - m) / s]), (tgt - m) / s
    res = {}
    idx = np.arange(START, N)                      # targets evaluated
    obs = y[idx]
    res['Persistence'] = (y[idx - 1], 0.0)
    for kind, lab, prm in (('rls', 'AR-RLS', {'lam': LAM}),
                           ('evo', 'EvoLAR (original)', dict(EVO, agg='geo', scale='paper')),
                           ('evo', 'EvoLAR', EVO)):
        t0 = time.perf_counter()
        pr, mod, _, _ = run_online(kind, Ls, Phis, tgts, 1, prm)
        ms = (time.perf_counter() - t0) / N * 1000
        res[lab] = (pr[idx - 1] * s + m, ms)
        if lab == 'EvoLAR':
            rules = mod.M
    for kind in ('AutoReg', 'ARIMA'):
        pr, ms = batch_preds(y, kind); res[kind] = (pr[idx], ms)
    out = {k: dict(RMSE=float(np.sqrt(np.mean((obs - v[0]) ** 2))),
                   MAE=float(np.mean(np.abs(obs - v[0]))), ms=v[1]) for k, v in res.items()}
    out['_rules'] = rules
    return name, seed, out


if __name__ == '__main__':
    jobs = [(n, s) for n in SCEN for s in range(10)]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
        R = pool.map(one, jobs)
    json.dump(R, open(sys.argv[1], 'w'))
    print('done', len(R))
