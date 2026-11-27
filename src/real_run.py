"""Portuguese multicity experiment: all models, both horizons, predictions saved for testing.
Usage: python real_run.py DATA.csv OUTDIR CODEDIR CONFIG.json [n_proc]"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
warnings.filterwarnings('ignore')
sys.path.insert(0, sys.argv[3])
from data_prep import load, build, metrics, TEST_DAYS
from evolar import run_online
from statsmodels.tsa.statespace.sarimax import SARIMAX

DATA, OUT, CFG = sys.argv[1], sys.argv[2], json.load(open(sys.argv[4]))
NP = int(sys.argv[5]) if len(sys.argv) > 5 else 2
REFIT = 30
os.makedirs(OUT, exist_ok=True)
d = load(DATA)
CITIES = sorted(d.zone.unique())
EVO, LAM_RLS = CFG['evolar'], CFG['rls']['lam']
ABL = {'Geometric aggregation (original)': dict(EVO, agg='geo', scale='paper'),
       'Without relevance weights': dict(EVO, use_weights=False),
       'Product aggregation, original scale': dict(EVO, scale='paper'),
       'Without redundancy control': dict(EVO, tau_S=1.01)}


def batch_ols(b, h):
    """Direct h-step OLS on the same regressors, refitted every REFIT days on an expanding window."""
    T = b['T']; Phi, tgt = b['Phi'], b['target']
    pred = np.full(T, np.nan)
    origins = np.where(b['test'])[0]
    for k in range(0, len(origins), REFIT):
        o = origins[k:k + REFIT]
        tr = np.arange(b['valid'].argmax(), o[0] - h + 1)      # pairs whose target is known at o[0]
        tr = tr[~np.isnan(tgt[tr])]
        beta, *_ = np.linalg.lstsq(Phi[tr], tgt[tr], rcond=None)
        pred[o] = Phi[o] @ beta
    return pred


def sarima(y, origins, h):
    """SARIMA(1,1,0)(1,1,1)_7 (configuration retained in the preceding study), iterated h-step forecasts,
    parameters refitted every REFIT days; state filtered with fixed parameters in between."""
    pred = np.full(len(y), np.nan)
    for k in range(0, len(origins), REFIT):
        o = origins[k:k + REFIT]
        mod = SARIMAX(y[:o[0] + 1], order=(1, 1, 0), seasonal_order=(1, 1, 1, 7))
        res = mod.fit(disp=False, maxiter=200)
        for t in o:
            r2 = res.apply(y[:t + 1]) if t > o[0] else res
            pred[t] = r2.forecast(h)[-1]
    return pred


def job(args):
    city, h, part = args
    dz = d[d.zone == city]
    rec = {}
    if part == 'city':
        b = build(dz, h, True)
        te = b['test']; obs = b['y'][np.where(te)[0] + h]
        back = lambda p: p[te] * b['sy'] + b['my']
        logs = {'ids': [], 'gb': [], 't': []}
        def hook(t, ids, gb):
            if te[t]:
                logs['t'].append(t); logs['ids'].append(ids); logs['gb'].append(gb.copy())
        t0 = time.perf_counter()
        pr, m, R, dom = run_online('evo', b['Xant'], b['Phi'], b['target'], h, EVO, log=hook)
        rec['EvoLAR-X'] = back(pr); ms = (time.perf_counter() - t0) / b['T'] * 1000
        pr2, *_ = run_online('rls', b['Xant'], b['Phi'], b['target'], h, {'lam': LAM_RLS})
        rec['ARX-RLS'] = back(pr2)
        rec['Batch ARX'] = back(batch_ols(b, h))
        abl = {}
        for name, prm in ABL.items():
            pa, ma, *_ = run_online('evo', b['Xant'], b['Phi'], b['target'], h, prm)
            abl[name] = (back(pa), ma.M)
        # interpretability record (test period)
        test_idx = np.where(te)[0]
        rule_stats = {}
        for t, ids, gb in zip(logs['t'], logs['ids'], logs['gb']):
            j = int(np.argmax(gb)); rid = ids[j]
            e = obs[np.searchsorted(test_idx, t)] - (pr[t] * b['sy'] + b['my'])
            for rr, g in zip(ids, gb):
                st = rule_stats.setdefault(rr, dict(act=0.0, win=0, se_dom=0.0, n=0))
                st['act'] += g
            st = rule_stats[rid]; st['win'] += 1; st['se_dom'] += e * e
        final = []
        for i, rid in enumerate(m.ids):
            final.append(dict(id=rid, born=int(m.born[i]), support=float(m.n[i]),
                              beta=(m.experts[i].beta * b['sy']).tolist(),   # GWh per s.d. of input
                              centre=(m.C[i] * b['sy'] + b['my']).tolist()))
        interp = dict(rule_stats={str(k): v for k, v in rule_stats.items()}, final=final,
                      names=b['names'], n_test=int(te.sum()), M=m.M, growth=m.growth_events,
                      train_rules_reused=len([r for r in m.ids if m.born[m.ids.index(r)] <= test_idx[0]
                                              and str(r) in {str(k) for k in rule_stats}]),
                      new_in_test=int(sum(1 for bb in m.born if bb > test_idx[0])),
                      rules_t=R[te].tolist(), dom=dom.tolist(), w=m.w.tolist(), ms=ms,
                      w_names=[f'y(t-{j})' if j else 'y(t)' for j in range(b['Xant'].shape[1])])
        return city, h, part, obs, rec, abl, interp
    else:   # city-independent models (national target, lags only)
        b = build(dz, h, False)
        te = b['test']; obs = b['y'][np.where(te)[0] + h]
        back = lambda p: p[te] * b['sy'] + b['my']
        pr, m, *_ = run_online('evo', b['Xant'], b['Phi'], b['target'], h, EVO)
        rec['EvoLAR (AR)'] = back(pr)
        pr2, *_ = run_online('rls', b['Xant'], b['Phi'], b['target'], h, {'lam': LAM_RLS})
        rec['AR-RLS'] = back(pr2)
        rec['Batch AR'] = back(batch_ols(b, h))
        y = b['y']; o = np.where(te)[0]
        rec['SARIMA'] = sarima(y, o, h)[o]
        rec['Persistence'] = y[o]
        rec['Seasonal naive'] = y[o + h - 7]
        return city, h, part, obs, rec, {}, {'M': m.M}


if __name__ == '__main__':
    jobs = [(c, h, 'city') for c in CITIES for h in (1, 7)] + [(CITIES[0], h, 'national') for h in (1, 7)]
    with Pool(NP) as pool:
        res = pool.map(job, jobs, chunksize=1)
    rows, preds, ablr, interps = [], {}, [], {}
    for city, h, part, obs, rec, abl, interp in res:
        preds[(city, h, 'obs')] = obs
        for k, v in rec.items():
            preds[(city, h, k)] = v
            rows.append(dict(city=city if part == 'city' else 'ALL (national)', h=h, model=k, **metrics(obs, v)))
        for k, (v, M) in abl.items():
            ablr.append(dict(city=city, h=h, variant=k, M=M, **metrics(obs, v)))
        if part == 'city':
            interps[f'{city}|{h}'] = interp
    pd.DataFrame(rows).to_csv(f'{OUT}/metrics.csv', index=False)
    pd.DataFrame(ablr).to_csv(f'{OUT}/ablation.csv', index=False)
    np.savez_compressed(f'{OUT}/predictions.npz', **{'|'.join(map(str, k)): v for k, v in preds.items()})
    json.dump(interps, open(f'{OUT}/interpretability.json', 'w'))
    print('done', len(rows))
