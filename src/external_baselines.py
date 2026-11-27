"""Additional baselines for the Neurocomputing version of the paper:
five established evolving fuzzy systems (ePL, ePL+, exTS, Simpl_eTS, eMG, from the
public `evolvingfuzzysystems` package) and an online neural network (MLP updated
with partial_fit). All use exactly the same regressors as EvoLAR-X and ARX-RLS
(the ARX vector Phi built by data_prep.build) and the same strictly causal protocol:
initial fit on the first WARMUP pairs, then predict at each origin and update with
each pair as soon as its h-step target is observed (delayed update).

Usage (from the src folder):
  python external_baselines.py DATA.csv.gz OUTDIR [n_proc] [--cities N]
Outputs: OUTDIR/metrics_external.csv and OUTDIR/predictions_external.npz
"""
import sys, os, time, inspect, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep import load, build, metrics, WARMUP

MODELS = ['ePL', 'ePL_plus', 'exTS', 'Simpl_eTS', 'eMG', 'Online MLP']


class ExternalAdapter:
    """Version-tolerant adapter for evolvingfuzzysystems models."""
    def __init__(self, cls):
        self.cls = cls
        self.model = cls()

    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=np.float64); y = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
        errors = []
        for yy in (y, y.reshape(-1, 1)):
            try:
                self.model.fit(X, yy); return
            except Exception as exc:
                errors.append(repr(exc))
        for seed in (2, 3, 5, 10):
            try:
                self.model = self.cls()
                ok = False
                for yy in (y[:seed], y[:seed].reshape(-1, 1)):
                    try:
                        self.model.fit(X[:seed], yy); ok = True; break
                    except Exception as exc:
                        errors.append(repr(exc))
                if not ok:
                    continue
                for i in range(seed, len(y)):
                    self.update(X[i], y[i])
                return
            except Exception as exc:
                errors.append(repr(exc))
        raise RuntimeError('fit failed: ' + ' | '.join(errors[-4:]))

    @staticmethod
    def _scalar(v):
        if isinstance(v, tuple):
            v = v[0]
        return float(np.asarray(v, dtype=np.float64).reshape(-1)[0])

    def predict(self, x):
        row = np.ascontiguousarray(x, dtype=np.float64)
        for call in (lambda: self.model.predict(row.reshape(1, -1)), lambda: self.model.predict(row.reshape(-1))):
            try:
                return self._scalar(call())
            except Exception:
                pass
        raise RuntimeError('predict failed')

    def update(self, x, y):
        X = np.ascontiguousarray(x, dtype=np.float64).reshape(1, -1)
        y1 = np.ascontiguousarray([float(y)], dtype=np.float64)
        for yy in (y1, y1.reshape(-1, 1)):
            try:
                self.model.evolve(X, yy); return
            except Exception:
                pass
        raise RuntimeError('update failed')


class OnlineMLP:
    def __init__(self):
        from sklearn.neural_network import MLPRegressor
        self.m = MLPRegressor(hidden_layer_sizes=(32, 16), learning_rate_init=1e-3, alpha=1e-4, random_state=0)
    def fit(self, X, y):
        for _ in range(200):
            self.m.partial_fit(X, y)
    def predict(self, x):
        return float(self.m.predict(np.asarray(x).reshape(1, -1))[0])
    def update(self, x, y):
        self.m.partial_fit(np.asarray(x).reshape(1, -1), [float(y)])


def make(name):
    if name == 'Online MLP':
        return OnlineMLP()
    import evolvingfuzzysystems.eFS as efs
    return ExternalAdapter(getattr(efs, name))


def run_one(model, b, h):
    Phi, tgt, ok = b['Phi'], b['target'], b['valid'] & ~np.isnan(b['target'])
    idx = np.where(ok)[0]
    origins = np.where(b['test'])[0]
    init = idx[:WARMUP]
    model.fit(Phi[init], tgt[init])
    nxt = init[-1] + 1
    pred = np.full(b['T'], np.nan)
    for t in origins:
        while nxt <= t - h:                       # targets known at time t
            if ok[nxt]:
                model.update(Phi[nxt], tgt[nxt])
            nxt += 1
        try:
            p = model.predict(Phi[t])
            pred[t] = p if np.isfinite(p) and abs(p) < 50 else np.nan
        except Exception:
            pred[t] = np.nan
    return pred


def job(args):
    data, city, h, name = args
    d = load(data); dz = d[d.zone == city]
    b = build(dz, h, True)
    te = b['test']; obs = b['y'][np.where(te)[0] + h]
    t0 = time.perf_counter()
    try:
        pr = run_one(make(name), b, h)
        p = pr[te] * b['sy'] + b['my']
        # failed steps fall back to persistence so that every model is scored on all origins
        fails = int(np.isnan(p).sum())
        p = np.where(np.isnan(p), b['y'][np.where(te)[0]], p)
        err = ''
    except Exception as exc:
        p, fails, err = np.full(te.sum(), np.nan), int(te.sum()), repr(exc)[:200]
    sec = time.perf_counter() - t0
    print(f'{city} h={h} {name}: {sec:.0f}s fails={fails} {err}', flush=True)
    return city, h, name, obs, p, fails, sec, err


if __name__ == '__main__':
    DATA, OUT = sys.argv[1], sys.argv[2]
    NP = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 2
    ncity = int(sys.argv[sys.argv.index('--cities') + 1]) if '--cities' in sys.argv else None
    os.makedirs(OUT, exist_ok=True)
    cities = sorted(load(DATA).zone.unique())
    if ncity:
        cities = cities[:ncity]
    jobs = [(DATA, c, h, m) for c in cities for h in (1, 7) for m in MODELS]
    with Pool(NP) as pool:
        res = pool.map(job, jobs, chunksize=1)
    rows, preds = [], {}
    for city, h, name, obs, p, fails, sec, err in res:
        preds[f'{city}|{h}|{name}'] = p
        preds[f'{city}|{h}|obs'] = obs
        m = metrics(obs, p) if not np.isnan(p).all() else {}
        rows.append(dict(city=city, h=h, model=name, fails=fails, seconds=round(sec, 1), error=err, **m))
    pd.DataFrame(rows).to_csv(f'{OUT}/metrics_external.csv', index=False)
    np.savez_compressed(f'{OUT}/predictions_external.npz', **preds)
    print('done', len(rows))
