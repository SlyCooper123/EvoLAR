"""Statistical comparison of EvoLAR-X with the external baselines (Section 4.3.3).

Reads the archived forecasts only; no model is re-run.

Usage:
    python analysis_external.py RESULTS_DIR

RESULTS_DIR must contain
    real/predictions.npz                 (EvoLAR-X forecasts, keys 'CITY|h|EvoLAR-X' and 'CITY|h|obs')
    external/predictions_external.npz    (baseline forecasts, keys 'CITY|h|MODEL' and 'CITY|h|obs')
    external/metrics_external.csv        (number of replaced forecasts per city, horizon and model)

Outputs (written to RESULTS_DIR/external/):
    dm_external_by_city.csv   one row per city, horizon and baseline
    dm_external_summary.csv   one row per horizon and baseline
    numbers_external.txt      the summary printed below

Notes on interpretation
-----------------------
* Every city shares the same national consumption target; only the weather inputs differ.
  The 50 city-level tests are therefore strongly dependent and are NOT 50 independent
  replications. City counts are reported as descriptive information.
* Multiple comparisons: within each baseline and horizon, the 50 p-values are adjusted
  with Holm's procedure (family-wise error) and with Benjamini-Hochberg (false discovery rate).
* As a single summary test per baseline and horizon, the loss differential is first averaged
  over the 50 cities and one Diebold-Mariano test is applied to that averaged series.
* Those six city-averaged tests per horizon (one per baseline) form a second family of
  comparisons: their p-values are adjusted with Holm's procedure across the six baselines,
  separately for each horizon (columns avg_p_holm and avg_p_holm_without_sintra).
  Nominal and Holm-adjusted significance are both reported.
* Baseline forecasts that were non-finite or numerically extreme (|z| >= 50 on the standardized
  scale) were replaced by persistence during the run (src/external_baselines.py). Results are
  reported with and without SINTRA, the only city where replacements occurred.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

BASELINES = ['ePL', 'ePL_plus', 'exTS', 'Simpl_eTS', 'eMG', 'Online MLP']
PRETTY = {'ePL_plus': 'ePL+', 'Online MLP': 'Online MLP'}
HORIZONS = (1, 7)
ALPHA = 0.05


def dm_test(e1, e2, h):
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction (squared loss).
    Negative statistic: model 1 has the smaller loss."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    dbar = d.mean()
    g = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    v = (g[0] + 2 * sum(g[1:])) / n
    if v <= 0:
        v = g[0] / n
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    t = dbar / np.sqrt(v) * k
    return t, 2 * stats.t.sf(abs(t), n - 1)


def dm_from_diff(d, h):
    """Same test applied directly to a loss-differential series."""
    n = len(d)
    dbar = d.mean()
    g = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    v = (g[0] + 2 * sum(g[1:])) / n
    if v <= 0:
        v = g[0] / n
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    t = dbar / np.sqrt(v) * k
    return t, 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def bh(p):
    p = np.asarray(p)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 1.0
    for r in range(m - 1, -1, -1):
        i = order[r]
        run = min(run, p[i] * m / (r + 1))
        adj[i] = run
    return adj


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


def main(res):
    evo = dict(np.load(os.path.join(res, 'real', 'predictions.npz')))
    ext = dict(np.load(os.path.join(res, 'external', 'predictions_external.npz')))
    met = pd.read_csv(os.path.join(res, 'external', 'metrics_external.csv'))
    cities = sorted({k.split('|')[0] for k in ext})

    rows = []
    for h in HORIZONS:
        for c in cities:
            obs = evo[f'{c}|{h}|obs']
            if not np.allclose(obs, ext[f'{c}|{h}|obs']):
                raise ValueError(f'observations differ for {c}, h={h}')
            e_evo = obs - evo[f'{c}|{h}|EvoLAR-X']
            for b in BASELINES:
                e_b = obs - ext[f'{c}|{h}|{b}']
                t, p = dm_test(e_evo, e_b, h)
                fails = int(met[(met.city == c) & (met.h == h) & (met.model == b)].fails.iloc[0])
                rows.append(dict(city=c, h=h, baseline=PRETTY.get(b, b), rmse_evolar_x=rmse(e_evo),
                                 rmse_baseline=rmse(e_b), dm_stat=t, p_value=p, replaced=fails))
    df = pd.DataFrame(rows)
    df['p_holm'] = np.nan
    df['p_bh'] = np.nan
    for (h, b), g in df.groupby(['h', 'baseline']):
        df.loc[g.index, 'p_holm'] = holm(g.p_value.values)
        df.loc[g.index, 'p_bh'] = bh(g.p_value.values)

    summ = []
    for h in HORIZONS:
        for b in BASELINES:
            name = PRETTY.get(b, b)
            g = df[(df.h == h) & (df.baseline == name)]
            better = g.dm_stat < 0
            # single test on the city-averaged loss differential
            d_all = np.mean([(evo[f'{c}|{h}|obs'] - evo[f'{c}|{h}|EvoLAR-X']) ** 2
                             - (ext[f'{c}|{h}|obs'] - ext[f'{c}|{h}|{b}']) ** 2 for c in cities], axis=0)
            t_avg, p_avg = dm_from_diff(d_all, h)
            no_s = [c for c in cities if c != 'SINTRA']
            d_ns = np.mean([(evo[f'{c}|{h}|obs'] - evo[f'{c}|{h}|EvoLAR-X']) ** 2
                            - (ext[f'{c}|{h}|obs'] - ext[f'{c}|{h}|{b}']) ** 2 for c in no_s], axis=0)
            t_ns, p_ns = dm_from_diff(d_ns, h)
            gs = g[g.city != 'SINTRA']
            summ.append(dict(
                h=h, baseline=name,
                mean_rmse_evolar_x=g.rmse_evolar_x.mean(), mean_rmse_baseline=g.rmse_baseline.mean(),
                mean_rmse_baseline_without_sintra=gs.rmse_baseline.mean(),
                mean_rmse_evolar_x_without_sintra=gs.rmse_evolar_x.mean(),
                cities_lower_rmse=int((g.rmse_evolar_x < g.rmse_baseline).sum()),
                better_raw_p05=int((better & (g.p_value < ALPHA)).sum()),
                better_holm_p05=int((better & (g.p_holm < ALPHA)).sum()),
                better_bh_p05=int((better & (g.p_bh < ALPHA)).sum()),
                worse_raw_p05=int((~better & (g.p_value < ALPHA)).sum()),
                worse_holm_p05=int((~better & (g.p_holm < ALPHA)).sum()),
                p_range=f'{g.p_value.min():.2g}-{g.p_value.max():.2g}',
                avg_dm_stat=t_avg, avg_p_value=p_avg,
                avg_dm_stat_without_sintra=t_ns, avg_p_value_without_sintra=p_ns,
                replaced_forecasts=int(g.replaced.sum()),
                sintra_rmse_baseline=float(g[g.city == 'SINTRA'].rmse_baseline.iloc[0]),
                sintra_rmse_evolar_x=float(g[g.city == 'SINTRA'].rmse_evolar_x.iloc[0]),
                sintra_dm_stat=float(g[g.city == 'SINTRA'].dm_stat.iloc[0]),
                sintra_p_value=float(g[g.city == 'SINTRA'].p_value.iloc[0])))
    S = pd.DataFrame(summ)
    # Holm across the six baselines, separately for each horizon (city-averaged tests)
    S['avg_p_holm'] = np.nan
    S['avg_p_holm_without_sintra'] = np.nan
    for h, g in S.groupby('h'):
        S.loc[g.index, 'avg_p_holm'] = holm(g.avg_p_value.values)
        S.loc[g.index, 'avg_p_holm_without_sintra'] = holm(g.avg_p_value_without_sintra.values)

    out = os.path.join(res, 'external')
    df.to_csv(os.path.join(out, 'dm_external_by_city.csv'), index=False)
    S.to_csv(os.path.join(out, 'dm_external_summary.csv'), index=False)

    lines = ['EvoLAR-X vs external baselines (Diebold-Mariano, HLN correction, squared loss)',
             'Cities share the national target: city counts are descriptive, not independent replications.',
             f'Total replaced baseline forecasts: {int(df.replaced.sum())} '
             f'({", ".join(f"{b}: {int(df[df.baseline == b].replaced.sum())}" for b in df.baseline.unique() if df[df.baseline == b].replaced.sum())})',
             '']
    for _, r in S.iterrows():
        lines.append(
            f"h={r.h} {r.baseline:10s} RMSE {r.mean_rmse_evolar_x:.3f} vs {r.mean_rmse_baseline:.3f} "
            f"(w/o Sintra {r.mean_rmse_evolar_x_without_sintra:.3f} vs {r.mean_rmse_baseline_without_sintra:.3f}) | "
            f"lower RMSE {r.cities_lower_rmse}/50 | better p<.05 raw {r.better_raw_p05}, Holm {r.better_holm_p05}, BH {r.better_bh_p05} | "
            f"worse raw {r.worse_raw_p05}, Holm {r.worse_holm_p05} | city-avg DM t={r.avg_dm_stat:.2f} p={r.avg_p_value:.2g} "
            f"Holm(6) p={r.avg_p_holm:.2g} "
            f"(w/o Sintra t={r.avg_dm_stat_without_sintra:.2f} p={r.avg_p_value_without_sintra:.2g}, "
            f"Holm(6) p={r.avg_p_holm_without_sintra:.2g}) | replaced {r.replaced_forecasts}")
    lines.append('')
    lines.append('City-averaged DM tests, Holm-adjusted across the six baselines within each horizon (alpha = 0.05):')
    for h in HORIZONS:
        g = S[S.h == h]
        nom = ', '.join(g[g.avg_p_value < ALPHA].baseline)
        cor = ', '.join(g[g.avg_p_holm < ALPHA].baseline)
        cor_ns = ', '.join(g[g.avg_p_holm_without_sintra < ALPHA].baseline)
        lines.append(f'h={h} nominal: {nom or "none"} | Holm: {cor or "none"} | Holm w/o Sintra: {cor_ns or "none"}')
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(out, 'numbers_external.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results')
