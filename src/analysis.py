"""Turns results/real into every table, figure and number of Section 5.
Usage: python analysis.py RESULTS_DIR DATA.csv CODEDIR PAPER_DIR"""
import sys, json, numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, sys.argv[3])
from data_prep import load, build

RES, DATA, PAPER = sys.argv[1], sys.argv[2], sys.argv[4]
import os; os.makedirs(PAPER, exist_ok=True)
M = pd.read_csv(f'{RES}/metrics.csv'); A = pd.read_csv(f'{RES}/ablation.csv')
P = dict(np.load(f'{RES}/predictions.npz'))
I = json.load(open(f'{RES}/interpretability.json'))
cities = sorted(M[M.model == 'EvoLAR-X'].city.unique())
out = open(f'{RES}/numbers.txt', 'w')
def say(*a):
    print(*a); print(*a, file=out)
tex = lambda s: s.replace('_', r'\_')
pretty = lambda c: tex(c.title().replace('_', ' '))


def dm_test(e1, e2, h):
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction (squared loss)."""
    d = e1 ** 2 - e2 ** 2; n = len(d); dbar = d.mean()
    g = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    V = (g[0] + 2 * sum(g[1:])) / n
    if V <= 0:
        V = g[0] / n
    dm = dbar / np.sqrt(V)
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    t = dm * k
    return t, 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj


# ---------------- summary table ----------------
def agg(model, h):
    r = M[(M.model == model) & (M.h == h)]
    return r.RMSE.mean(), r.RMSE.min(), r.RMSE.max(), r.MAE.mean(), r.MAPE.mean()
rows = [('EvoLAR-X (proposed)', 'lags + weather + calendar', 'EvoLAR-X'), ('ARX-RLS', 'lags + weather + calendar', 'ARX-RLS'),
        ('Batch ARX (OLS)', 'lags + weather + calendar', 'Batch ARX'), None,
        ('EvoLAR (proposed)', 'lags', 'EvoLAR (AR)'), ('AR-RLS', 'lags', 'AR-RLS'), ('Batch AR (OLS)', 'lags', 'Batch AR'),
        ('SARIMA', 'lags', 'SARIMA'), ('Seasonal naive', 'same weekday', 'Seasonal naive'), ('Persistence', 'last value', 'Persistence')]
best = {h: min(agg(m, h)[0] for _, _, m in [r for r in rows if r]) for h in (1, 7)}
L = [r'\begin{table*}[t]', r'\centering',
     r'\caption{Summary of the Portuguese multicity experiment (evaluation period: the last 730 days, 2 October 2023 to 30 September 2025). '
     r'For the exogenous-input models (upper block), values are means over the 50 cities, with the RMSE range across cities in parentheses. '
     r'Models in the lower block use only the lagged national consumption series, which is identical for every city, so their errors are city-independent and are reported once. '
     r'Errors in GWh (MAPE in \%); best RMSE per horizon in bold.}',
     r'\label{tab:multicity_summary}', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{llcccccc}', r'\toprule',
     r'\multirow{2}{*}{Model} & \multirow{2}{*}{Inputs} & \multicolumn{3}{c}{$t+1$} & \multicolumn{3}{c}{$t+7$} \\',
     r'\cmidrule(lr){3-5} \cmidrule(lr){6-8}', r' & & RMSE & MAE & MAPE (\%) & RMSE & MAE & MAPE (\%) \\', r'\midrule']
for r in rows:
    if r is None:
        L.append(r'\midrule'); continue
    name, inp, m = r; cells = []
    for h in (1, 7):
        mu, lo, hi, mae, mape = agg(m, h)
        s = f'{mu:.3f}'; s = r'\textbf{' + s + '}' if abs(mu - best[h]) < 1e-9 else s
        if lo != hi:
            s += f' ({lo:.2f}--{hi:.2f})'
        cells += [s, f'{mae:.3f}', f'{mape:.2f}']
    L.append(f'{name} & {inp} & ' + ' & '.join(cells) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'}', r'\end{table*}']
open(f'{PAPER}/tab_summary.tex', 'w').write('\n'.join(L))
for _, _, m in [r for r in rows if r]:
    say('SUMMARY', m, [tuple(round(x, 3) for x in agg(m, h)) for h in (1, 7)])

# ---------------- city table + DM tests ----------------
dm = {}
for h in (1, 7):
    ps, ts = [], []
    for c in cities:
        o = P[f'{c}|{h}|obs']
        t, p = dm_test(o - P[f'{c}|{h}|EvoLAR-X'], o - P[f'{c}|{h}|ARX-RLS'], h)
        ts.append(t); ps.append(p)
    adj = holm(ps)
    for c, t, p, a in zip(cities, ts, ps, adj):
        dm[(c, h)] = (t, p, a)
    say(f'DM h={h}: EvoLAR-X better & significant (Holm 5%):', sum(1 for c in cities if dm[(c, h)][0] < 0 and dm[(c, h)][2] < 0.05),
        '| worse & significant:', sum(1 for c in cities if dm[(c, h)][0] > 0 and dm[(c, h)][2] < 0.05),
        '| raw p<0.05 better:', sum(1 for c in cities if dm[(c, h)][0] < 0 and dm[(c, h)][1] < 0.05),
        '| p range', round(min(ps), 3), round(max(ps), 3), '| Holm min', round(min(adj), 3))
    pb = [dm_test(P[f'{c}|{h}|obs'] - P[f'{c}|{h}|EvoLAR-X'], P[f'{c}|{h}|obs'] - P[f'{c}|{h}|Batch ARX'], h)[1] for c in cities]
    say(f'  DM vs Batch ARX h={h}: p range', round(min(pb), 3), round(max(pb), 3))
    o = P[f'{cities[0]}|{h}|obs']
    for mm in ('AR-RLS', 'Batch AR', 'SARIMA'):
        tt, pp = dm_test(o - P[f'{cities[0]}|{h}|EvoLAR (AR)'], o - P[f'{cities[0]}|{h}|{mm}'], h)
        say(f'  DM EvoLAR(AR) vs {mm} h={h}: t={tt:.2f} p={pp:.3f}')
def rm(c, h, m):
    return float(M[(M.city == c) & (M.h == h) & (M.model == m)].RMSE.iloc[0])
L = [r'\begin{table*}[!p]', r'\centering', r'\scriptsize',
     r'\caption{City-wise RMSE (GWh) of the exogenous-input models. The target is the national consumption series for every city; only the meteorological covariates differ. '
     r'$\Delta$ is the RMSE change of EvoLAR-X relative to ARX-RLS (negative favours EvoLAR-X). '
     r'$^{\ast}$: difference significant at the 5\% level under the Diebold--Mariano test with the Harvey--Leybourne--Newbold correction. Best RMSE per city and horizon in bold.}',
     r'\label{tab:multicity_cities}', r'\begin{tabular}{lcccrcccr}', r'\toprule',
     r'\multirow{2}{*}{City} & \multicolumn{4}{c}{$t+1$} & \multicolumn{4}{c}{$t+7$} \\', r'\cmidrule(lr){2-5} \cmidrule(lr){6-9}',
     r' & EvoLAR-X & ARX-RLS & Batch ARX & $\Delta$ (\%) & EvoLAR-X & ARX-RLS & Batch ARX & $\Delta$ (\%) \\', r'\midrule']
wins = {1: 0, 7: 0}; gaps = {1: [], 7: []}
for c in cities:
    cells = []
    for h in (1, 7):
        v = [rm(c, h, m) for m in ('EvoLAR-X', 'ARX-RLS', 'Batch ARX')]
        b = min(v); g = 100 * (v[0] / v[1] - 1); gaps[h].append(g); wins[h] += v[0] < v[1]
        star = r'$^{\ast}$' if dm[(c, h)][1] < 0.05 else ''
        cells += [(r'\textbf{%.3f}' % x if x == b else '%.3f' % x) for x in v] + [f'{g:+.2f}{star}']
    L.append(pretty(c) + ' & ' + ' & '.join(cells) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
open(f'{PAPER}/tab_cities.tex', 'w').write('\n'.join(L))
for h in (1, 7):
    g = np.array(gaps[h]); say(f'GAP h={h}: wins {wins[h]}/50 mean {g.mean():.2f} min {g.min():.2f} max {g.max():.2f}')
    bx = [rm(c, h, 'Batch ARX') for c in cities]; ev = [rm(c, h, 'EvoLAR-X') for c in cities]
    say(f'  EvoLAR-X < Batch ARX in {sum(e < b for e, b in zip(ev, bx))}/50; mean gap vs batch {100*np.mean(np.array(ev)/np.array(bx)-1):.2f}%')
    worst = sorted(zip(gaps[h], cities))
    say('  best gaps', [(c, round(x, 2)) for x, c in worst[:5]], 'worst', [(c, round(x, 2)) for x, c in worst[-3:]])

# ---------------- ablation ----------------
A2 = pd.concat([A, M[M.model == 'EvoLAR-X'].assign(variant='EvoLAR-X (full model)', M=[I[f'{c}|{h}']['M'] for c, h in zip(M[M.model == 'EvoLAR-X'].city, M[M.model == 'EvoLAR-X'].h)])])
order = ['EvoLAR-X (full model)', 'Geometric aggregation (original)', 'Product aggregation, original scale',
         'Without relevance weights', 'Without redundancy control']
L = [r'\begin{table}[t]', r'\centering',
     r"\caption{Ablation of EvoLAR-X (means over the 50 cities). The variant with geometric aggregation (original) is the formulation of Eq.~(\ref{eq:geometric_activation}) with the global scale $V_t/2$; the second variant keeps the original scale but uses the product aggregation. ARX-RLS is shown for reference.}",
     r'\label{tab:ablation}', r'\resizebox{\columnwidth}{!}{%', r'\begin{tabular}{lccc}', r'\toprule',
     r'Variant & RMSE $t+1$ & RMSE $t+7$ & Rules \\', r'\midrule']
for v in order:
    r = A2[A2.variant == v]
    L.append(f'{v} & {r[r.h==1].RMSE.mean():.3f} & {r[r.h==7].RMSE.mean():.3f} & {r.M.mean():.1f}' + r' \\')
    say('ABL', v, round(r[r.h == 1].RMSE.mean(), 3), round(r[r.h == 7].RMSE.mean(), 3), round(r.M.mean(), 1))
L.append(r'\midrule')
L.append(f'ARX-RLS (single global model) & {agg("ARX-RLS",1)[0]:.3f} & {agg("ARX-RLS",7)[0]:.3f} & 1.0' + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'}', r'\end{table}']
open(f'{PAPER}/tab_ablation.tex', 'w').write('\n'.join(L))

# ---------------- interpretability: aggregate ----------------
d = load(DATA)
from scipy.stats import chi2_contingency
dates = pd.to_datetime(d[d.zone == cities[0]].sort_values('date').date.to_numpy())
agg_rows = []
for h in (1, 7):
    Ms, gr, reused, new, eff, mx, ms = [], [], [], [], [], [], []
    for c in cities:
        r = I[f'{c}|{h}']
        Ms.append(r['M']); gr.append(r['growth']); reused.append(r['train_rules_reused']); new.append(len(r['rule_stats'])); ms.append(r['ms'])
        win = np.array([v['win'] for v in r['rule_stats'].values()]); eff.append(int((win / win.sum() >= 0.01).sum()))
        mx.append(max(win) / win.sum())
    agg_rows.append((h, np.mean(Ms), np.mean(gr), np.mean(reused), np.mean(new), np.mean(eff), 100 * np.mean(mx), np.mean(ms)))
    say(f'INTERP h={h}: rules {np.mean(Ms):.1f} growth {np.mean(gr):.1f} reused {np.mean(reused):.1f} distinct_in_test {np.mean(new):.1f} effective {np.mean(eff):.1f} maxshare {100*np.mean(mx):.1f}% ms {np.mean(ms):.2f}')
L = [r'\begin{table}[t]', r'\centering',
     r'\caption{Structural behaviour of EvoLAR-X. Because the antecedent is defined on the national consumption trajectory, the evolved partition is identical in every city, and the values below are common to all 50 cities. Rules: final rule-base size; Created: rule-creation events over the whole stream; Pre-test rules active: rules created before the test period that were dominant at least once in it; Distinct in test: number of different rules that existed at some point of the test period (rule creation and capacity-based removal continue online); Effective: rules dominant in at least 1\% of test days; Top share: test-day share of the most frequently dominant rule.}',
     r'\label{tab:interp_aggregate}', r'\resizebox{\columnwidth}{!}{%', r'\begin{tabular}{lccccccc}', r'\toprule',
     r'Horizon & Rules & Created & Pre-test rules active & Distinct in test & Effective & Top share (\%) & ms/step \\', r'\midrule']
for h, *v in agg_rows:
    L.append(f'$t+{h}$ & ' + ' & '.join(f'{x:.1f}' if i != 6 else f'{x:.2f}' for i, x in enumerate(v)) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'}', r'\end{table}']
open(f'{PAPER}/tab_interp_aggregate.tex', 'w').write('\n'.join(L))

def cramer(a, b_):
    ct = pd.crosstab(a, b_); chi = chi2_contingency(ct)[0]; n = ct.values.sum()
    return np.sqrt(chi / (n * (min(ct.shape) - 1)))
for h in (1, 7):
    Vd, Vs = [], []
    for c in cities:
        dzc = d[d.zone == c].sort_values('date'); bc = build(dzc, h, True); tec = np.where(bc['test'])[0]
        domc = np.array(I[f'{c}|{h}']['dom'])[tec]; dd = pd.to_datetime(dzc.date.to_numpy())[tec]
        Vd.append(cramer(domc, dd.dayofweek)); Vs.append(cramer(domc, (dd.month % 12) // 3))
    say(f"CRAMER h={h}: weekday mean {np.mean(Vd):.3f} [{min(Vd):.3f},{max(Vd):.3f}] season mean {np.mean(Vs):.3f} [{min(Vs):.3f},{max(Vs):.3f}]")

# ---------------- interpretability: per-rule table (Lisboa, t+7) ----------------
CITY, H = 'LISBOA', 7
r = I[f'{CITY}|{H}']; names = r['names']
fin = {f['id']: f for f in r['final']}
st = {int(k): v for k, v in r['rule_stats'].items()}
ntest = r['n_test']
top = sorted([k for k in st if k in fin], key=lambda k: -st[k]['win'])[:8]
pn = {'intercept': 'int.', 'tmean_c(t)': 'T$_{mean}$', 'HDD18(t)': 'HDD', 'CDD22(t)': 'CDD', 'rad_solar(t)': 'Rad',
      'sunshine_h(t)': 'Sun', 'holiday(t+h)': 'Hol$_{t+h}$', 'day_length(t+h)': 'DL$_{t+h}$'}
def pname(n):
    if n in pn: return pn[n]
    if n.startswith('y(t'): return n.replace('y(t)', '$y_t$').replace('y(t-', '$y_{t-').replace(')', '}$') if n != 'y(t)' else '$y_t$'
    if n.startswith('dow'):
        return ['Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][int(n[3]) - 1] + '$_{t+h}$'
    return tex(n)
L = [r'\begin{table*}[t]', r'\centering',
     r'\caption{The eight most frequently dominant rules of EvoLAR-X for Lisboa at $t+7$ (test period, %d days). Origin day: weekday of the forecast origin on which the rule was dominant (share of its dominant days); Born: date of creation; Support: number of states assigned to the rule; Mean act.: mean normalized activation over the test period; Dominant: share of test days on which the rule had the highest activation; RMSE$_{dom}$: forecast RMSE (GWh) on those days; $\bar{y}$-centre: mean of the lag prototype (GWh); main consequent terms: the three inputs with the largest local effect $|\beta_{i,j}|\,s_{i,j}$ (GWh), where $s_{i,j}$ is the standard deviation of input $j$ on the days on which the rule is dominant, with the sign of $\beta_{i,j}$; inputs that do not vary inside the region of the rule therefore receive no weight.}' % ntest,
     r'\label{tab:rule_interpretability}', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{rllrrrrrl}', r'\toprule',
     r'Rule & Origin day & Born & Support & Mean act. & Dominant (\%) & RMSE$_{dom}$ & $\bar{y}$-centre & Main consequent terms \\', r'\midrule']
dzL = d[d.zone == CITY].sort_values('date'); bL = build(dzL, H, True); teL = np.where(bL['test'])[0]
domL = np.array(r['dom'])[teL]; wdL = dates[teL].dayofweek
WD = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
for k in top:
    f = fin[k]; s = st[k]
    wk = pd.Series(wdL[domL == k]).value_counts(normalize=True)
    wd_txt = f"{WD[wk.index[0]]} ({100*wk.iloc[0]:.0f}\\%)" if len(wk) else '--'
    beta = np.array(f['beta'])
    Xd = bL['Phi'][teL[domL == k]] if (domL == k).sum() > 1 else bL['Phi'][teL]
    sd = Xd.std(0); eff = np.abs(beta) * sd; eff[0] = 0      # local effect size (GWh)
    idx = list(np.argsort(-eff)[:3])
    terms = ', '.join(f'{pname(names[i])} ({"+" if beta[i] > 0 else "-"}{eff[i]:.1f})' for i in idx)
    born = dates[max(f['born'] - 1, 0)].strftime('%Y-%m-%d')
    L.append(f"R{k} & {wd_txt} & {born} & {f['support']:.0f} & {s['act']/ntest:.3f} & {100*s['win']/ntest:.1f} & {np.sqrt(s['se_dom']/max(s['win'],1)):.2f} & {np.mean(f['centre']):.1f} & {terms}" + r' \\')
    say('RULE', k, born, f['support'], round(s['act'] / ntest, 3), round(100 * s['win'] / ntest, 1), round(np.sqrt(s['se_dom'] / max(s['win'], 1)), 2), round(np.mean(f['centre']), 1), terms)
L += [r'\bottomrule', r'\end{tabular}', r'}', r'\end{table*}']
open(f'{PAPER}/tab_rules.tex', 'w').write('\n'.join(L))
say('TOP8 share', round(100 * sum(st[k]['win'] for k in top) / ntest, 1), 'rules dominant at least once', len(st), 'final M', r['M'])
say('relevance weights', [round(x, 2) for x in r['w']])

RWD = {k: WD[pd.Series(wdL[domL == k]).value_counts().index[0]] for k in top}
# ---------------- figures ----------------
dz = d[d.zone == CITY].sort_values('date')
b = build(dz, H, True)
te = np.where(b['test'])[0]; tdates = dates[te + H]
obs = P[f'{CITY}|{H}|obs']; pred = P[f'{CITY}|{H}|EvoLAR-X']
dom = np.array(r['dom'])[te]
cmap = plt.get_cmap('tab10')
fig, ax = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={'height_ratios': [3, 1.3]})
ax[0].plot(tdates, obs, color='0.2', lw=0.9, label='Observed')
ax[0].plot(tdates, pred, color='tab:red', lw=0.9, alpha=0.85, label='EvoLAR-X forecast ($t+7$)')
ax[0].set_ylabel('Daily consumption (GWh)'); ax[0].legend(loc='upper right', fontsize=8, frameon=False)
ax[0].set_title('Lisboa, seven-day-ahead forecasts over the test period', fontsize=10)
for j, k in enumerate(top):
    sel = dom == k
    ax[1].scatter(tdates[sel], np.full(sel.sum(), j), s=6, color=cmap(j % 10), marker='s')
oth = ~np.isin(dom, top)
ax[1].scatter(tdates[oth], np.full(oth.sum(), len(top)), s=6, color='0.7', marker='s')
ax[1].set_yticks(range(len(top) + 1)); ax[1].set_yticklabels([f'R{k} ({RWD[k]})' for k in top] + ['other'], fontsize=7)
ax[1].set_ylabel('Dominant rule', fontsize=8); ax[1].invert_yaxis()
for a in ax:
    a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{PAPER}/fig_dominant_rules.pdf'); fig.savefig(f'{RES}/fig_dominant_rules.png', dpi=130)

# coefficient heat map of the top rules
show = [i for i, n in enumerate(names) if n != 'intercept' and not n.startswith('dow')]
B = np.array([fin[k]['beta'] for k in top])[:, show]
fig, ax = plt.subplots(figsize=(9, 3.0))
vm = np.percentile(np.abs(B), 98)
im = ax.imshow(B, cmap='RdBu_r', vmin=-vm, vmax=vm, aspect='auto')
ax.set_yticks(range(len(top))); ax.set_yticklabels([f'R{k} ({RWD[k]})' for k in top], fontsize=7)
NICE = {'tmean_c(t)': 'T$_{mean}$', 'HDD18(t)': 'HDD', 'CDD22(t)': 'CDD', 'rad_solar(t)': 'radiation',
        'sunshine_h(t)': 'sunshine', 'holiday(t+h)': 'holiday$_{t+h}$', 'day_length(t+h)': 'day length$_{t+h}$', 'y(t)': '$y_t$'}
lab = [NICE.get(n, n.replace('y(t-', '$y_{t-').replace(')', '}$')) for n in np.array(names)[show]]
ax.set_xticks(range(len(show))); ax.set_xticklabels(lab, rotation=60, fontsize=7, ha='right')
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label('GWh per s.d. (holiday: per day)', fontsize=7); cb.ax.tick_params(labelsize=6)
ax.set_title('Local consequent coefficients of the eight most frequently dominant rules (Lisboa, $t+7$; weekday dummies omitted)', fontsize=9)
fig.tight_layout(); fig.savefig(f'{PAPER}/fig_rule_coefficients.pdf'); fig.savefig(f'{RES}/fig_rule_coefficients.png', dpi=130)
out.close()
print('analysis done')
