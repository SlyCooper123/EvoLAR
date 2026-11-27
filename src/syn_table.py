"""LaTeX table and numbers for the synthetic benchmark. Usage: python syn_table.py synthetic.json syn_select.json OUT.tex"""
import sys, json, numpy as np
from scipy.stats import wilcoxon
R = json.load(open(sys.argv[1])); sel = json.load(open(sys.argv[2]))['best']
SC = ['Stationary', 'Mean shift', 'AR dynamics shift', 'Gradual AR drift', 'ABAB', 'ABCA', 'SETAR']
MO = ['Persistence', 'AR-RLS', 'AutoReg', 'ARIMA', 'EvoLAR (original)', 'EvoLAR']
L = [r'\begin{table*}[t]', r'\centering',
     r'\caption{Synthetic one-step-ahead forecasting results (RMSE, mean $\pm$ standard deviation over ten realizations; test seeds disjoint from the validation seeds used for hyperparameter selection). '
     r'EvoLAR (original) uses the geometric aggregation of Eq.~(\ref{eq:geometric_activation}) and the global scale $V_t/2$. '
     r'Best mean per scenario in bold; $^{\dagger}$: EvoLAR differs from AR-RLS under a two-sided Wilcoxon signed-rank test over the ten realizations (5\% level). Rightmost columns: relative RMSE change of EvoLAR with respect to AR-RLS and number of realizations in which EvoLAR is better.}',
     r'\label{tab:synthetic_results}', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{lcccccccc}', r'\toprule',
     r'Scenario & Persistence & AR-RLS & AutoReg & ARIMA & EvoLAR (orig.) & EvoLAR & $\Delta$ vs AR-RLS (\%) & Wins \\', r'\midrule']
ms = {m: [] for m in MO}
for sc in SC:
    rows = [o for n, s, o in R if n == sc]
    val = {m: np.array([o[m]['RMSE'] for o in rows]) for m in MO}
    for m in MO:
        ms[m].append(np.mean([o[m]['ms'] for o in rows]))
    best = min(val[m].mean() for m in MO)
    p = wilcoxon(val['EvoLAR'], val['AR-RLS']).pvalue
    cells = []
    for m in MO:
        s = f"{val[m].mean():.3f}\\,$\\pm$\\,{val[m].std():.3f}"
        if abs(val[m].mean() - best) < 1e-12:
            s = r'\textbf{' + s + '}'
        cells.append(s)
    d = 100 * (val['EvoLAR'].mean() / val['AR-RLS'].mean() - 1)
    w = int((val['EvoLAR'] < val['AR-RLS']).sum())
    dag = r'$^{\dagger}$' if p < 0.05 else ''
    L.append(f'{sc} & ' + ' & '.join(cells) + f' & {d:+.2f}{dag} & {w}/10' + r' \\')
    print(sc, {m: round(val[m].mean(), 3) for m in MO}, 'delta', round(d, 2), 'wins', w, 'p', round(p, 4),
          'rules', np.mean([o['_rules'] for o in rows]))
L += [r'\bottomrule', r'\end{tabular}', r'}', r'\end{table*}']
open(sys.argv[3], 'w').write('\n'.join(L))
print('selected', sel)
print('ms per step', {m: round(np.mean(v), 3) for m, v in ms.items()})
