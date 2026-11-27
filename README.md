# EvoLAR: Evolving Fuzzy Local Autoregressive Experts

Code, data and results for *"EvoLAR: Evolving Fuzzy Local Autoregressive Experts for Interpretable Online Electricity-Demand Forecasting"* (P. I. Catarro, P. V. de Campos Souza, NOVA IMS).

## Contents

```
src/
  evolar.py       EvoLAR model (and the global RLS baseline) + prequential runner
  data_prep.py    leakage-free feature construction (lags, weather at origin, calendar of target day,
                  Portuguese public holidays rebuilt from the official calendar)
  val_grid.py     hyperparameter selection on the validation period (energy data)
  real_run.py     energy experiment: 50 municipalities x {t+1, t+7}, all models, ablation, rule logs
  analysis.py     every table/figure/number of Section 4.3-4.4 (+ Diebold-Mariano tests)
  syn_select.py   hyperparameter selection for the synthetic benchmark (validation seeds 100-104)
  synthetic.py    synthetic benchmark (test seeds 0-9)
  syn_table.py    synthetic results table
data/dataset_meteo_com_consumo.csv.gz   municipality-day panel, 2015-01-01 .. 2025-09-30
results/                                outputs used in the paper
```

## Reproduce (Windows, cmd)

```
cd EvoLAR
py -3 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

:: 1) validation (optional: the selected configuration is already in results\final_cfg.json)
python src\val_grid.py data\dataset_meteo_com_consumo.csv.gz results\val_grid.json src
set GRID=stage2
python src\val_grid.py data\dataset_meteo_com_consumo.csv.gz results\val_grid_stage2.json src
set GRID=

:: 2) energy experiment (~15-40 min) and tables/figures
python src\real_run.py data\dataset_meteo_com_consumo.csv.gz results\real src results\final_cfg.json 2
python src\analysis.py results\real data\dataset_meteo_com_consumo.csv.gz src results\tables

:: 3) synthetic benchmark
python src\syn_select.py results\syn_select.json src
set SYN_CFG=results\syn_select.json
python src\synthetic.py results\synthetic.json 2
python src\syn_table.py results\synthetic.json results\syn_select.json results\tables\tab_synthetic.tex
```

The last argument of `real_run.py` and `synthetic.py` is the number of parallel processes.
Linux/macOS: use `/` instead of `\` and `export VAR=value` instead of `set VAR=value`.

## Notes

- The response variable is the **national** daily consumption series for every municipality;
  only the meteorological covariates differ (see Section 4.3.1 of the paper).
- The `is_holiday` column of the source file is zero for every day; holidays are rebuilt in
  `data_prep.py` with the `holidays` package (Portugal, including the 2013-2015 suspensions).
- Test period: the last 730 target days (2023-10-02 .. 2025-09-30); validation: the 730 days before.

## Additional baselines (evolving fuzzy systems and online MLP)
```
pip install evolvingfuzzysystems
cd src
python external_baselines.py ..\data\dataset_meteo_com_consumo.csv.gz ..\results\external 6 --cities 2
python external_baselines.py ..\data\dataset_meteo_com_consumo.csv.gz ..\results\external 6
```
The first command is a quick test on 2 municipalities; the second runs all 50.
Outputs: `results/external/metrics_external.csv` and `results/external/predictions_external.npz`.
