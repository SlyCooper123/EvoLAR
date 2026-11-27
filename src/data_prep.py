"""Feature construction for the Portuguese multicity experiment (leakage-free)."""
import numpy as np
import pandas as pd
import holidays

P_LAGS = 14          # two weekly cycles of autoregressive memory
WARMUP = 365         # standardization statistics are estimated on the first year only
TEST_DAYS = 730      # evaluation period: last 730 target days
WEATHER = ['tmean_c', 'HDD18', 'CDD22', 'rad_solar', 'sunshine_h']


def load(path):
    d = pd.read_csv(path)
    d = d.dropna(subset=['consumo_gwh']).copy()
    d['date'] = pd.to_datetime(d['date'])
    d['sunshine_h'] = d['sunshine_sec'] / 3600.0
    # The 'is_holiday' column of the source file is zero for every day; national
    # Portuguese public holidays are therefore rebuilt from the official calendar.
    years = range(d['date'].dt.year.min(), d['date'].dt.year.max() + 2)
    hol = holidays.Portugal(years=years)
    d['is_holiday'] = d['date'].dt.date.map(lambda x: x in hol).astype(int)
    return d.sort_values(['zone', 'date'])


def build(dz, h, exog=True):
    """dz: rows of one zone sorted by date. Returns dict with arrays aligned on origin t."""
    y = dz['consumo_gwh'].to_numpy(float)
    T = len(y)
    my, sy = y[:WARMUP].mean(), y[:WARMUP].std()
    z = (y - my) / sy
    # antecedent / AR state at origin t: [z_t, ..., z_{t-p+1}]
    lag = np.full((T, P_LAGS), np.nan)
    for j in range(P_LAGS):
        lag[j:, j] = z[:T - j]
    target = np.full(T, np.nan)
    target[:T - h] = z[h:]
    cols = [np.ones(T)[:, None], lag]
    names = ['intercept'] + [f'y(t-{j})' if j else 'y(t)' for j in range(P_LAGS)]
    if exog:
        W = dz[WEATHER].to_numpy(float)                       # weather observed at origin t
        Wm, Ws = W[:WARMUP].mean(0), W[:WARMUP].std(0) + 1e-9
        cols.append((W - Wm) / Ws); names += [f'{c}(t)' for c in WEATHER]
        # calendar and astronomical information of the target day t+h (known in advance)
        dow = dz['dow'].to_numpy(int); hol = dz['is_holiday'].to_numpy(float)
        dl = dz['day_length_hours'].to_numpy(float)
        dow_h = np.full(T, -1); hol_h = np.zeros(T); dl_h = np.full(T, np.nan)
        dow_h[:T - h] = dow[h:]; hol_h[:T - h] = hol[h:]; dl_h[:T - h] = dl[h:]
        # last h rows: calendar is still known deterministically
        last_dates = dz['date'].iloc[-h:] + pd.Timedelta(days=h)
        dow_h[T - h:] = last_dates.dt.dayofweek.to_numpy()
        _hol = holidays.Portugal(years=range(2015, 2027))
        hol_h[T - h:] = [float(x.date() in _hol) for x in last_dates]
        dl_h[T - h:] = dl[T - h:]
        D = np.zeros((T, 6))
        for k in range(1, 7):
            D[:, k - 1] = (dow_h == k)
        cols += [D, hol_h[:, None], ((dl_h - dl[:WARMUP].mean()) / dl[:WARMUP].std())[:, None]]
        names += [f'dow{k}(t+h)' for k in range(1, 7)] + ['holiday(t+h)', 'day_length(t+h)']
    Phi = np.hstack(cols)
    valid = ~np.isnan(lag).any(1)
    Phi[~valid] = 0.0
    Xant = np.where(np.isnan(lag), 0.0, lag)
    # evaluation origins: those whose target lies in the last TEST_DAYS days
    tgt_idx = np.arange(T) + h
    test = (tgt_idx >= T - TEST_DAYS) & (tgt_idx < T)
    return dict(y=y, my=my, sy=sy, Xant=Xant, Phi=Phi, target=target, valid=valid,
                test=test, names=names, dates=dz['date'].to_numpy(), T=T)


def metrics(obs, pred):
    e = obs - pred
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                MAPE=float(100 * np.mean(np.abs(e / obs))))
