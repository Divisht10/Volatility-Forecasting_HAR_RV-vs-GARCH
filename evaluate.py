"""Walk-forward evaluation and volatility-forecast loss functions.

All three models are evaluated on the *same* monthly grid of test dates, each
trained only on data available at that date. Losses are the ones the volatility
literature actually uses:

* RMSE(vol)  -- error in annualized volatility units (interpretable).
* QLIKE      -- RV/f - log(RV/f) - 1, a loss that is robust to the noise in the
                realized-variance proxy (Patton, 2011). Lower is better.
* MZ R^2     -- Mincer-Zarnowitz: regress realized variance on the forecast; the
                R^2 (and ideally slope ~ 1) says how much variation is captured.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import Config
from realized_vol import build_table
from models import HARModel, LGBModel, garch_forecast


def qlike(realized_var: np.ndarray, forecast_var: np.ndarray) -> float:
    ratio = realized_var / forecast_var
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def rmse_vol(realized_var: np.ndarray, forecast_var: np.ndarray, ann: int) -> float:
    rv_vol = np.sqrt(realized_var * ann)
    fc_vol = np.sqrt(forecast_var * ann)
    return float(np.sqrt(np.mean((rv_vol - fc_vol) ** 2)))


def mz_r2(realized_var: np.ndarray, forecast_var: np.ndarray) -> float:
    X = np.column_stack([np.ones_like(forecast_var), forecast_var])
    beta, *_ = np.linalg.lstsq(X, realized_var, rcond=None)
    pred = X @ beta
    ss_res = np.sum((realized_var - pred) ** 2)
    ss_tot = np.sum((realized_var - realized_var.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def run_walk_forward(returns: pd.Series, cfg: Config) -> pd.DataFrame:
    table = build_table(returns, cfg.horizon)
    dates = table.index
    test_idx = range(cfg.burn_in, len(dates) - cfg.horizon, cfg.test_stride)

    records = []
    lgb = None
    steps_since_fit = 10**9

    for count, i in enumerate(test_idx):
        d = dates[i]
        train = table.iloc[:i]                 # strictly past
        row = table.iloc[[i]]                  # current features
        realized = float(table["target_var"].iloc[i])

        # HAR: cheap, refit every step.
        har_pred = float(HARModel().fit(train).predict(row)[0])

        # LGB: refit periodically.
        if lgb is None or steps_since_fit >= cfg.retrain_every:
            lgb = LGBModel().fit(train)
            steps_since_fit = 0
        else:
            steps_since_fit += 1
        lgb_pred = float(lgb.predict(row)[0])

        # GARCH: fit on the return history up to this date.
        garch_pred = garch_forecast(returns.loc[:d], cfg.horizon)

        records.append({
            "date": d, "realized": realized,
            "HAR": har_pred, "GARCH": garch_pred, "LGB": lgb_pred,
        })
        if count % 25 == 0:
            print(f"[eval] {count+1} test dates processed ({d.date()})")

    return pd.DataFrame(records).set_index("date")


def score(results: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rv = results["realized"].values
    rows = {}
    for name in ["HAR", "GARCH", "LGB"]:
        fc = results[name].values
        rows[name] = {
            "QLIKE": qlike(rv, fc),
            "RMSE_vol": rmse_vol(rv, fc, cfg.trading_days),
            "MZ_R2": mz_r2(rv, fc),
        }
    return pd.DataFrame(rows).T
