"""Three forecasters, all predicting average daily variance over the horizon.

* HARModel   -- Corsi (2009) HAR-RV: OLS on daily/weekly/monthly RV. The classic
                cheap baseline that is famously hard to beat.
* garch_forecast -- GARCH(1,1) with Student-t innovations via the `arch` package.
* LGBModel   -- gradient-boosted trees on the HAR components plus extras; the
                "can ML add anything over HAR?" contender.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from realized_vol import FEATURES

VAR_FLOOR = 1e-8  # keep forecasts strictly positive for QLIKE's log term


class HARModel:
    cols = ["rv_d", "rv_w", "rv_m"]

    def fit(self, train: pd.DataFrame):
        X = np.column_stack([np.ones(len(train)), train[self.cols].values])
        y = train["target_var"].values
        self.beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        X = np.column_stack([np.ones(len(rows)), rows[self.cols].values])
        return np.maximum(X @ self.beta, VAR_FLOOR)


class LGBModel:
    def fit(self, train: pd.DataFrame):
        try:
            from lightgbm import LGBMRegressor
            self.m = LGBMRegressor(
                n_estimators=300, learning_rate=0.03, max_depth=3,
                subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
                reg_lambda=1.0, random_state=0, n_jobs=-1, verbose=-1,
            )
        except Exception:  # noqa: BLE001
            from sklearn.ensemble import HistGradientBoostingRegressor
            self.m = HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.03, max_depth=3, random_state=0,
            )
        self.m.fit(train[FEATURES], train["target_var"].values)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return np.maximum(self.m.predict(rows[FEATURES]), VAR_FLOOR)


def garch_forecast(returns: pd.Series, horizon: int) -> float:
    """Fit GARCH(1,1)-t on returns up to now, return avg daily variance forecast
    over the next `horizon` days (in decimal^2 units)."""
    from arch import arch_model

    r = returns.dropna() * 100.0  # arch prefers percentage returns
    am = arch_model(r, mean="Constant", vol="Garch", p=1, q=1, dist="t")
    res = am.fit(disp="off", show_warning=False)
    fc = res.forecast(horizon=horizon, reindex=False)
    var_path = fc.variance.values[-1]          # per-horizon var of 100*r
    return float(max(var_path.mean() / 1e4, VAR_FLOOR))  # back to decimal^2
