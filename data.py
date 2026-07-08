"""Return series: real (yfinance) with a GARCH(1,1) synthetic fallback.

The synthetic path is a genuine GARCH(1,1) process, so it exhibits volatility
clustering and fat tails -- the exact structure the forecasting models are meant
to exploit. That makes the offline demo a fair test of the machinery rather than
a trivial one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import Config


def _synthetic_returns(cfg: Config) -> pd.Series:
    rng = np.random.default_rng(cfg.seed)
    dates = pd.bdate_range(cfg.start, cfg.end)
    T = len(dates)

    # GARCH(1,1): sigma2_t = omega + alpha*eps_{t-1}^2 + beta*sigma2_{t-1}
    omega, alpha, beta = 2e-6, 0.08, 0.90
    sigma2 = np.empty(T)
    eps = np.empty(T)
    sigma2[0] = omega / (1 - alpha - beta)
    for t in range(T):
        if t > 0:
            sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
        eps[t] = np.sqrt(sigma2[t]) * rng.standard_t(df=7) / np.sqrt(7 / 5)
    return pd.Series(eps, index=dates, name="ret")


def _download_returns(cfg: Config) -> pd.Series:
    import yfinance as yf

    raw = yf.download(cfg.ticker, start=cfg.start, end=cfg.end,
                      auto_adjust=True, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    ret = close.pct_change().dropna()
    ret.name = "ret"
    return ret


def load_returns(cfg: Config) -> pd.Series:
    if not cfg.use_synthetic:
        try:
            r = _download_returns(cfg)
            if len(r) > 1000:
                return r
            print("[data] yfinance returned too little data; using synthetic.")
        except Exception as exc:  # noqa: BLE001
            print(f"[data] yfinance download failed ({exc!r}); using synthetic.")
    return _synthetic_returns(cfg)
