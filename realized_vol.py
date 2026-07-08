"""Realized-variance target and HAR-RV features (Corsi, 2009).

Working in *variance* space keeps GARCH, HAR, and the ML model directly
comparable; we convert to annualized volatility only for reporting.

Target: the average daily realized variance over the next `horizon` days,
i.e. mean(r^2) over (t+1 .. t+horizon). With only daily data, r_t^2 is the
standard (noisy) proxy for a day's realized variance.

HAR features: the daily, weekly, and monthly realized-variance components that
make the Heterogeneous AutoRegressive model such a strong, cheap baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["rv_d", "rv_w", "rv_m", "rv_q", "abs_ret"]


def build_table(returns: pd.Series, horizon: int) -> pd.DataFrame:
    rv_d = returns ** 2  # daily realized-variance proxy

    df = pd.DataFrame(index=returns.index)
    df["rv_d"] = rv_d
    df["rv_w"] = rv_d.rolling(5).mean()      # weekly component
    df["rv_m"] = rv_d.rolling(22).mean()     # monthly component
    df["rv_q"] = rv_d.rolling(66).mean()     # quarterly component (extra for ML)
    df["abs_ret"] = returns.abs()

    # Target: mean daily variance over the NEXT `horizon` days (no overlap leak
    # into the features, which are all trailing).
    df["target_var"] = rv_d.rolling(horizon).mean().shift(-horizon)

    return df.dropna()
