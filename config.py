"""Configuration for the volatility-forecasting study."""
from dataclasses import dataclass


@dataclass
class Config:
    # --- Asset & sample ----------------------------------------------------
    ticker: str = "SPY"
    start: str = "2005-01-01"
    end: str = "2023-12-31"

    # --- Data source -------------------------------------------------------
    # Synthetic path simulates a GARCH(1,1) return series (real volatility
    # clustering) so HAR / GARCH / ML all have genuine structure to forecast.
    use_synthetic: bool = True
    seed: int = 11

    # --- Forecasting problem ----------------------------------------------
    horizon: int = 21            # forecast average daily variance over next month
    burn_in: int = 750           # ~3y before first live forecast
    test_stride: int = 21        # evaluate on a monthly grid of test dates
    retrain_every: int = 12      # refit the ML model every N test dates

    # --- Annualization -----------------------------------------------------
    trading_days: int = 252
