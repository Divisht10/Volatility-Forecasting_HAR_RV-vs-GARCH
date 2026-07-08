"""End-to-end driver for the volatility-forecasting study.

    python run.py            # synthetic GARCH data, runs anywhere
    python run.py --real     # live yfinance pull

Prints the model comparison table and saves forecast-vs-realized volatility PNG.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import Config
from data import load_returns
from evaluate import run_walk_forward, score


def main(real: bool):
    cfg = Config()
    if real:
        cfg.use_synthetic = False

    returns = load_returns(cfg)
    print(f"[run] {len(returns)} daily returns for {cfg.ticker if not cfg.use_synthetic else 'SYNTH'}")

    results = run_walk_forward(returns, cfg)
    table = score(results, cfg)

    print("\n=== Volatility-forecast comparison (lower QLIKE/RMSE better, higher R2 better) ===")
    print(table.round(4).to_string())

    best = table["QLIKE"].idxmin()
    print(f"\n[run] best model by QLIKE: {best}")

    # --- Figure: annualized realized vs forecast volatility ----------------
    ann = cfg.trading_days
    to_vol = lambda v: np.sqrt(v * ann)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(results.index, to_vol(results["realized"]), color="k", lw=1.8, label="realized")
    for name, c in [("HAR", "C0"), ("GARCH", "C1"), ("LGB", "C2")]:
        ax.plot(results.index, to_vol(results[name]), c, lw=1.0, alpha=0.8, label=name)
    ax.set_title("Forecast vs realized annualized volatility (out-of-sample)")
    ax.set_ylabel("annualized volatility")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("vol_results.png", dpi=120)
    print("[run] saved vol_results.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="use yfinance instead of synthetic data")
    main(ap.parse_args().real)
