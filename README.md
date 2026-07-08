# Volatility Forecasting — HAR-RV vs GARCH vs Gradient Boosting

Volatility is far more forecastable than returns, and it is what risk,
derivatives pricing, and portfolio construction actually run on — which makes it
a smarter systematic-quant project than yet another return predictor. This study
forecasts one-month-ahead realized volatility with three models and grades them
on the losses the literature actually uses.

## The models

| Model | What it is | Why it's here |
|-------|-----------|---------------|
| **HAR-RV** | Corsi (2009) OLS on daily/weekly/monthly realized variance | The cheap, famously hard-to-beat baseline |
| **GARCH(1,1)-t** | Conditional-variance recursion (`arch`) | The classic econometric workhorse |
| **LightGBM** | GBM on HAR components + extras | "Does ML add anything over HAR?" |

## What it does

```
returns ─▶ realized-variance target + HAR features ─▶ walk-forward fit ─▶ QLIKE / RMSE / MZ-R²
```

- **Target** (`realized_vol.py`): average daily realized variance over the *next*
  21 days. Everything is in variance space so the three models are directly
  comparable; reporting is in annualized volatility.
- **Walk-forward** (`evaluate.py`): all models evaluated on the same monthly grid
  of test dates, each trained only on data available at that date. GARCH and HAR
  refit at every date; the ML model refits periodically.
- **Losses**: **QLIKE** (robust to realized-variance proxy noise), **RMSE** in
  annualized-vol units, and **Mincer-Zarnowitz R²** (regress realized on
  forecast).

## Run

```bash
pip install -r requirements.txt
python run.py           # synthetic GARCH data, runs anywhere
python run.py --real    # live yfinance pull (default ticker SPY)
```

Prints the comparison table and writes `vol_results.png`.

## The interview story

- **Why volatility?** It's persistent and mean-reverting — genuinely
  forecastable — and it's the input to VaR, option pricing, and risk parity. This
  signals you know where ML actually has an edge in markets.
- **Why QLIKE and not just RMSE?** Realized variance is a *noisy proxy* for true
  variance; QLIKE and MSE are the two losses proven robust to that noise (Patton
  2011). Reaching for QLIKE tells a quant you understand the measurement problem.
- **Why HAR as the baseline?** Because it usually wins, and being able to say
  "my fancy model had to beat HAR, and here's whether it did" is exactly the
  intellectual honesty desks want. A model that *ties* HAR with more complexity
  is a finding, not a failure.

## Honest limitations / next steps

- **Realized-variance proxy**: daily squared returns are noisy; with intraday
  data you'd build proper 5-minute realized variance (and realized kernels).
- **Overlapping targets**: the 21-day forward window overlaps across daily dates;
  the monthly test grid mitigates this, and HAC/Newey-West standard errors would
  make any significance claims rigorous.
- **Extensions**: EGARCH/GJR for leverage asymmetry, the VIX as an exogenous
  feature, and multi-horizon term-structure forecasting.
```
