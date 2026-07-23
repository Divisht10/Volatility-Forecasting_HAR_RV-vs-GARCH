# Volatility Forecasting — HAR-RV vs GARCH vs Gradient Boosting

One-month-ahead realized volatility, forecast by three models and scored on the
losses the forecasting literature actually uses. Volatility is persistent and
mean-reverting, and therefore far more forecastable than returns — it is also the
direct input to VaR, option pricing, and risk-based position sizing.

```mermaid
flowchart LR
    A["Daily returns<br/>SPY"] --> B["Realized variance<br/>21-day forward target"]
    B --> C["HAR features<br/>daily / weekly / monthly"]
    C --> D["Walk-forward fit<br/>HAR · GARCH · LightGBM"]
    D --> E["Scoring<br/>QLIKE · RMSE · MZ-R²"]
```

## Results

SPY, 4,780 daily returns, 176 monthly out-of-sample test dates from 2008 to 2023,
21-day forecast horizon, all models walk-forward.

| Model | QLIKE | RMSE (ann. vol) | MZ-R² |
| --- | --- | --- | --- |
| HAR-RV | 0.3382 | **0.0832** | **0.5141** |
| GARCH(1,1)-t | **0.3264** | 0.0901 | 0.3240 |
| LightGBM | 0.5792 | 0.1114 | 0.1686 |

**The two classical models split the verdict, and LightGBM loses on every metric.**
GARCH wins on QLIKE (0.3264 vs 0.3382), while HAR wins on RMSE (0.0832 vs 0.0901)
and decisively on Mincer-Zarnowitz R² (0.514 vs 0.324). LightGBM is worst on all
three, with a QLIKE 71% above GARCH's.

![Forecast vs realized](vol_results.png)

### Reading the result

**The QLIKE/RMSE split is the substantive finding.** These losses disagree because
they penalize differently: QLIKE is asymmetric and punishes under-prediction of
variance far more than over-prediction, while RMSE is symmetric in volatility
units. GARCH winning QLIKE while losing RMSE says it is better at not
under-forecasting during spikes, and worse at overall calibration. HAR's MZ-R² of
0.514 against GARCH's 0.324 says HAR's forecasts are the better-scaled ones — they
explain substantially more variation in realized volatility when regressed against
it. **Which model to prefer therefore depends on the application:** for margin or
VaR, where under-forecasting is the expensive error, GARCH's QLIKE edge matters;
for anything requiring a well-calibrated point forecast, HAR is the better model.
Reporting a single loss would have hidden this entirely.

**LightGBM does not justify its complexity.** It is beaten by an OLS regression on
three lagged averages, on every metric, by a wide margin. The plot shows why: it
overshoots the 2018 and 2020 spikes past realized and produces false peaks in calm
stretches where HAR and GARCH correctly stay flat. Its MZ-R² of 0.169 confirms
poorly-scaled forecasts. With ~176 monthly observations and a target dominated by
a persistence structure HAR encodes directly, the flexible model has enough freedom
to fit noise and not enough data to be disciplined by it. This is the expected
outcome, and it is why HAR is the standard baseline.

**All three are biased high in calm regimes.** Through 2013–2014, 2017, and
mid-2021 every forecast sits roughly 2–4 volatility points above realized — the
signature of mean-reversion pulling forecasts toward a long-run average inflated by
the 2008 and 2020 crisis periods in the training window.

**HAR and GARCH track each other closely.** Expected, since both are driven by the
same persistence in realized variance; they differ mainly in how sharply they
respond at regime transitions.

## The models

| Model | What it is | Why it's here |
| --- | --- | --- |
| **HAR-RV** | Corsi (2009) OLS on daily/weekly/monthly realized variance | The cheap baseline that is famously hard to beat |
| **GARCH(1,1)-t** | Conditional-variance recursion (`arch`) | The classic econometric workhorse |
| **LightGBM** | GBM on HAR components plus extras | Tests whether ML adds anything over HAR |

## Method

**Target** (`realized_vol.py`) — average daily realized variance over the *next* 21
days. Everything is computed in variance space so the three models are directly
comparable; results are reported in annualized volatility units.

**Walk-forward** (`evaluate.py`) — all three models evaluated on the same monthly
grid of 176 test dates, each trained only on data available at that date. HAR and
GARCH refit at every date; the ML model refits periodically.

**Losses** — QLIKE, RMSE in annualized-vol units, and Mincer-Zarnowitz R² (realized
regressed on forecast).

## Design decisions

**Three losses, not one.** Realized variance is a noisy proxy for true variance;
QLIKE and MSE are the two losses proven robust to that noise (Patton, 2011), so
ranking on a non-robust loss alone can invert the true ordering. Reporting QLIKE,
RMSE and MZ-R² together is what surfaced the GARCH/HAR disagreement above rather
than concealing it behind a single winner.

**HAR as the benchmark.** HAR usually wins, which makes it the honest bar. A more
complex model that merely ties HAR is a result worth reporting; one that loses to
it, as LightGBM does here, is worth reporting more.

**Variance space, then convert.** GARCH is native to conditional variance and HAR to
realized variance; forecasting in a common space avoids a Jensen-gap error when
comparing against a volatility-space target.

**Identical test grid for all three.** The models differ only in specification, not
in the dates they are scored on, so the comparison is like-for-like.

## Known limitations

- **Realized-variance proxy.** Daily squared returns are a noisy estimator.
  Intraday data would support proper 5-minute realized variance and realized
  kernels, cutting the measurement error the losses must see through.
- **Overlapping targets.** The 21-day forward window overlaps across daily dates.
  The monthly test grid mitigates this, but any significance claim would require
  HAC/Newey-West standard errors — so no significance is claimed, and the loss
  differences above are descriptive. The HAR-vs-GARCH QLIKE gap (0.0118) is small
  enough that a Diebold-Mariano test is the necessary next step before calling it
  a real difference; the LightGBM gap is large enough not to need one.
- **No bias correction.** The calm-regime overprediction is left uncorrected; a
  regime-conditional intercept or the VIX as an exogenous feature would be the
  direct fix.
- **Single asset, single horizon.** SPY only, 21 days only. EGARCH/GJR for leverage
  asymmetry and a multi-horizon term structure are the natural extensions.

## Run

```
pip install -r requirements.txt
python run.py           # synthetic GARCH data, runs anywhere
python run.py --real    # live yfinance pull (default ticker SPY)
```

Prints the comparison table and writes `vol_results.png`.

## References

Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility.
*Journal of Financial Econometrics*, 7(2), 174–196.

Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility
proxies. *Journal of Econometrics*, 160(1), 246–256.
