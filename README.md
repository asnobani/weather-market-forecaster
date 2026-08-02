# Weather Market Forecasting Engine

A probabilistic forecasting and evaluation system for prediction-market temperature
contracts. It blends four global weather ensembles into calibrated probabilities,
compares them against live market prices, and simulates fee-adjusted trades — with
zero real money at risk.

**Built to answer one question: does a free-data forecasting model have a tradable
edge on daily high-temperature markets in 2026?**

It ran for 21 days across 7 US cities and produced a clear answer: **no.**

---

## Headline result

Over 508 settled paper trades:

| Metric | Value |
|---|---|
| Calibrated model Brier score | **0.1055** |
| Market price Brier score | 0.1170 |
| Raw ensemble voting Brier score | 0.1315 |
| Intraday-conditioned model vs market | **0.0865** vs 0.1065 (1,068 predictions) |
| Net paper P&L | **−$795.51** on a $500 bankroll |
| Fees paid | $288.18 on $8,192 cycled |

**The model forecast better than the market and still lost decisively.**

That contradiction is the most interesting finding in the project, and the reason
the strategy was never funded. Two mechanisms explain it:

1. **Transaction costs.** Edge was measured against mid-prices but executed at the
   ask. Across 508 trades, fees plus spread exceeded the average edge.
2. **Adverse selection.** The engine traded precisely where it disagreed most with
   the market — and that is exactly where the market was better informed. The
   reliability table shows the damage: at 80–90% predicted confidence, events
   occurred 65% of the time; at 90–100%, 81%. Max-conviction bets were the
   least reliable ones.

Forecasting skill and trading profitability are different things. This repository
is a measured demonstration of the gap.

Full output: [RESULTS.md](RESULTS.md)

---

## Architecture

```
4 ensemble models (~143 members)   →  GFS, ECMWF, ICON, GEM via Open-Meteo
        ↓
Self-training bias correction      →  logs its own forecasts, grades them against
                                      NWS climate reports, learns per-station bias
        ↓
Model selection                    →  fits flat-bias AND linear-regression
                                      corrections, keeps whichever has lower
                                      residual error (recency-weighted)
        ↓
Kernel-dressed calibration         →  each member becomes a Gaussian whose width
                                      is fitted to that model's measured error
        ↓
Accuracy-weighted blending         →  model weights ∝ 1/(σ + 0.25)²
        ↓
Intraday conditioning              →  live station observations truncate the
                                      distribution: the day's high cannot fall
                                      below what has already been recorded
        ↓
Trade gates                        →  post-fee EV threshold, fractional-Kelly
                                      sizing, spread filter, late-day curfew
        ↓
Self-verification                  →  Brier + reliability scoring on every
                                      prediction, traded or not
```

### Notable implementation details

- **Zero dependencies.** Standard library only (`urllib`, `sqlite3`, `statistics`,
  `math`). Optional `truststore`/`certifi` for TLS in intercepted network
  environments.
- **43 offline unit tests** (`selftest`) validate every probability, fee, sizing,
  truncation, and parsing routine against known answers before any live run.
- **Left-truncated normal distributions** enforce physical constraints intraday —
  a bug caught in live data, where the model was assigning 16% to a temperature
  bracket the day had already exceeded.
- **Dual-format price parser** handles both the legacy integer-cent and current
  dollar-string Kalshi API schemas (the API migrated mid-project).

---

## Sample output

```
=== LAX — LAX Airport (series KXHIGHLAX) ===
    obs source: NWS climate reports (settlement-grade)
    gfs025         w 0.25  flat bias +3.2F, sigma 3.9F, kern 3.7F (10d)
    ecmwf_ifs025   w 0.33  flat bias +11.7F, sigma 3.3F, kern 3.1F (10d)
    intraday: running max 79F as of 16:39 local — conditioning ON

  2026-07-19  (143 members, raw mean high 82.1F)
    bracket                    raw%   cal%   mkt%   edge  action
    75° to 76°                 4.2%  20.1%  19.0%   +1.1  -
    77° to 78°                32.2%  20.8%  51.0%  -30.2  PAPER NO x50 @ 50.0c
    81° or above              37.1%  16.3%   7.5%   +8.8  PAPER YES x100 @ 8.0c
```

The `+11.7F` bias on the European model at LAX is the system detecting, from its
own logged history, that the model grid cell reads far warmer than the coastal
station — the marine-layer effect, learned empirically rather than hard-coded.
LAX went from the worst-performing city to one of only two profitable ones after
the correction activated.

---

## Usage

```bash
python paper_trader_v3.py selftest   # 43 offline validation tests
python paper_trader_v3.py demo       # sample scan on canned data, no network
python paper_trader_v3.py tlstest    # connectivity + certificate diagnostics
python paper_trader_v3.py scan       # fetch forecasts + prices, log paper trades
python paper_trader_v3.py settle     # grade finished markets, book P&L
python paper_trader_v3.py report     # P&L, Brier scores, reliability table
```

Requires Python 3.9+. No account, no API keys, no money — it reads public data
and simulates. Data sources: Open-Meteo (ensembles), Iowa Environmental Mesonet
(NWS climate reports), api.weather.gov (live observations), Kalshi public API
(prices).

---

## What I'd do differently

- **Shrink toward the market price.** Treating the market as an informed prior and
  blending toward it, rather than betting against it at full conviction, is the
  standard fix for the adverse-selection pattern seen here.
- **Cap tail conviction.** The reliability table shows systematic overconfidence
  above 80%; those bets should be size-limited or skipped.
- **Raise the bar against the ask, not the mid.** The EV threshold should scale
  with the spread being crossed.
- **Model the diurnal curve** rather than treating remaining-hours maxima as
  independent draws.

---

## Notes

Implementation was AI-assisted (Claude). I designed the experiment and its
pass/fail criteria, operated it daily for a month, diagnosed the environment and
API failures, and made the final go/no-go decision on the evidence.

Educational project. Event-contract trading carries real risk of loss; nothing
here is financial advice, and the results argue against trading this strategy.
