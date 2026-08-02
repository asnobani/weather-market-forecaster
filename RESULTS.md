# Evaluation Results — 21-Day Live Paper Trial

**Period:** July 7 – July 28, 2026
**Markets:** Daily high-temperature contracts, 7 US cities (NYC, CHI, MIA, AUS, LAX, DEN, PHIL)
**Capital:** $500 virtual. No real money at any point.
**Decision rule, fixed before the trial began:** fund only if net P&L is positive
after fees **and** the calibrated model's Brier score beats the market's. Both, or nothing.

---

## Verdict: FAIL — strategy not funded

One criterion passed, one failed decisively. The rule required both.

```
Settled paper trades : 508   (still open: 0)
Win rate             : 176/508 = 34.6%
Capital cycled       : $8,192.33   Fees: $288.18
NET PAPER P&L        : $-795.51  (-159.1% of $500)

By city:
  AUS   trades  73   P&L   -349.71
  CHI   trades  76   P&L    -26.20
  DEN   trades  74   P&L   -237.48
  LAX   trades  68   P&L    +36.84
  MIA   trades  70   P&L   -136.38
  NYC   trades  71   P&L   -149.87
  PHIL  trades  76   P&L    +67.29
```

A real $500 account would have been exhausted around July 16, nine days in.

---

## Forecast skill: the model won this half

```
Brier score (lower is better, 0 = perfect):
  Raw member voting  : 0.1315
  Calibrated model   : 0.1055   <- the engine
  Market prices      : 0.1170
  Intraday-only      : model 0.0865 vs market 0.1065  (1,068 conditioned predictions)
```

Two things are established here:

1. **The calibration pipeline adds real skill.** 0.1055 vs 0.1315 for naive
   ensemble vote-counting — a 20% reduction in Brier score from bias correction,
   kernel dressing, and accuracy weighting.
2. **The model out-forecasts the market on average**, and the margin widens when
   live station observations are folded in (0.0865 vs 0.1065).

And it lost $795 anyway.

---

## Reliability: where it broke

```
  predicted     events   actual freq
    0-10 %         943          2.8%
   10-20 %         406         15.0%
   20-30 %         280         23.9%
   30-40 %         131         45.0%
   40-50 %          29         41.4%
   50-60 %          25         68.0%
   60-70 %          10         20.0%
   70-80 %          11         63.6%
   80-90 %          49         65.3%
   90-100%          48         81.2%
```

Well calibrated in the low bands where most predictions live — 0–10% fires 2.8%
of the time, 20–30% fires 23.9%. **Systematically overconfident at the top:**
80–90% predictions occurred 65% of the time; 90–100% occurred 81%.

This is the loss mechanism. Position sizing is Kelly-based, so conviction drives
stake — the engine bet hardest exactly where it was least reliable. The recurring
failure was a max-size NO on a bracket judged nearly impossible, which then
settled YES.

---

## Equity curve

```
  2026-07-07     -88.70
  2026-07-11      +9.32     <- only positive day
  2026-07-13    -219.67
  2026-07-16    -555.60     <- a real $500 account is gone here
  2026-07-18    -586.00     <- bias corrections activate
  2026-07-21    -369.76     <- +216 recovery over three days
  2026-07-23    -677.49
  2026-07-28    -795.51
```

**Bleed rate before corrections activated (Jul 7–18): −$49/day.
After (Jul 18–28): −$21/day.**

The self-training correction layer measurably halved the loss rate — and halving
a loss is not a profit. LAX is the clearest single case: the engine measured an
+11.7°F warm bias in the ECMWF grid cell versus the coastal station, corrected
for it, and LAX finished as one of only two profitable cities (+$36.84) after
being the worst performer in week one.

---

## Why a better forecaster lost

**Transaction costs.** $288.18 in fees on $8,192 cycled, plus the unmeasured cost
of crossing the spread on every entry. Edge was computed against mid-price;
execution happened at the ask.

**Adverse selection.** The trade filter fires only where model and market disagree
most. That population is not a random sample of the model's predictions — it is
precisely the set where the market holds information the model lacks. Average
skill across all predictions does not survive conditioning on maximum
disagreement.

**Small pond, informed counterparties.** These markets have low volume and
position caps, and the participants include trading firms and weather-technology
companies running proprietary models. The free-data edge that existed in earlier
years appears to be arbitraged away.

---

## Conclusion

The experiment did what it was designed to do: it produced a decision, not a
narrative. The engine demonstrably forecasts better than market consensus, and
the strategy is still unprofitable after real-world costs. No capital was
deployed. Total cost of reaching this conclusion: zero dollars and 21 days.
