"""
KALSHI WEATHER PAPER-TRADING ENGINE — V3 (the frozen test model)
================================================================
Everything from V2, plus the last four upgrades buildable with free data:

 1. REGRESSION CORRECTION (EMOS-style). V2 subtracted a flat bias. V3 fits
    observed_high = a + b * forecast_mean over the trailing window, so it can
    learn conditional errors ("the hotter the forecast, the more the model
    undershoots"). It also fits the old flat-bias model, compares both on
    real residuals, and KEEPS WHICHEVER PREDICTS BETTER — printed per city.

 2. RECENCY WEIGHTING. Yesterday's error counts more than last month's
    (exponential decay, 0.97/day) in every fit and every model weight.

 3. SPREAD-ADAPTIVE KERNELS. On days the ~140 members disagree wildly the
    error bars widen; on locked-in days they sharpen.

 4. INTRADAY CONDITIONING. For TODAY's markets, V3 pulls the settlement
    station's live observations (api.weather.gov). If the running max is
    already 91F at 2 PM, members forecasting 88F are overruled: each member's
    effective high = max(observed running max, member's forecast for the
    REMAINING hours). Brackets below the running max collapse toward zero.

Commands (filename is the only change from v2):
  py paper_trader_v3.py selftest   # verify all math offline
  py paper_trader_v3.py demo       # sample scan, offline
  py paper_trader_v3.py tlstest    # connectivity + certificate diagnosis
  py paper_trader_v3.py scan       # live forecasts + prices -> paper trades
  py paper_trader_v3.py settle     # book results for finished markets
  py paper_trader_v3.py report     # P&L, Brier (raw vs calibrated vs market)

Still 100% paper: no account, no keys, no money. Not financial advice.
"""

import argparse
import datetime as dt
import json
import math
import random
import sqlite3
import ssl
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

CONFIG = {
    "bankroll": 500.0,
    "edge_threshold": 0.05,       # trade only if EV after fees > 5c/contract
    "kelly_fraction": 0.20,
    "max_trade_fraction": 0.05,
    "max_contracts": 100,
    "min_members": 25,
    "fee_multiplier": 0.07,
    "bias_window_days": 35,       # trailing history to learn corrections from
    "min_bias_days": 10,          # need this many matched days for flat bias
    "min_regression_days": 15,    # and this many before trusting a regression
    "recency_decay": 0.97,        # per-day weight decay on history
    "slope_min": 0.5,             # regression slope clamps (sanity rails)
    "slope_max": 1.5,
    "bw_floor": 0.5,              # kernel width bounds, deg F
    "bw_cap": 4.5,
    "spread_ratio_min": 0.75,     # per-day kernel adaptation clamps
    "spread_ratio_max": 1.5,
    "intraday_lock_bw": 0.4,      # kernel width once a member is capped by obs
    "no_trade_after_hour": 21,    # no NEW trades on today's market after 9 PM local
    "max_spread": 0.15,           # skip books wider than 15c (ghost/stale quotes)
}

CITIES = {
    "NYC":  {"series": "KXHIGHNY",   "lat": 40.7790, "lon": -73.9692,  "icao": "KNYC", "station": "Central Park"},
    "CHI":  {"series": "KXHIGHCHI",  "lat": 41.7861, "lon": -87.7522,  "icao": "KMDW", "station": "Midway Airport"},
    "MIA":  {"series": "KXHIGHMIA",  "lat": 25.7932, "lon": -80.2906,  "icao": "KMIA", "station": "Miami Intl"},
    "AUS":  {"series": "KXHIGHAUS",  "lat": 30.1945, "lon": -97.6699,  "icao": "KAUS", "station": "Austin-Bergstrom"},
    "LAX":  {"series": "KXHIGHLAX",  "lat": 33.9425, "lon": -118.4081, "icao": "KLAX", "station": "LAX Airport"},
    "DEN":  {"series": "KXHIGHDEN",  "lat": 39.8617, "lon": -104.6732, "icao": "KDEN", "station": "Denver Intl"},
    "PHIL": {"series": "KXHIGHPHIL", "lat": 39.8729, "lon": -75.2407,  "icao": "KPHL", "station": "Philadelphia Intl"},
}

# (primary_name, [fallbacks], default_weight_if_no_history)
ENSEMBLE_MODELS = [
    ("gfs025",        ["gfs_seamless"], 1.0),
    ("ecmwf_ifs025",  ["ecmwf_ifs04"],  1.4),
    ("icon_seamless", ["icon_global"],  0.8),
    ("gem_global",    [],               0.7),
]

OPEN_METEO_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
IEM_CLI_URL = "https://mesonet.agron.iastate.edu/json/cli.py"
OM_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
NWS_OBS_URL = "https://api.weather.gov/stations/{icao}/observations"
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
DB_PATH = "paper_trades_v3.db"
USER_AGENT = "kalshi-weather-paper-trader/3.1 (educational, paper-only)"

MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
          "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}

# ---------------------------------------------------------------------------
# TLS / CERTIFICATES (same battle-tested stack as v2.1)
# ---------------------------------------------------------------------------

SSL_CTX = None
SSL_MODE = "not initialized"
SSL_NOTES = []


def init_ssl(insecure=False):
    global SSL_CTX, SSL_MODE, SSL_NOTES
    SSL_NOTES = []
    if insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        SSL_CTX = ctx
        SSL_MODE = "VERIFICATION DISABLED (--insecure) — paper data only"
        return
    try:
        import truststore  # pip install truststore
        SSL_CTX = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        SSL_MODE = "OS trust store (truststore)"
        return
    except Exception as e:  # noqa: BLE001
        SSL_NOTES.append(f"truststore unavailable: {e!r}")
    try:
        import certifi  # pip install certifi
        SSL_CTX = ssl.create_default_context(cafile=certifi.where())
        SSL_MODE = "certifi CA bundle"
        return
    except Exception as e:  # noqa: BLE001
        SSL_NOTES.append(f"certifi unavailable: {e!r}")
    SSL_CTX = ssl.create_default_context()
    SSL_MODE = "Python default CAs"


# ---------------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------------

def http_get_json(url, params=None, timeout=45):
    if SSL_CTX is None:
        init_ssl(False)
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept": "application/json"})
    last_err = None
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"HTTP failed for {url.split('?')[0]}: {last_err}")


def parse_event_date(event_ticker):
    try:
        part = event_ticker.split("-")[1].upper()
        return dt.date(2000 + int(part[0:2]), MONTHS[part[2:5]], int(part[5:7]))
    except (IndexError, KeyError, ValueError):
        return None


def now_utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


# ---------------------------------------------------------------------------
# DATABASE
# ---------------------------------------------------------------------------

def db_connect():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS trades(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT, city TEXT, event_date TEXT, ticker TEXT, title TEXT,
        side TEXT, price REAL, contracts INTEGER, cost REAL, fee REAL,
        model_prob REAL, model_prob_raw REAL, edge REAL,
        status TEXT DEFAULT 'open', result TEXT, pnl REAL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS snapshots(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT, city TEXT, event_date TEXT, ticker TEXT,
        prob_cal REAL, prob_raw REAL, prob_market REAL, n_members INTEGER,
        intraday INTEGER DEFAULT 0,
        result TEXT, brier_cal REAL, brier_raw REAL, brier_market REAL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS corr_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT, city TEXT, model TEXT, method TEXT,
        a REAL, b REAL, sigma REAL, bw REAL, n_days INTEGER, weight REAL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS train_log(
        city TEXT, model TEXT, target_date TEXT, lead INTEGER,
        ens_mean REAL, ens_spread REAL, ts TEXT,
        PRIMARY KEY (city, model, target_date, lead))""")
    con.commit()
    return con


# ---------------------------------------------------------------------------
# WEATHER: forecasts (with history + today's hourly detail) and observations
# ---------------------------------------------------------------------------

def fetch_model_data(city_cfg, model_name):
    """
    One Open-Meteo call per model. Returns a dict:
      fut_highs   : {date: [member_high_float, ...]}        (today + 2 days)
      fut_spread  : {date: member_std}
      today_rem   : [member_remaining_max_or_None, ...]     (today only,
                     max of each member's temps for hours AFTER local now)
      past_mean   : {date: ensemble_mean_high}
      past_spread : {date: member_std}
      local_today : 'YYYY-MM-DD' at the station
      local_now   : naive local datetime at the station
    """
    params = {
        "latitude": city_cfg["lat"], "longitude": city_cfg["lon"],
        "hourly": "temperature_2m", "models": model_name,
        "forecast_days": 3, "past_days": CONFIG["bias_window_days"],
        "temperature_unit": "fahrenheit", "timezone": "auto",
    }
    data = http_get_json(OPEN_METEO_URL, params)
    offset = int(data.get("utc_offset_seconds", 0))
    local_now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) \
        + dt.timedelta(seconds=offset)
    local_today = local_now.date().isoformat()

    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    member_series = [v for k, v in hourly.items() if k.startswith("temperature_2m")]

    fut_highs, fut_spread, past_mean, past_spread = {}, {}, {}, {}
    today_rem = []

    # organize per member: {date: [(iso_time, temp), ...]}
    per_member = []
    for series in member_series:
        by_date = {}
        for t, v in zip(times, series):
            if v is None:
                continue
            by_date.setdefault(t[:10], []).append((t, v))
        per_member.append(by_date)

    all_dates = sorted({d for m in per_member for d in m})
    for d in all_dates:
        highs = [max(v for _, v in m[d]) for m in per_member
                 if d in m and len(m[d]) >= 20]
        if len(highs) < 2:
            continue
        if d >= local_today:
            fut_highs[d] = highs
            fut_spread[d] = statistics.pstdev(highs)
        else:
            past_mean[d] = statistics.fmean(highs)
            past_spread[d] = statistics.pstdev(highs)

    now_iso = local_now.strftime("%Y-%m-%dT%H:%M")
    for m in per_member:
        if local_today not in m or len(m[local_today]) < 20:
            continue
        remaining = [v for t, v in m[local_today] if t > now_iso]
        today_rem.append(max(remaining) if remaining else None)

    return {"fut_highs": fut_highs, "fut_spread": fut_spread,
            "today_rem": today_rem, "past_mean": past_mean,
            "past_spread": past_spread, "local_today": local_today,
            "local_now": local_now}


def fetch_observed_highs(city_cfg):
    """Daily high temps at the settlement station for the training window."""
    obs = {}
    start = dt.date.today() - dt.timedelta(days=CONFIG["bias_window_days"] + 3)
    years = sorted({dt.date.today().year, start.year})
    try:
        for yr in years:
            data = http_get_json(IEM_CLI_URL, {"station": city_cfg["icao"], "year": yr})
            for row in data.get("results", []):
                d = str(row.get("valid", ""))[:10]
                hi = row.get("high")
                if d and hi is not None:
                    try:
                        obs[d] = int(hi)
                    except (TypeError, ValueError):
                        pass
        if obs:
            return obs, "NWS climate reports (settlement-grade)"
    except Exception as e:  # noqa: BLE001
        print(f"    [warn] IEM climate obs failed ({e}); using archive fallback")
    try:
        data = http_get_json(OM_ARCHIVE_URL, {
            "latitude": city_cfg["lat"], "longitude": city_cfg["lon"],
            "daily": "temperature_2m_max", "temperature_unit": "fahrenheit",
            "timezone": "auto", "start_date": start.isoformat(),
            "end_date": dt.date.today().isoformat()})
        daily = data.get("daily", {})
        for d, v in zip(daily.get("time", []), daily.get("temperature_2m_max", [])):
            if v is not None:
                obs[d] = int(round(v))
        return obs, "ERA5 archive (fallback — weaker correction)"
    except Exception as e:  # noqa: BLE001
        print(f"    [warn] archive obs failed too ({e}); correction OFF")
        return {}, "none"


def fetch_running_max(city_cfg, local_now):
    """
    Live intraday: the station's observed running max SO FAR today, deg F.
    Uses api.weather.gov observations since local midnight. Returns int or None.
    """
    try:
        midnight_local = dt.datetime(local_now.year, local_now.month, local_now.day)
        offset = local_now - dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        midnight_utc = midnight_local - offset
        start_iso = midnight_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        data = http_get_json(NWS_OBS_URL.format(icao=city_cfg["icao"]),
                             {"start": start_iso, "limit": 500}, timeout=30)
        temps_c = []
        for feat in data.get("features", []):
            v = (feat.get("properties", {}).get("temperature", {}) or {}).get("value")
            if v is not None and -50.0 <= float(v) <= 57.0:   # sanity: -58F..135F
                temps_c.append(float(v))
        if not temps_c:
            return None
        return int(round(max(temps_c) * 9.0 / 5.0 + 32.0))
    except Exception as e:  # noqa: BLE001
        print(f"    [warn] live obs unavailable ({e}) — intraday conditioning off")
        return None


# ---------------------------------------------------------------------------
# THE MODEL: recency-weighted correction, adaptive kernels, conditioning
# ---------------------------------------------------------------------------

def recency_weights(dates, ref_date):
    out = []
    for d in dates:
        days_ago = max(0, (ref_date - dt.date.fromisoformat(d)).days)
        out.append(CONFIG["recency_decay"] ** days_ago)
    return out


def weighted_ols(xs, ys, ws):
    sw = sum(ws)
    sx = sum(w * x for w, x in zip(ws, xs))
    sy = sum(w * y for w, y in zip(ws, ys))
    sxx = sum(w * x * x for w, x in zip(ws, xs))
    sxy = sum(w * x * y for w, x, y in zip(ws, xs, ys))
    den = sw * sxx - sx * sx
    if abs(den) < 1e-9:
        return None
    b = (sw * sxy - sx * sy) / den
    a = (sy - b * sx) / sw
    return a, b


def _wstd(resids, ws):
    sw = sum(ws)
    var = sum(w * r * r for w, r in zip(ws, resids)) / sw
    return math.sqrt(max(var, 0.0))


def compute_correction(past_mean, past_spread, obs, ref_date):
    """
    Fit BOTH corrections on recency-weighted history, keep the better one:
      mean_bias  : predicted = forecast - bias          (a=-bias, b=1)
      regression : predicted = a + b*forecast           (slope clamped)
    Returns {method, a, b, sigma, bw, mean_spread, n, weightable}.
    Corrected member = a + b*member.
    """
    common = sorted(set(past_mean) & set(obs))
    n = len(common)
    if n < CONFIG["min_bias_days"]:
        return {"method": "none", "a": 0.0, "b": 1.0, "sigma": None,
                "bw": 1.6, "mean_spread": None, "n": n, "weightable": False}

    xs = [past_mean[d] for d in common]
    ys = [float(obs[d]) for d in common]
    ws = recency_weights(common, ref_date)
    sw = sum(ws)

    bias = sum(w * (x - y) for w, x, y in zip(ws, xs, ys)) / sw
    resid_mb = [y - (x - bias) for x, y in zip(xs, ys)]
    sigma_mb = _wstd(resid_mb, ws)
    method, a, b, sigma = "mean_bias", -bias, 1.0, sigma_mb

    if n >= CONFIG["min_regression_days"]:
        fit = weighted_ols(xs, ys, ws)
        if fit:
            ar, br = fit
            br = clamp(br, CONFIG["slope_min"], CONFIG["slope_max"])
            ar = (sum(w * y for w, y in zip(ws, ys))
                  - br * sum(w * x for w, x in zip(ws, xs))) / sw
            resid_r = [y - (ar + br * x) for x, y in zip(xs, ys)]
            sigma_r = _wstd(resid_r, ws)
            if sigma_r < sigma_mb - 0.02:      # must beat flat bias clearly
                method, a, b, sigma = "regression", ar, br, sigma_r

    mean_spread = max(sum(w * past_spread.get(d, 0.0)
                          for w, d in zip(ws, common)) / sw, 0.3)
    bw = math.sqrt(max(sigma ** 2 - mean_spread ** 2, 0.25))
    bw = clamp(bw, CONFIG["bw_floor"], CONFIG["bw_cap"])
    return {"method": method, "a": a, "b": b, "sigma": sigma,
            "bw": bw, "mean_spread": mean_spread, "n": n, "weightable": True}


def compute_weights(corr_by_model, defaults):
    """Model weight ~ 1/(sigma+0.25)^2 on recency-weighted residuals."""
    usable = {m: c for m, c in corr_by_model.items()
              if c["weightable"] and c["sigma"] is not None}
    if usable and len(usable) == len(corr_by_model):
        raw = {m: 1.0 / ((c["sigma"] + 0.25) ** 2) for m, c in usable.items()}
    else:
        raw = {m: defaults.get(m, 1.0) for m in corr_by_model}
    total = sum(raw.values())
    return {m: v / total for m, v in raw.items()}


def apply_corr(h, corr):
    return corr["a"] + corr["b"] * h


def effective_high(h_corr, remaining_corr, running_max):
    """
    Intraday conditioning for TODAY: the day's high can't be below what the
    station has already recorded. A member's belief about the rest of the day
    is its remaining-hours max (corrected); the effective high is whichever
    is larger. No live obs -> plain corrected member high.
    """
    if running_max is None:
        return h_corr
    if remaining_corr is None:
        return float(running_max)
    return max(float(running_max), remaining_corr)


def day_bandwidth(corr, spread_today):
    if corr["mean_spread"] is None or spread_today is None:
        return corr["bw"]
    ratio = clamp(spread_today / corr["mean_spread"],
                  CONFIG["spread_ratio_min"], CONFIG["spread_ratio_max"])
    return clamp(corr["bw"] * ratio, CONFIG["bw_floor"], CONFIG["bw_cap"])


def strike_bounds(market):
    st = market.get("strike_type")
    fl = market.get("floor_strike")
    cp = market.get("cap_strike")
    fl = float(fl) if fl is not None else None
    cp = float(cp) if cp is not None else None

    def is_int(x):
        return abs(x - round(x)) < 0.25

    if st == "between" and fl is not None and cp is not None:
        return (fl - (0.5 if is_int(fl) else 0.0), cp + (0.5 if is_int(cp) else 0.0))
    if st in ("greater", "greater_than") and fl is not None:
        return (fl + (0.5 if is_int(fl) else 0.0), None)
    if st == "greater_or_equal" and fl is not None:
        return (fl - (0.5 if is_int(fl) else 0.0), None)
    if st in ("less", "less_than") and cp is not None:
        return (None, cp - (0.5 if is_int(cp) else 0.0))
    if st == "less_or_equal" and cp is not None:
        return (None, cp + (0.5 if is_int(cp) else 0.0))
    return None


def gaussian_interval_prob(mu, sd, lo, hi):
    p_hi = norm_cdf((hi - mu) / sd) if hi is not None else 1.0
    p_lo = norm_cdf((lo - mu) / sd) if lo is not None else 0.0
    return max(0.0, p_hi - p_lo)


def trunc_interval_prob(mu, sd, lo, hi, floor):
    """
    Interval probability of a Normal(mu, sd) LEFT-TRUNCATED at `floor`.
    Used intraday: the day's high physically cannot land below the observed
    running max, so no kernel mass may leak under it.
    """
    if floor is None:
        return gaussian_interval_prob(mu, sd, lo, hi)
    denom = 1.0 - norm_cdf((floor - mu) / sd)
    if denom < 1e-9:                      # distribution entirely below floor
        in_bracket = ((lo is None or floor > lo) and (hi is None or floor <= hi))
        return 1.0 if in_bracket else 0.0
    lo_eff = floor if lo is None else max(lo, floor)
    p_hi = norm_cdf((hi - mu) / sd) if hi is not None else 1.0
    num = max(0.0, p_hi - norm_cdf((lo_eff - mu) / sd))
    return num / denom


def calibrated_prob(bounds, city_model, date):
    """
    Weighted mixture on corrected member highs. For TODAY with live obs:
      - member still expecting more heat (remaining max > running max):
          Normal(remaining_corr, day bw), truncated at the observed floor
      - member already capped by reality:
          Normal(running_max, lock bw) — the high is what we've seen,
          plus small smear for obs-vs-climate-report mismatch
    """
    lo, hi = bounds
    total, wsum = 0.0, 0.0
    intraday = (date == city_model["local_today"]
                and city_model["running_max"] is not None)
    rmax = city_model["running_max"]
    floor = (rmax - 0.499) if intraday else None
    for m, highs in city_model["fut_highs"].get(date, {}).items():
        corr = city_model["corr"][m]
        w = city_model["weights"].get(m, 0.0)
        bw = day_bandwidth(corr, city_model["fut_spread"].get(date, {}).get(m))
        rems = city_model["today_rem"].get(m, []) if intraday else []
        probs = []
        for i, h in enumerate(highs):
            if intraday:
                r = rems[i] if i < len(rems) else None
                r_c = apply_corr(r, corr) if r is not None else None
                if r_c is not None and r_c > rmax:
                    probs.append(trunc_interval_prob(r_c, bw, lo, hi, floor))
                else:
                    probs.append(trunc_interval_prob(
                        float(rmax), CONFIG["intraday_lock_bw"], lo, hi, floor))
            else:
                probs.append(gaussian_interval_prob(apply_corr(h, corr), bw, lo, hi))
        if probs:
            total += w * statistics.fmean(probs)
            wsum += w
    return (total / wsum) if wsum > 0 else None, intraday


def raw_prob(bounds, city_model, date):
    lo, hi = bounds
    pool = [h for hs in city_model["fut_highs"].get(date, {}).values() for h in hs]
    if not pool:
        return None
    hits = sum(1 for h in pool if (lo is None or h > lo) and (hi is None or h < hi))
    return hits / len(pool)


# ---------------------------------------------------------------------------
# KALSHI + TRADING MATH (unchanged discipline)
# ---------------------------------------------------------------------------

def fetch_open_markets(series_ticker):
    data = http_get_json(f"{KALSHI_BASE}/markets",
                         {"series_ticker": series_ticker, "status": "open",
                          "limit": 200})
    return data.get("markets", [])


def fetch_market(ticker):
    data = http_get_json(f"{KALSHI_BASE}/markets/{ticker}")
    return data.get("market", {})


def market_mid_prob(m):
    yb, ya = price_of(m, "yes_bid"), price_of(m, "yes_ask")
    if yb is not None and ya is not None:
        return (yb + ya) / 2.0
    return ya if ya is not None else yb


def price_of(m, key):
    """
    Kalshi price extractor. Handles BOTH formats:
      legacy integer cents:   {"yes_ask": 34}            -> 0.34
      current dollar strings: {"yes_ask_dollars":"0.1140"} -> 0.114
    Returns float dollars in (0, 0.999), else None (no real quote).
    """
    v = m.get(key)
    if isinstance(v, (int, float)) and v:
        p = float(v) / 100.0
        return p if 0.0 < p < 0.999 else None
    s = m.get(key + "_dollars")
    if s is not None:
        try:
            p = float(s)
            return p if 0.0 < p < 0.999 else None
        except (TypeError, ValueError):
            return None
    return None


def order_fee(contracts, price):
    raw = CONFIG["fee_multiplier"] * contracts * price * (1.0 - price)
    return math.ceil(round(raw * 100, 6)) / 100.0


def per_contract_ev(true_prob, price):
    return true_prob - price - CONFIG["fee_multiplier"] * price * (1.0 - price)


def kelly_contracts(true_prob, price, bankroll):
    if true_prob <= price:
        return 0
    full_kelly = (true_prob - price) / (1.0 - price)
    stake = min(full_kelly * CONFIG["kelly_fraction"] * bankroll,
                CONFIG["max_trade_fraction"] * bankroll)
    return max(0, min(int(stake // price), CONFIG["max_contracts"]))


def spread_ok(m):
    """Real two-sided book with a sane spread — filters ghost/stale quotes."""
    yb, ya = price_of(m, "yes_bid"), price_of(m, "yes_ask")
    return (yb is not None and ya is not None
            and (ya - yb) <= CONFIG["max_spread"])


def trade_allowed(m, intraday, local_hour):
    """New paper trades require a live book and, for today's market, daytime."""
    if not spread_ok(m):
        return False
    if intraday and local_hour >= CONFIG["no_trade_after_hour"]:
        return False
    return True


def decide_trade(p_cal, market):
    candidates = []
    ya, na = price_of(market, "yes_ask"), price_of(market, "no_ask")
    if ya is not None:
        candidates.append(("YES", ya, per_contract_ev(p_cal, ya), p_cal))
    if na is not None:
        q = 1.0 - p_cal
        candidates.append(("NO", na, per_contract_ev(q, na), q))
    if not candidates:
        return None
    side, price, ev, win_prob = max(candidates, key=lambda c: c[2])
    if ev < CONFIG["edge_threshold"]:
        return None
    n = kelly_contracts(win_prob, price, CONFIG["bankroll"])
    if n < 1:
        return None
    return {"side": side, "price": price, "ev": ev, "contracts": n,
            "cost": round(n * price, 2), "fee": order_fee(n, price)}


# ---------------------------------------------------------------------------
# COMMAND: scan
# ---------------------------------------------------------------------------

def build_city_model(cfg, city=None, con=None):
    obs, obs_source = fetch_observed_highs(cfg)
    fut_highs, fut_spread, today_rem, corr, defaults = {}, {}, {}, {}, {}
    local_today, local_now = None, None
    for primary, fallbacks, default_w in ENSEMBLE_MODELS:
        got = None
        for name in [primary] + fallbacks:
            try:
                got = fetch_model_data(cfg, name)
                break
            except Exception as e:  # noqa: BLE001
                print(f"    [warn] model '{name}' failed: {e}")
        if not got:
            continue
        local_today = got["local_today"]
        local_now = got["local_now"]
        ref = dt.date.fromisoformat(local_today)

        # SELF-TRAINING: (1) record today's forecasts for future grading,
        # (2) merge our own logged day-ahead forecasts into the training set.
        past_mean = dict(got["past_mean"])
        past_spread = dict(got["past_spread"])
        if con is not None and city is not None:
            for d, highs in got["fut_highs"].items():
                lead = (dt.date.fromisoformat(d) - ref).days
                con.execute(
                    "INSERT OR REPLACE INTO train_log(city,model,target_date,"
                    "lead,ens_mean,ens_spread,ts) VALUES(?,?,?,?,?,?,?)",
                    (city, primary, d, lead, statistics.fmean(highs),
                     got["fut_spread"][d], now_utc()))
            rows = con.execute(
                "SELECT target_date, ens_mean, ens_spread FROM train_log "
                "WHERE city=? AND model=? AND lead=1 AND target_date<?",
                (city, primary, local_today)).fetchall()
            for d, m_, s_ in rows:          # own log wins over archive
                past_mean[d] = m_
                past_spread[d] = s_

        corr[primary] = compute_correction(past_mean, past_spread, obs, ref)
        defaults[primary] = default_w
        today_rem[primary] = got["today_rem"]
        for d, highs in got["fut_highs"].items():
            fut_highs.setdefault(d, {})[primary] = highs
            fut_spread.setdefault(d, {})[primary] = got["fut_spread"][d]

    weights = compute_weights(corr, defaults) if corr else {}
    running_max = fetch_running_max(cfg, local_now) if local_now else None
    return {"fut_highs": fut_highs, "fut_spread": fut_spread,
            "today_rem": today_rem, "corr": corr, "weights": weights,
            "obs_source": obs_source, "local_today": local_today,
            "local_now": local_now, "running_max": running_max}


def cmd_scan(write_db=True, injected=None):
    con = db_connect() if write_db else None
    total_trades = 0

    for city, cfg in CITIES.items():
        print(f"\n=== {city} — {cfg['station']} (series {cfg['series']}) ===")
        try:
            if injected:
                if city not in injected:
                    continue
                cm = injected[city]["model"]
                markets = injected[city]["markets"]
            else:
                cm = build_city_model(cfg, city=city, con=con)
                markets = fetch_open_markets(cfg["series"])
        except Exception as e:  # noqa: BLE001
            print(f"    [skip] {e}")
            continue

        if not cm["corr"]:
            print("    no forecast models available — skipping")
            continue
        if not markets:
            print("    no open markets found (series may be renamed — see README)")
            continue

        print(f"    obs source: {cm['obs_source']}")
        for m, c in cm["corr"].items():
            w = cm["weights"].get(m, 0)
            if not c["weightable"]:
                txt = f"no history ({c['n']}d) — correction off"
            elif c["method"] == "mean_bias":
                txt = (f"flat bias {-c['a']:+.1f}F, sigma {c['sigma']:.1f}F, "
                       f"kern {c['bw']:.1f}F ({c['n']}d)")
            else:
                txt = (f"regression y={c['a']:+.1f}+{c['b']:.2f}x, "
                       f"sigma {c['sigma']:.1f}F, kern {c['bw']:.1f}F ({c['n']}d)")
            print(f"    {m:<14} w {w:.2f}  {txt}")
            if write_db and con is not None:
                con.execute(
                    "INSERT INTO corr_log(ts,city,model,method,a,b,sigma,bw,"
                    "n_days,weight) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (now_utc(), city, m, c["method"], c["a"], c["b"],
                     c["sigma"], c["bw"], c["n"], w))
        if cm["running_max"] is not None:
            print(f"    intraday: running max {cm['running_max']}F as of "
                  f"{cm['local_now'].strftime('%H:%M')} local — "
                  f"conditioning ON for {cm['local_today']}")

        by_date = {}
        for m in markets:
            d = parse_event_date(m.get("event_ticker", ""))
            if d:
                by_date.setdefault(d.isoformat(), []).append(m)

        for d, mkts in sorted(by_date.items()):
            n_members = sum(len(v) for v in cm["fut_highs"].get(d, {}).values())
            if n_members < CONFIG["min_members"]:
                print(f"  {d}: only {n_members} members — skipping")
                continue
            pool = [h for v in cm["fut_highs"][d].values() for h in v]
            print(f"  {d}  ({n_members} members, raw mean high "
                  f"{statistics.fmean(pool):.1f}F)")
            print(f"    {'bracket':<24}{'raw%':>7}{'cal%':>7}{'mkt%':>7}"
                  f"{'edge':>7}  action")

            for m in sorted(mkts, key=lambda x: (x.get('floor_strike')
                                                 if x.get('floor_strike') is not None
                                                 else -999)):
                bounds = strike_bounds(m)
                if bounds is None:
                    continue
                p_cal, intraday = calibrated_prob(bounds, cm, d)
                p_raw = raw_prob(bounds, cm, d)
                if p_cal is None:
                    continue
                mid = market_mid_prob(m) if spread_ok(m) else None
                local_hour = cm["local_now"].hour if cm.get("local_now") else 12
                title = (m.get("yes_sub_title") or m.get("subtitle")
                         or m.get("title") or m.get("ticker"))[:23]
                mid_s = f"{mid*100:5.1f}" if mid is not None else "  n/a"
                edge_s = f"{(p_cal - mid)*100:+5.1f}" if mid is not None else "  n/a"
                trade = (decide_trade(p_cal, m)
                         if trade_allowed(m, intraday, local_hour) else None)
                action = "-"
                if trade:
                    action = (f"PAPER {trade['side']} x{trade['contracts']} @ "
                              f"{trade['price']*100:.1f}c (EV {trade['ev']*100:+.1f}c/ct)")
                flag = "*" if intraday else " "
                print(f"   {flag}{title:<24}{p_raw*100:6.1f}%{p_cal*100:6.1f}%"
                      f"{mid_s:>6}%{edge_s:>7}  {action}")

                if write_db and con is not None:
                    con.execute(
                        "INSERT INTO snapshots(ts,city,event_date,ticker,prob_cal,"
                        "prob_raw,prob_market,n_members,intraday) "
                        "VALUES(?,?,?,?,?,?,?,?,?)",
                        (now_utc(), city, d, m.get("ticker"), p_cal, p_raw, mid,
                         n_members, 1 if intraday else 0))
                    if trade:
                        dup = con.execute(
                            "SELECT 1 FROM trades WHERE ticker=? AND side=? "
                            "AND status='open'",
                            (m.get("ticker"), trade["side"])).fetchone()
                        if not dup:
                            con.execute(
                                "INSERT INTO trades(ts,city,event_date,ticker,title,"
                                "side,price,contracts,cost,fee,model_prob,"
                                "model_prob_raw,edge) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (now_utc(), city, d, m.get("ticker"), title,
                                 trade["side"], trade["price"], trade["contracts"],
                                 trade["cost"], trade["fee"], p_cal, p_raw,
                                 trade["ev"]))
                            total_trades += 1

    if con is not None:
        con.commit()
        con.close()
        print(f"\nScan complete. New paper trades: {total_trades}. "
              f"(* = intraday-conditioned line.) Run 'settle' tomorrow morning.")


# ---------------------------------------------------------------------------
# COMMAND: settle
# ---------------------------------------------------------------------------

def cmd_settle():
    con = db_connect()
    open_trades = con.execute(
        "SELECT id,ticker,side,contracts,cost,fee FROM trades "
        "WHERE status='open'").fetchall()
    open_snaps = con.execute(
        "SELECT id,ticker,prob_cal,prob_raw,prob_market FROM snapshots "
        "WHERE result IS NULL").fetchall()
    tickers = {t[1] for t in open_trades} | {s[1] for s in open_snaps}
    if not tickers:
        print("Nothing to settle yet.")
        return

    results = {}
    for tk in sorted(tickers):
        try:
            m = fetch_market(tk)
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] fetch {tk}: {e}")
            continue
        if m.get("status") in ("settled", "finalized") and m.get("result") in ("yes", "no"):
            results[tk] = m["result"]

    settled_n, pnl_sum = 0, 0.0
    for tid, tk, side, n, cost, fee in open_trades:
        if tk not in results:
            continue
        won = (results[tk] == "yes") == (side == "YES")
        pnl = round((n - cost - fee) if won else (-cost - fee), 2)
        con.execute("UPDATE trades SET status='settled', result=?, pnl=? WHERE id=?",
                    (results[tk], pnl, tid))
        settled_n += 1
        pnl_sum += pnl
        print(f"  {tk:<30} {side:<4} -> {results[tk].upper():<3}  P&L {pnl:+8.2f}")

    for sid, tk, pc, pr, pm in open_snaps:
        if tk not in results:
            continue
        o = 1.0 if results[tk] == "yes" else 0.0
        con.execute(
            "UPDATE snapshots SET result=?, brier_cal=?, brier_raw=?, "
            "brier_market=? WHERE id=?",
            (results[tk], (pc - o) ** 2 if pc is not None else None,
             (pr - o) ** 2 if pr is not None else None,
             (pm - o) ** 2 if pm is not None else None, sid))

    con.commit()
    con.close()
    print(f"\nSettled {settled_n} paper trades. Session P&L: {pnl_sum:+.2f} (virtual).")


# ---------------------------------------------------------------------------
# COMMAND: report
# ---------------------------------------------------------------------------

def cmd_report():
    con = db_connect()
    trades = con.execute(
        "SELECT city,event_date,cost,fee,pnl FROM trades "
        "WHERE status='settled' ORDER BY event_date").fetchall()
    n_open = con.execute(
        "SELECT COUNT(*) FROM trades WHERE status='open'").fetchone()[0]
    snaps = con.execute(
        "SELECT prob_cal,brier_cal,brier_raw,brier_market,result,intraday "
        "FROM snapshots WHERE result IS NOT NULL").fetchall()
    con.close()

    print("=" * 66)
    print("PAPER-TRADING REPORT — V3")
    print("=" * 66)
    if not trades and not snaps:
        print("No settled data yet. Run scan daily; settle the next morning.")
        return

    if trades:
        pnl = sum(t[4] for t in trades)
        cost = sum(t[2] for t in trades)
        fees = sum(t[3] for t in trades)
        wins = sum(1 for t in trades if t[4] > 0)
        print(f"Settled paper trades : {len(trades)}   (still open: {n_open})")
        print(f"Win rate             : {wins}/{len(trades)} = "
              f"{wins/len(trades)*100:.1f}%")
        print(f"Capital cycled       : ${cost:,.2f}   Fees: ${fees:,.2f}")
        print(f"NET PAPER P&L        : ${pnl:+,.2f}  "
              f"({pnl/CONFIG['bankroll']*100:+.1f}% of ${CONFIG['bankroll']:.0f})")

        by_city = {}
        for t in trades:
            by_city.setdefault(t[0], []).append(t[4])
        print("\nBy city:")
        for c, ps in sorted(by_city.items()):
            print(f"  {c:<5} trades {len(ps):>3}   P&L {sum(ps):+9.2f}")

        cum, by_date = 0.0, {}
        for t in trades:
            by_date[t[1]] = by_date.get(t[1], 0.0) + t[4]
        print("\nEquity curve (cumulative):")
        for d in sorted(by_date):
            cum += by_date[d]
            print(f"  {d}  {cum:+9.2f}  {'#' * min(40, int(abs(cum)/5)+1)}")

    if snaps:
        bc = [s[1] for s in snaps if s[1] is not None]
        br = [s[2] for s in snaps if s[2] is not None]
        bm = [s[3] for s in snaps if s[3] is not None]
        bci = [s[1] for s in snaps if s[1] is not None and s[5]]
        bmi = [s[3] for s in snaps if s[3] is not None and s[5]]
        print("\nForecast skill — Brier score (LOWER is better, 0 = perfect):")
        if br:
            print(f"  Raw member voting  : {statistics.fmean(br):.4f}")
        if bc:
            print(f"  Calibrated model   : {statistics.fmean(bc):.4f}   <- v3 engine")
        if bm:
            print(f"  Market prices      : {statistics.fmean(bm):.4f}")
        if bci and bmi:
            print(f"  Intraday-only      : model {statistics.fmean(bci):.4f} "
                  f"vs market {statistics.fmean(bmi):.4f} "
                  f"({len(bci)} conditioned predictions)")
        if bc and bm:
            verdict = ("BEATING the market — informational edge exists."
                       if statistics.fmean(bc) < statistics.fmean(bm)
                       else "NOT beating the market — no informational edge yet.")
            print(f"  >> Calibrated model is {verdict}")

        buckets = {}
        for s in snaps:
            if s[0] is None:
                continue
            b = min(9, int(s[0] * 10))
            buckets.setdefault(b, []).append(1.0 if s[4] == "yes" else 0.0)
        print("\nReliability (predicted vs what actually happened):")
        print(f"  {'predicted':<12}{'events':>8}{'actual freq':>14}")
        for b in sorted(buckets):
            os_ = buckets[b]
            print(f"  {b*10:>3}-{b*10+10:<3}%    {len(os_):>8}"
                  f"{statistics.fmean(os_)*100:>13.1f}%")

    print("\nDECISION GATE (~3 weeks, 60+ settled trades):")
    print("  PASS = net paper P&L positive AND calibrated Brier < market Brier")
    print("  FAIL = either red -> do NOT fund. Improve or stop.")


# ---------------------------------------------------------------------------
# COMMAND: demo (offline — runs the REAL v3 pipeline on canned data)
# ---------------------------------------------------------------------------

def _demo_model():
    rng = random.Random(7)
    past_mean, past_spread, obs = {}, {}, {}
    today = dt.date.today()
    for i in range(30):
        d = (today - dt.timedelta(days=30 - i)).isoformat()
        truth = 86 + rng.gauss(0, 3)
        obs[d] = int(round(truth))
        past_mean[d] = truth - 1.5 + rng.gauss(0, 0.8)   # model runs ~1.5F cool
        past_spread[d] = 1.4
    tomorrow = (today + dt.timedelta(days=1)).isoformat()
    members = {
        "gfs025":        [rng.gauss(86.0, 2.1) for _ in range(31)],
        "ecmwf_ifs025":  [rng.gauss(86.2, 1.8) for _ in range(51)],
        "icon_seamless": [rng.gauss(85.8, 2.3) for _ in range(40)],
    }
    corr = {m: compute_correction(past_mean, past_spread, obs, today)
            for m in members}
    weights = compute_weights(corr, {"gfs025": 1.0, "ecmwf_ifs025": 1.4,
                                     "icon_seamless": 0.8})
    cm = {"fut_highs": {tomorrow: members},
          "fut_spread": {tomorrow: {m: statistics.pstdev(v)
                                    for m, v in members.items()}},
          "today_rem": {m: [] for m in members},
          "corr": corr, "weights": weights,
          "obs_source": "canned demo history (station ~1.5F warmer than model)",
          "local_today": today.isoformat(),
          "local_now": dt.datetime.now(), "running_max": None}

    ev = "KXHIGHNY-" + (today + dt.timedelta(days=1)).strftime("%y%b%d").upper()

    def mk(tk, sub, st, fl, cp, ya, yb):
        return {"ticker": f"{ev}-{tk}", "event_ticker": ev, "yes_sub_title": sub,
                "strike_type": st, "floor_strike": fl, "cap_strike": cp,
                "yes_ask": ya, "yes_bid": yb, "no_ask": 100 - yb, "no_bid": 100 - ya}

    markets = [
        mk("T83",   "83F or below", "less",    None, 83.5,  8,  6),
        mk("B84.5", "84F to 85F",   "between", 84.0, 85.0, 26, 23),
        mk("B86.5", "86F to 87F",   "between", 86.0, 87.0, 36, 33),
        mk("B88.5", "88F to 89F",   "between", 88.0, 89.0, 21, 18),
        mk("B90.5", "90F to 91F",   "between", 90.0, 91.0,  9,  7),
        mk("T92",   "92F or above", "greater", 91.5, None,  4,  2),
    ]
    return {"NYC": {"model": cm, "markets": markets}}


def cmd_demo():
    print("DEMO MODE — canned data, nothing fetched, nothing saved.")
    print("The correction line now shows WHICH method won (flat bias vs")
    print("regression) on this fake history. On live scans of today's")
    print("markets you'll also see an 'intraday: running max ...' line and")
    print("a * next to conditioned rows.\n")
    global CITIES
    saved = CITIES
    CITIES = {"NYC": saved["NYC"]}
    try:
        cmd_scan(write_db=False, injected=_demo_model())
    finally:
        CITIES = saved
    print("\nIn a real scan every line is also saved to paper_trades_v3.db.")


# ---------------------------------------------------------------------------
# COMMAND: tlstest
# ---------------------------------------------------------------------------

def cmd_wipe_trades():
    """Delete all paper trades and snapshots but KEEP the self-training log
    (forecast memory) and correction history. Used once to clear the pre-v3.2
    maiden-flight ghosts before Day 1 officially starts."""
    con = db_connect()
    nt = con.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    ns = con.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
    con.execute("DELETE FROM trades")
    con.execute("DELETE FROM snapshots")
    con.commit()
    con.close()
    print(f"Wiped {nt} paper trades and {ns} snapshots.")
    print("Training memory (train_log) preserved — the engine keeps what it "
          "has learned.\nNext scan starts the clean record.")


def cmd_tlstest():
    targets = [
        ("Kalshi API",  f"{KALSHI_BASE}/exchange/status"),
        ("Open-Meteo",  OPEN_METEO_URL + "?latitude=30&longitude=-97"
                        "&hourly=temperature_2m&models=gfs025&forecast_days=1"),
        ("IEM climate", IEM_CLI_URL + "?station=KNYC&year=2026"),
        ("OM archive",  OM_ARCHIVE_URL + "?latitude=30&longitude=-97"
                        "&daily=temperature_2m_max&start_date=2026-07-01"
                        "&end_date=2026-07-02"),
        ("NWS live obs", NWS_OBS_URL.format(icao="KNYC") + "?limit=1"),
    ]
    print()
    for name, url in targets:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20, context=SSL_CTX) as r:
                r.read(200)
                print(f"  {name:<12} OK (HTTP {r.status})")
        except urllib.error.HTTPError as e:
            print(f"  {name:<12} OK-TLS (server answered HTTP {e.code})")
        except Exception as e:  # noqa: BLE001
            print(f"  {name:<12} FAIL — {e}")
    print("\nAll OK / OK-TLS = ready to scan. Any FAIL = paste this whole output.")


# ---------------------------------------------------------------------------
# COMMAND: selftest
# ---------------------------------------------------------------------------

def cmd_selftest():
    ok = True

    def check(name, got, want, tol=1e-9):
        nonlocal ok
        good = (abs(got - want) <= tol) if isinstance(want, float) else (got == want)
        print(f"  [{'PASS' if good else 'FAIL'}] {name}: got {got!r}, expected {want!r}")
        ok = ok and good

    print("Running v3 self-test (no network needed)...\n")
    ref = dt.date(2026, 7, 6)

    check("parse_event_date", parse_event_date("KXHIGHNY-26JUL05"),
          dt.date(2026, 7, 5))
    check("bounds between 84-85",
          strike_bounds({"strike_type": "between", "floor_strike": 84,
                         "cap_strike": 85}), (83.5, 85.5))
    check("bounds greater 91.5",
          strike_bounds({"strike_type": "greater", "floor_strike": 91.5}),
          (91.5, None))
    check("gaussian interval N(87,1) on (86.5,88.5)",
          gaussian_interval_prob(87.0, 1.0, 86.5, 88.5), 0.62465, tol=1e-3)

    # weighted OLS recovers a known line exactly
    xs = [70.0 + i for i in range(20)]
    ys = [2.0 + 0.9 * x for x in xs]
    a, b = weighted_ols(xs, ys, [1.0] * 20)
    check("OLS slope", b, 0.9, tol=1e-9)
    check("OLS intercept", a, 2.0, tol=1e-9)

    # correction: too little history -> off
    st = compute_correction({"2026-07-01": 90.0}, {"2026-07-01": 1.0},
                            {"2026-07-01": 88}, ref)
    check("correction off when n<min", st["weightable"], False)

    # correction: constant +2F error, same-day history -> flat bias wins
    dts = [(ref - dt.timedelta(days=1)).isoformat()] * 0  # placeholder
    pm, ps, ob = {}, {}, {}
    for i in range(12):
        d = (ref - dt.timedelta(days=i + 1)).isoformat()
        pm[d] = 90.0 + (i % 3)
        ps[d] = 1.0
        ob[d] = int(88 + (i % 3))
    st = compute_correction(pm, ps, ob, ref)
    check("flat bias +2 learned (a=-2,b=1)", (round(st["a"], 6), st["b"]),
          (-2.0, 1.0))
    check("method is mean_bias", st["method"], "mean_bias")
    check("bw floor applies", st["bw"], CONFIG["bw_floor"], tol=1e-9)

    # correction: sloped errors -> regression wins and recovers the line
    pm, ps, ob = {}, {}, {}
    for i in range(20):
        d = (ref - dt.timedelta(days=1)).isoformat() if i == 0 else \
            (ref - dt.timedelta(days=i + 1)).isoformat()
        x = 70.0 + i
        pm[d] = x
        ps[d] = 1.0
        ob[d] = 2.0 + 0.9 * x
    st = compute_correction(pm, ps, ob, ref)
    check("regression chosen on sloped errors", st["method"], "regression")
    check("regression slope ~0.9", st["b"], 0.9, tol=0.02)

    # slope clamp rails
    pm2 = {k: (200.0 - v) for k, v in pm.items()}       # negative relationship
    st2 = compute_correction(pm2, ps, ob, ref)
    check("slope clamped to floor", st2["b"] >= CONFIG["slope_min"], True)

    # weights from residual sigma 1 vs 2
    w = compute_weights({"A": {"weightable": True, "sigma": 1.0},
                         "B": {"weightable": True, "sigma": 2.0}}, {})
    check("weights favor accurate model", w["A"], 0.7641, tol=1e-3)

    # intraday conditioning logic
    check("effective: obs floor wins", effective_high(85.0, 88.4, 91), 91.0)
    check("effective: remaining beats obs", effective_high(85.0, 93.2, 91), 93.2)
    check("effective: no obs -> plain", effective_high(85.0, 88.4, None), 85.0)

    # mixture via full calibrated_prob path (no intraday)
    cm = {"fut_highs": {"2026-07-07": {"m": [87.0]}},
          "fut_spread": {"2026-07-07": {"m": 1.0}},
          "today_rem": {"m": []},
          "corr": {"m": {"method": "mean_bias", "a": 0.0, "b": 1.0,
                         "sigma": 1.0, "bw": 1.0, "mean_spread": 1.0,
                         "n": 30, "weightable": True}},
          "weights": {"m": 1.0}, "local_today": "2026-07-06",
          "running_max": None}
    p, intr = calibrated_prob((86.5, 88.5), cm, "2026-07-07")
    check("calibrated_prob single member", p, 0.62465, tol=1e-3)
    check("not intraday for tomorrow", intr, False)

    # same market but TODAY with running max 91 -> bracket 86.5-88.5 collapses
    cm["local_today"] = "2026-07-07"
    cm["running_max"] = 91
    cm["today_rem"] = {"m": [88.0]}
    p, intr = calibrated_prob((86.5, 88.5), cm, "2026-07-07")
    check("intraday flag on", intr, True)
    check("obs-floor kills low bracket", p < 0.02, True)

    check("raw_prob counts pool",
          raw_prob((83.5, 85.5),
                   {"fut_highs": {"d": {"m": [float(v) for v in range(80, 90)]}}},
                   "d"), 0.2)

    # Kalshi price parsing — BOTH API generations
    check("price legacy int cents", price_of({"yes_ask": 34}, "yes_ask"), 0.34)
    check("price dollar string", price_of({"yes_ask_dollars": "0.1140"}, "yes_ask"),
          0.114, tol=1e-9)
    check("price zero = no quote",
          price_of({"yes_ask_dollars": "0.0000"}, "yes_ask") is None, True)
    check("price 1.0 placeholder = no quote",
          price_of({"no_ask_dollars": "1.0000"}, "no_ask") is None, True)
    check("price missing = None", price_of({}, "yes_ask") is None, True)
    tr = decide_trade(0.50, {"yes_ask_dollars": "0.3000", "no_ask_dollars": "0.7200"})
    check("decide_trade on dollar strings", tr is not None and tr["side"] == "YES", True)

    check("order_fee 100@50c", order_fee(100, 0.50), 1.75)
    check("per_contract_ev", per_contract_ev(0.50, 0.30), 0.1853, tol=1e-4)
    check("kelly_contracts", kelly_contracts(0.50, 0.30, 500.0), 83)
    tr = decide_trade(0.50, {"yes_ask": 30, "no_ask": 72})
    check("decide_trade fires on edge", tr is not None and tr["side"] == "YES", True)
    check("decide_trade respects threshold",
          decide_trade(0.33, {"yes_ask": 30, "no_ask": 72}), None)

    # intraday truncation: nothing below the observed floor
    check("trunc: impossible bracket is zero",
          trunc_interval_prob(75.0, 1.6, 71.5, 73.5, 74.501), 0.0)
    check("trunc: locked day concentrates",
          trunc_interval_prob(97.0, 0.4, 95.5, 97.5, 96.501), 0.881, tol=2e-3)
    check("trunc: hot member above floor",
          trunc_interval_prob(99.0, 1.2, 97.5, 99.5, 96.501), 0.566, tol=2e-3)
    check("trunc: no floor = plain gaussian",
          trunc_interval_prob(87.0, 1.0, 86.5, 88.5, None), 0.62465, tol=1e-3)

    # trade gates
    ghost = {"yes_bid_dollars": "0.0100", "yes_ask_dollars": "0.9900"}
    live = {"yes_bid_dollars": "0.2100", "yes_ask_dollars": "0.2400"}
    check("spread filter blocks ghost book", spread_ok(ghost), False)
    check("spread filter passes live book", spread_ok(live), True)
    check("curfew blocks late intraday", trade_allowed(live, True, 22), False)
    check("curfew allows daytime intraday", trade_allowed(live, True, 14), True)
    check("curfew ignores tomorrow", trade_allowed(live, False, 23), True)

    print("\n" + ("ALL TESTS PASSED — v3 engine verified." if ok
                  else "SOME TESTS FAILED — report the log."))
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------------------
# ENTRY
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Kalshi weather paper-trading engine v3")
    ap.add_argument("command",
                    choices=["scan", "settle", "report", "demo", "selftest",
                             "tlstest", "wipe_trades"])
    ap.add_argument("--insecure", action="store_true",
                    help="disable TLS certificate verification (last resort for "
                         "public paper data only — never use with real API keys)")
    args = ap.parse_args()
    init_ssl(args.insecure)
    if args.command in ("scan", "settle", "tlstest"):
        print(f"Engine   : Python {sys.version.split()[0]} at {sys.executable}")
        print(f"TLS mode : {SSL_MODE}")
        for note in SSL_NOTES:
            print(f"           {note}")
    {"scan": cmd_scan, "settle": cmd_settle, "report": cmd_report,
     "demo": cmd_demo, "selftest": cmd_selftest, "tlstest": cmd_tlstest,
     "wipe_trades": cmd_wipe_trades}[args.command]()


if __name__ == "__main__":
    main()
