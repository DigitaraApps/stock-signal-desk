"""Market data providers. Each returns a DataFrame indexed by timestamp (America/New_York)
with columns open, high, low, close, volume — oldest first.

  yahoo   free, no key, US + Canadian (.TO) tickers. Near real-time for most US stocks,
          but unofficial: can be slow, delayed for some exchanges, or rate-limited on cloud hosts.
  alpaca  free key, real-time US stocks from the IEX exchange (IEX volume is a small slice
          of the total market, so volume-based indicators are less reliable).
  webull  your Webull OpenAPI keys, if Webull grants your account API access.
  demo    synthetic prices for trying the app offline. NOT real data.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

ET = "America/New_York"
COLS = ["open", "high", "low", "close", "volume"]

# timeframe -> settings per provider
TIMEFRAMES = {
    "1m":  {"yahoo": ("1m", "7d"),    "alpaca": ("1Min", 6),    "webull": "M1",  "minutes": 1},
    "5m":  {"yahoo": ("5m", "60d"),   "alpaca": ("5Min", 45),   "webull": "M5",  "minutes": 5},
    "15m": {"yahoo": ("15m", "60d"),  "alpaca": ("15Min", 90),  "webull": "M15", "minutes": 15},
    "1h":  {"yahoo": ("60m", "730d"), "alpaca": ("1Hour", 365), "webull": "M60", "minutes": 60},
    "1d":  {"yahoo": ("1d", "10y"),   "alpaca": ("1Day", 3650), "webull": "D",   "minutes": 390},
}


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    df = df[COLS].astype(float)
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df.index = idx.tz_convert(ET)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[(df["close"] > 0)].dropna()


# ---------------- Yahoo ----------------
def fetch_yahoo(symbol: str, timeframe: str, extended_hours: bool = False) -> pd.DataFrame:
    import yfinance as yf
    interval, period = TIMEFRAMES[timeframe]["yahoo"]
    df = yf.Ticker(symbol).history(period=period, interval=interval, prepost=extended_hours,
                                   auto_adjust=True, actions=False)
    if df is None or df.empty:
        raise ValueError(f"Yahoo returned no data for {symbol}. Check the ticker (TSX stocks end in .TO).")
    return _finish(df)


# ---------------- Alpaca ----------------
def fetch_alpaca(symbol: str, timeframe: str, extended_hours: bool = False) -> pd.DataFrame:
    import requests
    key = os.environ.get("ALPACA_API_KEY") or _secret("ALPACA_API_KEY")
    sec = os.environ.get("ALPACA_API_SECRET") or _secret("ALPACA_API_SECRET")
    if not (key and sec):
        raise ValueError("Set ALPACA_API_KEY and ALPACA_API_SECRET (free at alpaca.markets).")
    tf, days = TIMEFRAMES[timeframe]["alpaca"]
    start = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    url = f"https://data.alpaca.markets/v2/stocks/{symbol.upper()}/bars"
    params = {"timeframe": tf, "start": start, "limit": 10000, "feed": "iex", "adjustment": "all"}
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec}
    rows = []
    for _ in range(20):
        r = requests.get(url, params=params, headers=headers, timeout=15)
        if r.status_code != 200:
            raise ValueError(f"Alpaca error {r.status_code}: {r.text[:200]}")
        body = r.json()
        rows += body.get("bars") or []
        if not body.get("next_page_token"):
            break
        params["page_token"] = body["next_page_token"]
    if not rows:
        raise ValueError(f"Alpaca returned no bars for {symbol} (US-listed stocks only).")
    df = pd.DataFrame(rows).rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df.index = pd.to_datetime(df["t"], utc=True)
    df = _finish(df)
    if timeframe != "1d" and not extended_hours:
        t = df.index.time
        df = df[(t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())]
    return df


# ---------------- Webull ----------------
def fetch_webull(symbol: str, timeframe: str, extended_hours: bool = False) -> pd.DataFrame:
    from webull.core.client import ApiClient
    from webull.data.data_client import DataClient
    key = os.environ.get("WEBULL_APP_KEY") or _secret("WEBULL_APP_KEY")
    sec = os.environ.get("WEBULL_APP_SECRET") or _secret("WEBULL_APP_SECRET")
    region = os.environ.get("WEBULL_REGION", "us")
    endpoint = os.environ.get("WEBULL_ENDPOINT", "api.webull.com")
    if not (key and sec):
        raise ValueError("Set WEBULL_APP_KEY and WEBULL_APP_SECRET.")
    client = ApiClient(key, sec, region)
    client.add_endpoint(region, endpoint)
    dc = DataClient(client)
    sessions = ["PRE", "RTH", "ATH"] if extended_hours else ["RTH"]
    res = dc.market_data.get_batch_history_bar([symbol.upper()], "US_STOCK", TIMEFRAMES[timeframe]["webull"],
                                               count="1200", trading_sessions=sessions)
    if res.status_code != 200:
        raise ValueError(f"Webull error {res.status_code}: {res.text[:200]}")
    body = res.json()
    entries = body.get("result", body) if isinstance(body, dict) else body
    rows = entries[0].get("result", []) if entries else []
    if not rows:
        raise ValueError(f"Webull returned no bars for {symbol}.")
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["time"], utc=True)
    return _finish(df)


# ---------------- Demo ----------------
def fetch_demo(symbol: str, timeframe: str, extended_hours: bool = False) -> pd.DataFrame:
    """Synthetic random-walk bars ending now. For trying the app only."""
    mins = TIMEFRAMES[timeframe]["minutes"]
    n = 1500
    seed = abs(hash((symbol.upper(), timeframe))) % (2**32)
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now(tz=ET).floor(f"{min(mins, 60)}min")
    if timeframe == "1d":
        end = end.normalize()
    freq = "B" if timeframe == "1d" else f"{mins}min"
    idx = pd.date_range(end=end, periods=n, freq=freq)
    vol = 0.012 if timeframe == "1d" else 0.0025 * np.sqrt(mins)
    drift = np.repeat(rng.normal(0, vol / 6, n // 80 + 1), 80)[:n]
    # Make the last few bars move a little with wall-clock time so refreshes look live
    tick = (pd.Timestamp.now().second % 30 - 15) / 15 * vol
    r = rng.normal(0, vol, n) + drift
    r[-1] += tick
    close = (50 + 150 * rng.random()) * np.exp(np.cumsum(r))
    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, vol / 4, n))
    hi = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
    lo = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
    v = rng.lognormal(12, 0.5, n)
    return pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": v}, index=idx)


PROVIDERS = {"yahoo": fetch_yahoo, "alpaca": fetch_alpaca, "webull": fetch_webull, "demo": fetch_demo}


def fetch(provider: str, symbol: str, timeframe: str, extended_hours: bool = False) -> pd.DataFrame:
    return PROVIDERS[provider](symbol.strip().upper(), timeframe, extended_hours)


def _secret(name: str) -> str | None:
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


# ---------------- latest trade (for 1-second updates) ----------------
def latest_trade(provider: str, symbol: str) -> tuple[float, pd.Timestamp] | None:
    """Most recent trade price and time. Returns None if the source can't provide one."""
    symbol = symbol.strip().upper()
    if provider == "alpaca":
        import requests
        key = os.environ.get("ALPACA_API_KEY") or _secret("ALPACA_API_KEY")
        sec = os.environ.get("ALPACA_API_SECRET") or _secret("ALPACA_API_SECRET")
        if not (key and sec):
            return None
        r = requests.get(f"https://data.alpaca.markets/v2/stocks/{symbol}/trades/latest",
                         params={"feed": "iex"}, timeout=5,
                         headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})
        if r.status_code != 200:
            return None
        t = r.json().get("trade") or {}
        if "p" not in t:
            return None
        return float(t["p"]), pd.Timestamp(t["t"]).tz_convert(ET)
    if provider == "yahoo":
        import yfinance as yf
        fi = yf.Ticker(symbol).fast_info
        p = fi.get("last_price") if hasattr(fi, "get") else fi["last_price"]
        return (float(p), pd.Timestamp.now(tz=ET)) if p else None
    return None   # demo / webull: the app simulates or relies on bar refreshes


def patch_last(df: pd.DataFrame, price: float, ts: pd.Timestamp, minutes: int, timeframe: str) -> pd.DataFrame:
    """Fold a live trade into the bar series: extend the forming bar, or start a new one."""
    if df.empty or not np.isfinite(price):
        return df
    df = df.copy()
    last_t = df.index[-1]
    if timeframe == "1d":
        same = ts.date() == last_t.date()
        new_t = ts.normalize()
    else:
        start = ts.floor(f"{minutes}min")
        same = start <= last_t
        new_t = start
    if same or ts < last_t:
        i = df.index[-1]
        df.at[i, "close"] = price
        df.at[i, "high"] = max(df.at[i, "high"], price)
        df.at[i, "low"] = min(df.at[i, "low"], price)
    else:
        df.loc[new_t] = {"open": price, "high": price, "low": price, "close": price, "volume": 0.0}
    return df
