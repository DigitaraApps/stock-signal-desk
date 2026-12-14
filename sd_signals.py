"""Turn every indicator into a normalised vote in [-1, +1] and combine them.

Why not just "buy when everything is bullish"?  Many indicators are near-copies of
each other (RSI, Stochastic, Williams %R, CCI all measure the same thing), so a naive
vote count is really one opinion counted five times.  And whether an indicator works
at all changes over time.  So the engine:

  1. builds a vote per indicator (signed, scaled, look-ahead free),
  2. measures, on a rolling *past-only* window, how well each vote predicted the
     next `horizon` bars' return (the information coefficient, IC),
  3. weights each vote by its recent IC (zero if it has not been predictive),
  4. sums into one composite score per bar.

Everything at bar t uses only data available at the close of bar t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import sd_indicators as ind


def _squash(x: pd.Series, scale: float) -> pd.Series:
    return np.tanh(x / scale)


def indicator_votes(df: pd.DataFrame) -> pd.DataFrame:
    """One column per indicator, each in [-1, 1]. +1 = bullish."""
    c = df["close"]
    a = ind.atr(df, 14)
    v = pd.DataFrame(index=df.index)

    # ---- Trend ----
    v["sma_50_200"] = np.sign(ind.sma(c, 50) - ind.sma(c, 200))
    v["price_vs_sma200"] = _squash((c - ind.sma(c, 200)) / a, 3)
    v["ema_12_26"] = _squash((ind.ema(c, 12) - ind.ema(c, 26)) / a, 1)
    m = ind.macd(c)
    v["macd_hist"] = _squash(m["hist"] / a, 0.25)
    ad = ind.adx(df)
    v["adx_dmi"] = np.sign(ad["pdi"] - ad["mdi"]) * (ad["adx"].clip(0, 50) / 50)
    v["supertrend"] = ind.supertrend(df)
    ich = ind.ichimoku(df)
    cloud_top = ich[["span_a", "span_b"]].max(axis=1)
    cloud_bot = ich[["span_a", "span_b"]].min(axis=1)
    v["ichimoku"] = np.where(c > cloud_top, 1.0, np.where(c < cloud_bot, -1.0, 0.0)) * 0.5 + \
        np.sign(ich["tenkan"] - ich["kijun"]) * 0.5
    dc = ind.donchian(df, 20)
    v["donchian_breakout"] = np.where(c > dc["upper"], 1.0, np.where(c < dc["lower"], -1.0, 0.0))

    # ---- Momentum ----
    v["roc_12"] = _squash(ind.roc(c, 12), 8)
    v["mom_63"] = _squash(c.pct_change(63), 0.15)          # ~3-month momentum
    v["mom_252_21"] = _squash(c.shift(21) / c.shift(252) - 1, 0.3)  # 12-1 month momentum

    # ---- Oscillators (mean reversion: oversold = bullish) ----
    v["rsi_14"] = -_squash(ind.rsi(c, 14) - 50, 20)
    v["rsi_2"] = -_squash(ind.rsi(c, 2) - 50, 30)
    st = ind.stochastic(df)
    v["stoch"] = -_squash(st["k"] - 50, 30)
    v["williams_r"] = -_squash(ind.williams_r(df) + 50, 30)
    v["cci"] = -_squash(ind.cci(df), 150)
    bb = ind.bollinger(c)
    v["bollinger_pctb"] = -_squash(bb["pctb"] - 0.5, 0.5)
    kc = ind.keltner(df)
    v["keltner"] = -_squash((c - kc["mid"]) / a, 2)

    # ---- Volume ----
    o = ind.obv(df)
    v["obv_trend"] = np.sign(ind.ema(o, 10) - ind.ema(o, 30))
    v["mfi"] = -_squash(ind.mfi(df) - 50, 25)
    v["cmf"] = _squash(ind.cmf(df), 0.15)
    v["vwap20"] = _squash((c - ind.rolling_vwap(df, 20)) / a, 2)
    rel_vol = df["volume"] / df["volume"].rolling(20).mean()
    v["volume_thrust"] = _squash((rel_vol - 1).clip(lower=0), 1) * np.sign(c.diff())

    # ---- Volatility regime ----
    bw = (bb["upper"] - bb["lower"]) / bb["mid"]
    squeeze = bw < bw.rolling(120).quantile(0.2)
    v["squeeze_breakout"] = np.where(squeeze.shift(1).fillna(False).astype(bool), np.sign(c.diff()), 0.0)

    return v.astype(float)


INDICATOR_GROUPS = {
    "trend": ["sma_50_200", "price_vs_sma200", "ema_12_26", "macd_hist", "adx_dmi",
              "supertrend", "ichimoku", "donchian_breakout"],
    "momentum": ["roc_12", "mom_63", "mom_252_21"],
    "mean_reversion": ["rsi_14", "rsi_2", "stoch", "williams_r", "cci", "bollinger_pctb", "keltner"],
    "volume": ["obv_trend", "mfi", "cmf", "vwap20", "volume_thrust"],
    "volatility": ["squeeze_breakout"],
}


def forward_return(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Return from close[t] to close[t+horizon]. FUTURE data — only used for scoring past bars."""
    return df["close"].shift(-horizon) / df["close"] - 1


def rolling_ic_weights(votes_by_symbol: dict[str, pd.DataFrame],
                       prices_by_symbol: dict[str, pd.DataFrame],
                       horizon: int = 5, window: int = 252, min_ic: float = 0.02,
                       refit_every: int = 21) -> pd.DataFrame:
    """Per-date indicator weights learned from the past only, pooled across symbols.

    At date t, the pair (vote[t-h-k], return[t-h-k -> t-k]) is fully known for k>=0,
    so we correlate votes lagged by `horizon` with realised trailing returns.
    """
    ics = []
    for sym, votes in votes_by_symbol.items():
        px = prices_by_symbol[sym]["close"]
        realised = px / px.shift(horizon) - 1          # return ending today, known today
        lagged = votes.shift(horizon)                   # the vote that "called" it
        ic = lagged.rolling(window, min_periods=window // 2).corr(realised)
        ics.append(ic)
    ic = pd.concat(ics).groupby(level=0).mean().sort_index()

    # Only refit every `refit_every` bars (cheaper, steadier, more like live use)
    keep = np.zeros(len(ic), dtype=bool)
    keep[::refit_every] = True
    ic = ic.where(pd.Series(keep, index=ic.index), np.nan).ffill()

    w = ic.where(ic.abs() >= min_ic, 0.0)               # ignore non-predictive votes
    # Cap each group's total weight so 7 correlated oscillators don't drown the rest
    for cols in INDICATOR_GROUPS.values():
        cols = [c for c in cols if c in w]
        g = w[cols].abs().sum(axis=1)
        scale = (g.clip(lower=1e-9).rdiv(0.35)).clip(upper=1.0)  # group total <= 0.35
        w[cols] = w[cols].mul(scale, axis=0)
    norm = w.abs().sum(axis=1).replace(0, np.nan)
    return w.div(norm, axis=0).fillna(0.0)


def composite_score(votes: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    w = weights.reindex(votes.index).ffill().fillna(0.0)
    return (votes[w.columns].fillna(0.0) * w).sum(axis=1)


def equal_weight_score(votes: pd.DataFrame) -> pd.Series:
    """Simple baseline: each indicator group gets equal say."""
    parts = [votes[[c for c in cols if c in votes]].mean(axis=1) for cols in INDICATOR_GROUPS.values()]
    return pd.concat(parts, axis=1).mean(axis=1)
