"""Turn the 24-indicator engine into a readable trade plan for one stock.

Same indicators, same scoring as the Webull bot (engine/signals.py). On top of the
score this module works out:
  * a signal state (BUY SETUP / WATCH / NEUTRAL / AVOID-EXIT),
  * three entry styles (now, pullback limit, breakout trigger),
  * an ATR stop, R-multiple profit targets and a trailing stop,
  * profit-taking / exit warnings for a position you already hold,
  * how the same rules performed on this stock's recent history.
All levels are mechanical outputs of the rules, not predictions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import sd_indicators as ind
from sd_signals import INDICATOR_GROUPS, composite_score, equal_weight_score, indicator_votes, rolling_ic_weights


@dataclass
class Settings:
    entry_threshold: float = 0.10
    exit_threshold: float = -0.02
    stop_atr: float = 2.0
    trail_atr: float = 3.0
    targets_r: tuple = (1.0, 2.0, 3.0)
    horizon: int = 5
    weighting: str = "learned"          # learned | equal


@dataclass
class Analysis:
    df: pd.DataFrame
    votes: pd.DataFrame
    score: pd.Series
    weights: pd.Series                  # weights in effect on the last bar
    weighting_used: str
    lines: dict                         # overlay series for charts
    state: str
    state_detail: str
    group_scores: dict
    plan: dict
    levels: dict
    history: dict = field(default_factory=dict)


def analyze(df: pd.DataFrame, s: Settings, symbol: str = "X") -> Analysis:
    if len(df) < 120:
        raise ValueError(f"Only {len(df)} bars — need at least 120. Pick a longer timeframe.")
    votes = indicator_votes(df)
    weighting_used = s.weighting
    window = int(min(252, max(100, len(df) // 3)))
    if s.weighting == "learned" and len(df) >= window + s.horizon + 50:
        W = rolling_ic_weights({symbol: votes}, {symbol: df}, horizon=s.horizon, window=window,
                               min_ic=0.02, refit_every=max(10, window // 12))
        score = composite_score(votes, W)
        last_w = W.iloc[-1]
        if last_w.abs().sum() == 0:            # nothing was predictive -> fall back
            weighting_used = "equal (no indicator was predictive on this history)"
            score, last_w = equal_weight_score(votes), _equal_weights(votes)
    else:
        weighting_used = "equal" if s.weighting == "equal" else "equal (not enough history to learn)"
        score, last_w = equal_weight_score(votes), _equal_weights(votes)

    c = df["close"]
    a = ind.atr(df, 14)
    bb = ind.bollinger(c)
    m = ind.macd(c)
    lines = {
        "ema20": ind.ema(c, 20), "ema50": ind.ema(c, 50), "sma200": ind.sma(c, 200),
        "vwap": ind.rolling_vwap(df, 20), "bb_upper": bb["upper"], "bb_lower": bb["lower"], "bb_mid": bb["mid"],
        "supertrend_dir": ind.supertrend(df), "atr": a, "rsi": ind.rsi(c, 14),
        "macd": m["macd"], "macd_signal": m["signal"], "macd_hist": m["hist"],
        "donchian_hi": ind.donchian(df, 20)["upper"], "donchian_lo": ind.donchian(df, 20)["lower"],
        "adx": ind.adx(df)["adx"],
    }
    last = df.index[-1]
    price = float(c.iloc[-1])
    atr_now = float(a.iloc[-1])
    sc = float(score.iloc[-1])
    sc_prev = float(score.iloc[-4]) if len(score) > 4 else sc

    groups = {g: float(votes[[x for x in cols if x in votes]].iloc[-1].mean()) for g, cols in INDICATOR_GROUPS.items()}
    bullish_groups = sum(v > 0.1 for v in groups.values())

    # ---- state ----
    if sc >= s.entry_threshold and bullish_groups >= 3:
        state = "BUY SETUP"
        detail = f"Score {sc:+.2f} is above the {s.entry_threshold:+.2f} entry line and {bullish_groups}/5 indicator groups agree."
    elif sc >= s.entry_threshold:
        state = "WATCH"
        detail = f"Score {sc:+.2f} is above the entry line, but only {bullish_groups}/5 groups agree — wait for confirmation."
    elif sc <= s.exit_threshold:
        state = "AVOID / EXIT"
        detail = f"Score {sc:+.2f} is below the {s.exit_threshold:+.2f} exit line. Indicators lean bearish."
    elif sc > sc_prev and sc > 0:
        state = "WATCH"
        detail = f"Score {sc:+.2f} is rising toward the entry line ({s.entry_threshold:+.2f})."
    else:
        state = "NEUTRAL"
        detail = f"Score {sc:+.2f} — no edge either way. Mixed signals."

    # ---- levels ----
    ema20, vwap = float(lines["ema20"].iloc[-1]), float(lines["vwap"].iloc[-1])
    dc_hi = float(lines["donchian_hi"].iloc[-1])
    swing_low = float(df["low"].iloc[-10:].min())
    cands = [v for v in (ema20, vwap) if np.isfinite(v)]
    pull = max(cands) if cands else price
    pullback = pull if pull < price else price - 0.5 * atr_now
    breakout = dc_hi + 0.05 * atr_now if np.isfinite(dc_hi) and dc_hi > price else None

    def bracket(entry: float) -> dict:
        stop = entry - s.stop_atr * atr_now
        r = entry - stop
        return {"entry": entry, "stop": stop, "risk_per_share": r,
                "targets": [entry + k * r for k in s.targets_r]}

    resist = sorted({round(x, 4) for x in [dc_hi, float(bb["upper"].iloc[-1]),
                                            float(df["high"].iloc[-60:].max())] if np.isfinite(x) and x > price})
    support = sorted({round(x, 4) for x in [swing_low, float(bb["lower"].iloc[-1]), ema20, vwap,
                                             float(lines["sma200"].iloc[-1])] if np.isfinite(x) and x < price},
                     reverse=True)
    plan = {
        "now": bracket(price),
        "pullback": bracket(pullback),
        "breakout": bracket(breakout) if breakout else None,
        "trail_stop": price - s.trail_atr * atr_now,
        "atr": atr_now,
    }
    first_res = resist[0] if resist else None
    plan["resistance_warning"] = (first_res is not None and first_res < plan["now"]["targets"][0])
    levels = {"resistance": resist, "support": support, "price": price, "time": last}

    a_ = Analysis(df, votes, score, last_w, weighting_used, lines, state, detail, groups, plan, levels)
    a_.history = signal_history(df, score, a, s)
    return a_


def _equal_weights(votes: pd.DataFrame) -> pd.Series:
    w = pd.Series(0.0, index=votes.columns)
    for cols in INDICATOR_GROUPS.values():
        cols = [x for x in cols if x in w]
        w[cols] = 1 / len(INDICATOR_GROUPS) / len(cols)
    return w


def position_check(an: Analysis, entry_price: float, s: Settings, highest_since_entry: float | None = None) -> dict:
    """Profit-taking / exit guidance for a position you already hold."""
    price = an.levels["price"]
    atr_now = an.plan["atr"]
    stop = entry_price - s.stop_atr * atr_now
    r = entry_price - stop
    r_now = (price - entry_price) / r if r > 0 else 0.0
    hi = max(highest_since_entry or price, price)
    trail = hi - s.trail_atr * atr_now
    targets = [entry_price + k * r for k in s.targets_r]
    hit = [i + 1 for i, t in enumerate(targets) if price >= t]

    warnings = []
    sc = float(an.score.iloc[-1])
    if sc <= s.exit_threshold:
        warnings.append(("EXIT", f"Composite score {sc:+.2f} dropped below the exit line."))
    rsi = float(an.lines["rsi"].iloc[-1])
    if rsi >= 75:
        warnings.append(("TAKE PROFIT", f"RSI {rsi:.0f} — overbought."))
    if price >= float(an.lines["bb_upper"].iloc[-1]):
        warnings.append(("TAKE PROFIT", "Price is at/above the upper Bollinger band."))
    st_dir = an.lines["supertrend_dir"]
    if st_dir.iloc[-1] < 0 and st_dir.iloc[-2] > 0:
        warnings.append(("EXIT", "Supertrend just flipped down."))
    mh = an.lines["macd_hist"]
    if mh.iloc[-1] < 0 <= mh.iloc[-2]:
        warnings.append(("CAUTION", "MACD crossed below its signal line."))
    if price <= max(stop, trail if hit else stop):
        warnings.append(("EXIT", "Price is at or below your stop."))

    if not hit:
        action = "Hold. Keep the initial stop."
        active_stop = stop
    elif hit == [1]:
        action = "Target 1 reached: consider taking 1/3 off and moving the stop to breakeven."
        active_stop = max(entry_price, trail)
    elif len(hit) == 2:
        action = "Target 2 reached: consider taking another 1/3 off; trail the rest."
        active_stop = max(entry_price + r, trail)
    else:
        action = "Target 3 reached: trail the final third or take full profit."
        active_stop = max(entry_price + 2 * r, trail)
    return {"r_now": r_now, "pnl_pct": (price / entry_price - 1) * 100, "initial_stop": stop,
            "trail_stop": trail, "active_stop": active_stop, "targets": targets, "hit": hit,
            "action": action, "warnings": warnings}


def signal_history(df: pd.DataFrame, score: pd.Series, atr: pd.Series, s: Settings) -> dict:
    """Replay the rules on loaded history: enter next bar's open when the score crosses
    above the entry line; 1/3 off at T1 and T2, stop to breakeven after T1, rest trails
    (or exits when score < exit line). Results in R (multiples of initial risk)."""
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    sc, a = score.values, atr.values
    idx = df.index
    trades, marks = [], []
    in_pos = False
    warm = 60
    for i in range(warm, len(df) - 1):
        if not in_pos:
            if sc[i] >= s.entry_threshold and sc[i - 1] < s.entry_threshold and np.isfinite(a[i]):
                e = o[i + 1]
                r = s.stop_atr * a[i]
                stop, tg = e - r, [e + k * r for k in s.targets_r]
                left, realised, hi_ = 1.0, 0.0, e
                in_pos, entry_i = True, i + 1
                marks.append(("buy", idx[i + 1], e, "BUY"))
            continue
        j = i
        if j < entry_i:
            continue
        hi_ = max(hi_, h[j])
        exit_px, why = None, None
        if l[j] <= stop:
            exit_px, why = min(o[j], stop), "stop"
        else:
            for k, t in enumerate(tg[:2]):
                if left > 1 - (k + 1) / 3 + 1e-9 and h[j] >= t:
                    realised += (t - e) / r / 3
                    left -= 1 / 3
                    marks.append(("tp", idx[j], t, f"T{k + 1} ⅓"))
                    stop = max(stop, e if k == 0 else e + r)
            stop = max(stop, hi_ - s.trail_atr * a[j]) if left < 1 else stop
            if sc[j] <= s.exit_threshold:
                exit_px, why = c[j], "signal"
        if exit_px is not None:
            realised += left * (exit_px - e) / r
            trades.append({"entry_time": idx[entry_i], "exit_time": idx[j], "entry": e, "exit": exit_px,
                           "R": realised, "reason": why})
            lab = {"stop": "STOP" if left == 1 else "TRAIL", "signal": "EXIT"}[why]
            marks.append(("stop" if why == "stop" else "exit", idx[j], exit_px, lab))
            in_pos = False
    t = pd.DataFrame(trades)
    out = {"trades": t, "marks": marks, "n": len(t)}
    if len(t):
        wins = t[t.R > 0]
        out.update(win_rate=len(wins) / len(t) * 100, avg_R=t.R.mean(), total_R=t.R.sum(),
                   best_R=t.R.max(), worst_R=t.R.min(),
                   profit_factor=(wins.R.sum() / -t[t.R <= 0].R.sum()) if (t.R <= 0).any() and t[t.R <= 0].R.sum() < 0 else float("inf"))
    return out
