"""Stock Signal Desk — live indicator signals, entry points and profit targets.

    streamlit run app.py

Uses the same 24 indicators and scoring as the Webull trading bot. It shows rule-based
levels to help YOU decide; it never places orders.
"""
from __future__ import annotations

import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
from plotly.subplots import make_subplots

from sd_plan import Settings, analyze, position_check
from sd_providers import ET, TIMEFRAMES, fetch, latest_trade, patch_last
from sd_signals import INDICATOR_GROUPS

st.set_page_config(page_title="Stock Signal Desk", page_icon="📈", layout="wide")

# ---------- palette (validated defaults) ----------
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
STATE_STYLE = {"BUY SETUP": ("#0aac23", "▲"), "WATCH": ("#f2a600", "◆"), "NEUTRAL": ("#9c9c9c", "■"),
               "AVOID / EXIT": ("#dc3c3d", "▼")}


# ---------- optional password ----------
def _pw() -> str | None:
    try:
        return st.secrets.get("APP_PASSWORD") or os.environ.get("APP_PASSWORD")
    except Exception:
        return os.environ.get("APP_PASSWORD")


if _pw() and not st.session_state.get("authed"):
    st.title("Stock Signal Desk")
    p = st.text_input("Password", type="password")
    if p and p == _pw():
        st.session_state.authed = True
        st.rerun()
    elif p:
        st.error("Wrong password.")
    st.stop()


# ---------- sidebar ----------
with st.sidebar:
    st.title("📈 Signal Desk")
    symbol = st.text_input("Ticker", value=st.session_state.get("symbol", "NVDA"),
                           help="US tickers like NVDA. Canadian: add .TO (e.g. SHOP.TO) — Yahoo only.").strip().upper()
    st.session_state.symbol = symbol
    c1, c2 = st.columns(2)
    timeframe = c1.selectbox("Timeframe", list(TIMEFRAMES), index=1,
                             help="1m = scalping, 5m/15m = day trading, 1h/1d = swing trading.")
    refresh = c2.selectbox("Refresh", ["1s (live)", "5s", "15s", "60s", "Off"], index=0,
                           help="How often the price and signals update. 1s needs Alpaca data.")
    _provs = ["yahoo", "alpaca", "webull", "demo"]
    _default = os.environ.get("DEFAULT_PROVIDER", "yahoo")
    provider = st.selectbox("Data source", _provs, index=_provs.index(_default) if _default in _provs else 0,
                            format_func={"yahoo": "Yahoo (free, no key)", "alpaca": "Alpaca IEX (free key, real-time)",
                                         "webull": "Webull OpenAPI (your keys)",
                                         "demo": "Demo (fake prices)"}.get)
    extended = st.checkbox("Include pre/after-market", value=False)

    with st.expander("Trade plan settings"):
        account = st.number_input("Account size ($)", 100.0, 10_000_000.0, 10_000.0, step=500.0)
        risk_pct = st.number_input("Risk per trade (%)", 0.1, 5.0, 1.0, step=0.1)
        stop_atr = st.slider("Stop distance (× ATR)", 1.0, 4.0, 2.0, 0.25)
        trail_atr = st.slider("Trailing stop (× ATR)", 1.5, 5.0, 3.0, 0.25)
        entry_th = st.slider("Entry score threshold", 0.02, 0.40, 0.10, 0.01)
        exit_th = st.slider("Exit score threshold", -0.30, 0.05, -0.02, 0.01)
        weighting = st.radio("Indicator weighting", ["learned", "equal"], horizontal=True,
                             help="Learned: indicators that predicted this stock's moves recently count more. "
                                  "Equal: every indicator group counts the same.")

    with st.expander("My position (for profit-taking)"):
        hold = st.checkbox("I hold this stock")
        my_entry = st.number_input("My entry price", 0.0, 1e6, 0.0, step=0.01, disabled=not hold)
        my_high = st.number_input("Highest price since entry (optional)", 0.0, 1e6, 0.0, step=0.01, disabled=not hold)

    with st.expander("Chart"):
        bars_shown = st.slider("Bars shown at start", 60, 600, 150, 10, help="Scroll or pinch the chart to see more.")
        overlays = st.multiselect("Overlays", ["EMA 20", "EMA 50", "SMA 200", "VWAP", "Bollinger"],
                                  default=["EMA 20", "EMA 50", "VWAP"])
        show_marks = st.checkbox("Show past signal entries/exits", value=True)
        plan_choice = st.radio("Entry plan drawn on chart", ["Buy now", "Pullback", "Breakout"], horizontal=True)

    st.caption("Rule-based levels from technical indicators — for your own decisions, not financial advice.")

S = Settings(entry_threshold=entry_th, exit_threshold=exit_th, stop_atr=stop_atr, trail_atr=trail_atr,
             weighting=weighting)
REFRESH_S = {"1s (live)": 1, "5s": 5, "15s": 15, "60s": 60, "Off": None}[refresh]
if provider == "yahoo" and REFRESH_S and REFRESH_S < 3:
    REFRESH_S = 3          # Yahoo blocks clients that poll every second
BAR_RELOAD_S = 60 if timeframe == "1d" else 15   # full bar history reload; live trades fill in between


# ---------- data (cached per refresh bucket) ----------
@st.cache_data(ttl=600, show_spinner=False, max_entries=200)
def load(provider, symbol, timeframe, extended, bucket):
    return fetch(provider, symbol, timeframe, extended)


def bucket() -> int:
    return int(time.time() // max(REFRESH_S or 60, BAR_RELOAD_S))


@st.cache_data(ttl=1, show_spinner=False, max_entries=50)
def live_trade(provider, symbol, sec):
    try:
        return latest_trade(provider, symbol)
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def market_context(provider, hour_bucket):
    try:
        spy = fetch(provider if provider != "webull" else "yahoo", "SPY", "1d")
        c = spy["close"]
        return {"above_200": bool(c.iloc[-1] > c.rolling(200).mean().iloc[-1]),
                "day_pct": float(c.iloc[-1] / c.iloc[-2] - 1) * 100}
    except Exception:
        return None


def fmt(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"${x:,.{nd}f}"


def shares_for(entry, stop):
    r = entry - stop
    if r <= 0:
        return 0
    q = account * risk_pct / 100 / r
    return int(min(q, account / entry))


# ---------- live chart component ----------
_live_chart = components.declare_component("live_chart", path=str(Path(__file__).parent / "live_chart"))


def _t(ts) -> int:
    """Chart time: epoch seconds shifted so the axis shows New York time."""
    ts = pd.Timestamp(ts)
    return int(ts.timestamp() + ts.utcoffset().total_seconds())


def _series(idx, vals):
    return [{"time": _t(t)} if not np.isfinite(v) else {"time": _t(t), "value": float(v)} for t, v in zip(idx, vals)]


def chart_payload(an, live_info, pc=None):
    MAXN = 700
    d = an.df.iloc[-MAXN:]
    idx = d.index
    dec = 2 if an.levels["price"] >= 1 else 4
    candles = [{"time": _t(t), "open": o, "high": h, "low": l, "close": c}
               for t, o, h, l, c in zip(idx, d.open, d.high, d.low, d.close)]
    volume = [{"time": _t(t), "value": float(v), "color": "rgba(0,184,148,.35)" if c >= o else "rgba(236,70,71,.35)"}
              for t, v, o, c in zip(idx, d.volume, d.open, d.close)]
    L = an.lines
    ov = {"EMA 20": ("ema20", BLUE, 0), "EMA 50": ("ema50", ORANGE, 0), "SMA 200": ("sma200", VIOLET, 0),
          "VWAP": ("vwap", YELLOW, 0)}
    lines = {}
    for name in overlays:
        if name == "Bollinger":
            for k in ("bb_upper", "bb_lower"):
                lines[k] = {"color": GRAY, "width": 1, "style": 2, "data": _series(idx, L[k].reindex(idx).values)}
        else:
            k, col, sty = ov[name]
            lines[k] = {"color": col, "width": 2, "style": sty, "data": _series(idx, L[k].reindex(idx).values)}

    # ----- entry / exit levels drawn on the price axis -----
    levels = []
    if pc:
        levels += [{"price": my_entry, "color": VIOLET, "width": 2, "style": 0, "title": "MY ENTRY"},
                   {"price": pc["active_stop"], "color": RED, "width": 2, "style": 0, "title": "STOP (active)"}]
        for i, t in enumerate(pc["targets"]):
            done = (i + 1) in pc["hit"]
            levels.append({"price": t, "color": AQUA, "width": 1 if done else 2, "style": 1 if done else 2,
                           "title": f"T{i + 1} {'✓' if done else ('sell ⅓' if i < 2 else 'trail')}"})
    else:
        key = {"Buy now": "now", "Pullback": "pullback", "Breakout": "breakout"}[plan_choice]
        br = an.plan.get(key) or an.plan["now"]
        go_ = an.state == "BUY SETUP"
        ent_title = {"now": "BUY NOW", "pullback": "BUY LIMIT", "breakout": "BUY STOP"}[key if an.plan.get(key) else "now"]
        levels += [{"price": br["entry"], "color": BLUE, "width": 2, "style": 0 if go_ else 2,
                    "title": ent_title if go_ else f"{ent_title} (wait)"},
                   {"price": br["stop"], "color": RED, "width": 2, "style": 0, "title": "STOP"}]
        for i, t in enumerate(br["targets"]):
            levels.append({"price": t, "color": AQUA, "width": 2, "style": 2,
                           "title": f"T{i + 1} {'sell ⅓' if i < 2 else 'trail'}"})

    # ----- markers: past signals + the current call -----
    marks = []
    if show_marks:
        t0 = idx[0]
        style = {"buy": ("belowBar", AQUA, "arrowUp"), "tp": ("aboveBar", AQUA, "circle"),
                 "stop": ("aboveBar", RED, "arrowDown"), "exit": ("aboveBar", ORANGE, "arrowDown")}
        for kind, t, px, lab in an.history["marks"]:
            if t >= t0:
                pos, col, shp = style[kind]
                marks.append({"time": _t(t), "position": pos, "color": col, "shape": shp, "text": lab})
    last_t = _t(idx[-1])
    if an.state == "BUY SETUP":
        marks.append({"time": last_t, "position": "belowBar", "color": "#0aac23", "shape": "arrowUp", "text": "BUY SETUP", "size": 2})
    elif an.state == "AVOID / EXIT":
        marks.append({"time": last_t, "position": "aboveBar", "color": "#dc3c3d", "shape": "arrowDown", "text": "EXIT / AVOID", "size": 2})
    if pc and any(l == "EXIT" for l, _ in pc["warnings"]):
        marks.append({"time": last_t, "position": "aboveBar", "color": "#dc3c3d", "shape": "arrowDown", "text": "SELL", "size": 2})
    marks.sort(key=lambda m: m["time"])

    return {
        "key": f"{symbol}|{timeframe}|{provider}|{extended}", "symbol": symbol, "tf": timeframe, "decimals": dec,
        "candles": candles, "volume": volume, "lines": lines, "levels": levels, "markers": marks,
        "score": _series(idx, an.score.reindex(idx).values), "rsi": _series(idx, L["rsi"].reindex(idx).values),
        "thresholds": {"entry": S.entry_threshold, "exit": S.exit_threshold},
        "bars_visible": bars_shown, "height_main": 520, "live": live_info,
    }


def state_banner(an):
    col, icon = STATE_STYLE.get(an.state, (GRAY, "■"))
    st.markdown(
        f"""<div style="border-left:6px solid {col};padding:10px 16px;background:#fafafa;border-radius:6px">
        <div style="font-size:26px;font-weight:700;color:{INK}">{icon} {an.state}</div>
        <div style="color:{INK2};font-size:15px">{an.state_detail}</div></div>""", unsafe_allow_html=True)


def plan_card(col, title, br, note):
    with col.container(border=True):
        st.markdown(f"**{title}**")
        if br is None:
            st.caption("Not applicable right now.")
            return
        q = shares_for(br["entry"], br["stop"])
        st.markdown(f"Entry **{fmt(br['entry'])}**  \nStop **{fmt(br['stop'])}** "
                    f"({(br['stop'] / br['entry'] - 1) * 100:.1f}%)")
        st.markdown("  \n".join(f"T{i + 1} {fmt(t)} (+{(t / br['entry'] - 1) * 100:.1f}%)"
                               for i, t in enumerate(br["targets"])))
        st.caption(f"{note} · Size for {risk_pct:g}% risk: **{q} shares** (risk {fmt(q * br['risk_per_share'])})")


# ---------- main live view ----------
tab_live, tab_ind, tab_scan, tab_hist, tab_help = st.tabs(
    ["Live signal", "Indicators", "Watchlist scanner", "Signal track record", "How it works"])


@st.fragment(run_every=REFRESH_S)
def live_view():
    mins = TIMEFRAMES[timeframe]["minutes"]
    try:
        df = load(provider, symbol, timeframe, extended, bucket())
    except Exception as e:
        st.error(f"Couldn't load {symbol}: {e}")
        return
    # ---- fold in the latest trade (every refresh) ----
    now = pd.Timestamp.now(tz=ET)
    tr = None
    if provider == "demo":
        w = st.session_state.setdefault("demo_walk", {})
        k = (symbol, timeframe)
        w[k] = w.get(k, 0.0) + float(np.random.normal(0, 0.0006))
        tr = (float(df["close"].iloc[-1]) * float(np.exp(w[k])), now)
    elif REFRESH_S:
        tr = live_trade(provider, symbol, int(time.time()))
    if tr:
        df = patch_last(df, tr[0], tr[1], mins, timeframe)
    try:
        an = analyze(df, S, symbol)
    except Exception as e:
        st.error(f"Couldn't analyse {symbol}: {e}")
        return
    st.session_state.analysis = an

    key = f"{symbol}:{timeframe}"
    prev = st.session_state.setdefault("states", {}).get(key)
    if prev and prev != an.state:
        st.toast(f"{symbol} changed: {prev} → {an.state}", icon="🔔")
    st.session_state.states[key] = an.state

    price = an.levels["price"]
    d = an.df
    today = d.index[-1].date()
    prior = d["close"][d.index.date < today]
    prev_close = prior.iloc[-1] if len(prior) else d["close"].iloc[0]
    trade_t = tr[1] if tr else d.index[-1]
    age = (now - trade_t).total_seconds()
    is_live = bool(tr) and age < 120 and provider != "demo"
    if provider == "demo":
        status = f"FAKE demo prices · {now:%H:%M:%S} ET"
    elif is_live:
        status = f"LIVE · last trade {trade_t:%H:%M:%S} ET · updated {now:%H:%M:%S}"
    elif tr:
        status = f"Market closed or no trades · last trade {trade_t:%a %H:%M} ET"
    else:
        status = (f"Delayed: bars only (no live trades from {provider}) · last bar {d.index[-1]:%H:%M} ET · "
                  f"updated {now:%H:%M:%S}")
    col, icon = STATE_STYLE.get(an.state, (GRAY, "■"))
    live_info = {"price_str": fmt(price, 2 if price >= 1 else 4), "change": float(price / prev_close - 1),
                 "change_str": f"{(price / prev_close - 1) * 100:+.2f}% today", "state": f"{icon} {an.state}",
                 "state_color": col, "status": status, "live": is_live or provider == "demo"}

    pc = position_check(an, my_entry, S, my_high or None) if (hold and my_entry > 0) else None

    st.markdown(f"<div style='color:{INK2};font-size:15px;margin:-4px 0 6px'>{an.state_detail}</div>",
                unsafe_allow_html=True)
    _live_chart(data=chart_payload(an, live_info, pc), key="live_chart", default=None)
    if provider == "yahoo":
        st.caption("Yahoo updates every 3 s at most and can lag. For true 1-second updates, choose Alpaca IEX.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Composite score", f"{an.score.iloc[-1]:+.3f}", f"{an.score.iloc[-1] - an.score.iloc[-2]:+.3f} vs prior bar")
    m2.metric("ATR (avg bar range)", f"{fmt(an.plan['atr'])} · {an.plan['atr'] / price * 100:.2f}%")
    mc = market_context(provider, int(time.time() // 3600))
    if mc:
        m3.metric("Market (SPY daily)", "Uptrend ✅" if mc["above_200"] else "Downtrend ⛔", f"{mc['day_pct']:+.2f}% today")
        if not mc["above_200"] and an.state == "BUY SETUP":
            st.warning("Broad market is below its 200-day average — the bot would skip new longs here.")

    if pc:
        st.markdown("#### My position")
        with st.container(border=True):
            k = st.columns(4)
            k[0].metric("P&L", f"{pc['pnl_pct']:+.2f}%", f"{pc['r_now']:+.2f} R")
            k[1].metric("Active stop", fmt(pc["active_stop"]))
            k[2].metric("Targets hit", ", ".join(f"T{i}" for i in pc["hit"]) or "none")
            k[3].metric("Next target", fmt(next((t for t in pc["targets"] if t > price), None)))
            st.markdown(f"**{pc['action']}**")
            for lvl, msg in pc["warnings"]:
                (st.error if lvl == "EXIT" else st.warning)(f"{lvl}: {msg}")

    st.markdown("#### Entry points")
    c = st.columns(3)
    plan_card(c[0], "Buy now (market/limit)", an.plan["now"], "Enter at the current price")
    plan_card(c[1], "Pullback limit", an.plan["pullback"], "Limit order at EMA20/VWAP support")
    plan_card(c[2], "Breakout trigger", an.plan["breakout"], "Buy-stop above the 20-bar high")
    if an.plan["resistance_warning"]:
        st.info(f"Resistance at {fmt(an.levels['resistance'][0])} sits below Target 1 — expect selling there; "
                "consider taking profit early.")
    st.markdown(
        f"**Profit-taking plan:** sell ⅓ at T1 and move the stop to breakeven · sell ⅓ at T2 · trail the last ⅓ "
        f"with a {S.trail_atr:g}×ATR stop (now {fmt(an.plan['trail_stop'])}) or exit when the score drops below "
        f"{S.exit_threshold:+.2f}.")
    lv = st.columns(2)
    lv[0].markdown("**Resistance above:** " + (" · ".join(fmt(x) for x in an.levels["resistance"][:4]) or "none nearby"))
    lv[1].markdown("**Support below:** " + (" · ".join(fmt(x) for x in an.levels["support"][:4]) or "none nearby"))


with tab_live:
    if not symbol:
        st.info("Enter a ticker in the sidebar.")
    else:
        live_view()

# ---------- indicators ----------
with tab_ind:
    an = st.session_state.get("analysis")
    if an is None:
        st.info("Load a ticker first.")
    else:
        rows = []
        for g, cols in INDICATOR_GROUPS.items():
            for cname in cols:
                v, w = float(an.votes[cname].iloc[-1]), float(an.weights.get(cname, 0))
                rows.append({"Group": g.replace("_", " "), "Indicator": cname, "Vote": v, "Weight": w,
                             "Contribution": v * w,
                             "Indicator says": "bullish" if v > 0.1 else "bearish" if v < -0.1 else "neutral",
                             "Effect on score": "↑ pushes up" if v * w > 1e-4 else "↓ pushes down" if v * w < -1e-4 else "— none"})
        t = pd.DataFrame(rows)
        st.caption(f"Weighting: **{an.weighting_used}**. Vote −1 = bearish … +1 = bullish. "
                   "Contribution = vote × weight; they add up to the composite score. A negative weight means the indicator "
                   "has recently worked in reverse on this stock, so a bearish reading pushes the score up.")
        gc = st.columns(5)
        for i, (g, v) in enumerate(an.group_scores.items()):
            gc[i].metric(g.replace("_", " ").title(), f"{v:+.2f}")
        tt = t.sort_values("Contribution")
        fig = go.Figure(go.Bar(x=tt.Contribution, y=tt.Indicator, orientation="h",
                               marker_color=np.where(tt.Contribution >= 0, BLUE, RED),
                               hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
        fig.update_layout(template="plotly_white", height=620, margin=dict(l=10, r=10, t=10, b=10))
        fig.update_xaxes(gridcolor="#eeeeee")
        l, r = st.columns([1, 1])
        l.plotly_chart(fig, width="stretch")
        r.dataframe(t.style.format({"Vote": "{:+.2f}", "Weight": "{:+.3f}", "Contribution": "{:+.4f}"}),
                    width="stretch", height=620, hide_index=True)

# ---------- scanner ----------
with tab_scan:
    wl = st.text_input("Watchlist (comma-separated)", value="NVDA, AMD, MU, AAPL, MSFT, META, TSLA, SOFI, MSTR, PLTR")
    syms = [x.strip().upper() for x in wl.split(",") if x.strip()]

    @st.fragment(run_every=60 if REFRESH_S else None)
    def scanner():
        out = []
        prog = st.progress(0.0, text="Scanning…")
        for i, sym in enumerate(syms):
            try:
                a = analyze(load(provider, sym, timeframe, extended, bucket()), S, sym)
                p = a.plan["now"]
                out.append({"Symbol": sym, "Signal": a.state, "Score": float(a.score.iloc[-1]),
                            "Price": a.levels["price"], "Entry": p["entry"], "Stop": p["stop"],
                            "T1": p["targets"][0], "T2": p["targets"][1],
                            "RSI": float(a.lines["rsi"].iloc[-1]),
                            "Groups bullish": sum(v > 0.1 for v in a.group_scores.values()),
                            "Track record (avg R)": a.history.get("avg_R", np.nan)})
            except Exception as e:
                out.append({"Symbol": sym, "Signal": f"error: {str(e)[:60]}"})
            prog.progress((i + 1) / len(syms), text=f"Scanning {sym}…")
        prog.empty()
        t = pd.DataFrame(out)
        if "Score" not in t:
            st.error("No symbols could be loaded. " + "; ".join(f"{r['Symbol']}: {r['Signal']}" for r in out[:3]))
            return
        t = t.sort_values("Score", ascending=False, na_position="last")

        def color_state(v):
            c = STATE_STYLE.get(v, (None,))[0]
            return f"color:{c};font-weight:700" if c else ""

        st.dataframe(t.style.map(color_state, subset=["Signal"]).format(
            {"Score": "{:+.3f}", "Price": "${:,.2f}", "Entry": "${:,.2f}", "Stop": "${:,.2f}", "T1": "${:,.2f}",
             "T2": "${:,.2f}", "RSI": "{:.0f}", "Track record (avg R)": "{:+.2f}"}, na_rep="–"),
            width="stretch", hide_index=True)
        st.caption(f"{timeframe} bars · refreshed {datetime.now():%H:%M:%S} · scanner refreshes at most once a minute.")

    if syms:
        scanner()

# ---------- history ----------
with tab_hist:
    an = st.session_state.get("analysis")
    if an is None:
        st.info("Load a ticker first.")
    else:
        h = an.history
        st.markdown(f"How the same rules would have done on **{symbol} · {timeframe}** over the loaded history "
                    f"({an.df.index[0]:%Y-%m-%d} → {an.df.index[-1]:%Y-%m-%d}). Results are in **R** — multiples of the "
                    "amount risked (1R = hitting the stop).")
        if not h["n"]:
            st.info("No completed signals in this history.")
        else:
            k = st.columns(5)
            k[0].metric("Signals", h["n"])
            k[1].metric("Win rate", f"{h['win_rate']:.0f}%")
            k[2].metric("Avg per trade", f"{h['avg_R']:+.2f} R")
            k[3].metric("Total", f"{h['total_R']:+.1f} R")
            k[4].metric("Profit factor", f"{h['profit_factor']:.2f}" if np.isfinite(h["profit_factor"]) else "∞")
            st.caption("Average above +0.2 R over 30+ signals suggests the setup has worked on this stock; "
                       "near zero or negative means treat its signals with suspicion. Past results don't guarantee future ones.")
            tr = h["trades"].copy()
            fig = go.Figure(go.Bar(x=list(range(1, len(tr) + 1)), y=tr.R,
                                   marker_color=np.where(tr.R >= 0, BLUE, RED),
                                   hovertemplate="Trade %{x}: %{y:+.2f} R<extra></extra>"))
            fig.update_layout(template="plotly_white", height=260, margin=dict(l=10, r=10, t=10, b=10),
                              xaxis_title="Trade #", yaxis_title="R")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(tr.iloc[::-1].style.format({"entry": "${:,.2f}", "exit": "${:,.2f}", "R": "{:+.2f}"}),
                         width="stretch", hide_index=True)

# ---------- help ----------
with tab_help:
    st.markdown(f"""
**Composite score.** The 24 indicators each vote from −1 (bearish) to +1 (bullish). With *learned* weighting, each
indicator is weighted by how well it predicted this stock's next {S.horizon} bars over the recent past (unpredictive
ones get 0; each indicator family is capped so similar oscillators can't dominate). The weighted votes add up to the score.

**Signal states**
- **BUY SETUP**: score ≥ entry line and at least 3 of 5 indicator families are bullish.
- **WATCH**: score is above the entry line without broad agreement, or it's rising toward the line.
- **NEUTRAL**: no edge.
- **AVOID / EXIT**: score below the exit line.

**Entry points**
- *Buy now*: the current price.
- *Pullback limit*: the higher of EMA20 and the 20-bar VWAP, if price is above them.
- *Breakout trigger*: just above the prior 20-bar high.

**Stop and targets.** Stop = entry − {S.stop_atr:g}×ATR. T1/T2/T3 = entry + 1/2/3 × that risk.

**Data.** Yahoo is free but unofficial and can lag or rate-limit on cloud servers. Alpaca's free key gives real-time
IEX prices for US stocks (IEX volume is only a slice of total volume). Webull works if your account has API access.

This app never places orders. Use it alongside your own judgment and your Webull connector.
""")
