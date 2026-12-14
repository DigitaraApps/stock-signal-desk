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
from plotly.subplots import make_subplots

from engine.plan import Settings, analyze, position_check
from engine.providers import ET, TIMEFRAMES, fetch
from engine.signals import INDICATOR_GROUPS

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
    refresh = c2.selectbox("Auto-refresh", ["Off", "15s", "30s", "60s", "5m"], index=2)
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
        bars_shown = st.slider("Bars shown", 60, 600, 200, 20)
        overlays = st.multiselect("Overlays", ["EMA 20", "EMA 50", "SMA 200", "VWAP", "Bollinger"],
                                  default=["EMA 20", "EMA 50", "VWAP"])
        show_marks = st.checkbox("Show past signal entries/exits", value=True)

    st.caption("Rule-based levels from technical indicators — for your own decisions, not financial advice.")

S = Settings(entry_threshold=entry_th, exit_threshold=exit_th, stop_atr=stop_atr, trail_atr=trail_atr,
             weighting=weighting)
REFRESH_S = {"Off": None, "15s": 15, "30s": 30, "60s": 60, "5m": 300}[refresh]


# ---------- data (cached per refresh bucket) ----------
@st.cache_data(ttl=600, show_spinner=False, max_entries=200)
def load(provider, symbol, timeframe, extended, bucket):
    return fetch(provider, symbol, timeframe, extended)


def bucket() -> int:
    return int(time.time() // (REFRESH_S or 60))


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


# ---------- chart ----------
def price_chart(an, title):
    df = an.df.iloc[-bars_shown:]
    L = {k: v.reindex(df.index) for k, v in an.lines.items()}
    sc = an.score.reindex(df.index)
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        row_heights=[0.5, 0.1, 0.14, 0.13, 0.13],
                        subplot_titles=("", "Volume", "Composite score", "RSI 14", "MACD histogram"))
    fig.add_trace(go.Candlestick(x=df.index, open=df.open, high=df.high, low=df.low, close=df.close, name=title,
                                 increasing=dict(line=dict(color=AQUA, width=1), fillcolor=AQUA),
                                 decreasing=dict(line=dict(color=RED, width=1), fillcolor=RED)), 1, 1)
    ov = {"EMA 20": ("ema20", BLUE), "EMA 50": ("ema50", ORANGE), "SMA 200": ("sma200", VIOLET),
          "VWAP": ("vwap", YELLOW)}
    for name in overlays:
        if name == "Bollinger":
            for k in ("bb_upper", "bb_lower"):
                fig.add_trace(go.Scatter(x=df.index, y=L[k], name="Bollinger", line=dict(color=GRAY, width=1, dash="dot"),
                                         showlegend=k == "bb_upper", hovertemplate="%{y:.2f}"), 1, 1)
        else:
            k, col = ov[name]
            fig.add_trace(go.Scatter(x=df.index, y=L[k], name=name, line=dict(color=col, width=2),
                                     hovertemplate="%{y:.2f}"), 1, 1)
    # plan lines
    p = an.plan["now"]
    x0, x1 = df.index[max(0, len(df) - max(20, len(df) // 6))], df.index[-1]
    levels = [("Entry", p["entry"], BLUE, "dash"), ("Stop", p["stop"], RED, "solid")] + \
             [(f"T{i + 1}", t, AQUA, "dash") for i, t in enumerate(p["targets"])]
    for lab, y, col, dash in levels:
        fig.add_shape(type="line", x0=x0, x1=x1, y0=y, y1=y, line=dict(color=col, width=2, dash=dash), row=1, col=1)
        fig.add_annotation(x=x1, y=y, text=f" {lab} {y:,.2f}", showarrow=False, xanchor="left",
                           font=dict(size=11, color=INK), row=1, col=1)
    if show_marks:
        for kind, sym, col in (("buy", "triangle-up", AQUA), ("sell", "triangle-down", RED)):
            pts = [(t, px) for k, t, px in an.history["marks"] if k == kind and t >= df.index[0]]
            if pts:
                fig.add_trace(go.Scatter(x=[t for t, _ in pts], y=[px for _, px in pts], mode="markers",
                                         name=f"Past {kind}", marker=dict(symbol=sym, size=11, color=col,
                                                                           line=dict(color="white", width=1.5))), 1, 1)
    vol_col = np.where(df.close >= df.open, AQUA, RED)
    fig.add_trace(go.Bar(x=df.index, y=df.volume, marker_color=vol_col, name="Volume", showlegend=False,
                         hovertemplate="%{y:,.0f}"), 2, 1)
    fig.add_trace(go.Scatter(x=df.index, y=sc, name="Score", line=dict(color=BLUE, width=2), showlegend=False,
                             hovertemplate="%{y:+.3f}"), 3, 1)
    for y, d in ((S.entry_threshold, "dash"), (S.exit_threshold, "dot"), (0, "solid")):
        fig.add_hline(y=y, line=dict(color=GRAY, width=1, dash=d), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=L["rsi"], name="RSI", line=dict(color=VIOLET, width=2), showlegend=False,
                             hovertemplate="%{y:.1f}"), 4, 1)
    for y in (30, 70):
        fig.add_hline(y=y, line=dict(color=GRAY, width=1, dash="dot"), row=4, col=1)
    h = L["macd_hist"]
    fig.add_trace(go.Bar(x=df.index, y=h, marker_color=np.where(h >= 0, BLUE, RED), name="MACD hist",
                         showlegend=False, hovertemplate="%{y:+.3f}"), 5, 1)
    fig.update_layout(template="plotly_white", height=900, margin=dict(l=10, r=90, t=30, b=10),
                      hovermode="x unified", xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.03, x=0), font=dict(color=INK))
    fig.update_xaxes(showgrid=False, linecolor="#d0d0d0")
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False, tickfont=dict(color=INK2))
    for ann in fig.layout.annotations:
        if ann.text in ("Volume", "Composite score", "RSI 14", "MACD histogram"):
            ann.update(font=dict(size=12, color=INK2), x=0, xanchor="left")
    if provider != "demo":
        rb = [dict(bounds=["sat", "mon"])]
        if timeframe != "1d" and not extended:
            rb.append(dict(bounds=[16, 9.5], pattern="hour"))
        fig.update_xaxes(rangebreaks=rb)
    return fig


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
    try:
        df = load(provider, symbol, timeframe, extended, bucket())
        an = analyze(df, S, symbol)
    except Exception as e:
        st.error(f"Couldn't load {symbol}: {e}")
        return
    st.session_state.analysis = an

    # state change notification
    key = f"{symbol}:{timeframe}"
    prev = st.session_state.setdefault("states", {}).get(key)
    if prev and prev != an.state:
        st.toast(f"{symbol} changed: {prev} → {an.state}", icon="🔔")
    st.session_state.states[key] = an.state

    price = an.levels["price"]
    last_t = an.levels["time"]
    d = an.df
    prev_close = d["close"][d.index.date < last_t.date()].iloc[-1] if (d.index.date < last_t.date()).any() else d["close"].iloc[0]
    h1, h2, h3, h4 = st.columns([1.4, 1, 1, 1.4])
    h1.metric(f"{symbol} · {timeframe}", fmt(price), f"{(price / prev_close - 1) * 100:+.2f}% today")
    h2.metric("Composite score", f"{an.score.iloc[-1]:+.3f}", f"{an.score.iloc[-1] - an.score.iloc[-2]:+.3f} last bar")
    h3.metric("ATR (avg bar range)", f"{fmt(an.plan['atr'])} · {an.plan['atr'] / price * 100:.2f}%",
              help="Average true range over 14 bars — how far price typically moves per bar. Stops and targets scale with it.")
    mc = market_context(provider, int(time.time() // 3600))
    if mc:
        h4.metric("Market (SPY daily)", "Uptrend ✅" if mc["above_200"] else "Downtrend ⛔",
                  f"{mc['day_pct']:+.2f}% today", help="SPY above/below its 200-day average.")
    stale_min = (pd.Timestamp.now(tz=ET) - last_t).total_seconds() / 60
    src = "FAKE demo data" if provider == "demo" else provider.capitalize()
    st.caption(f"Last bar {last_t:%Y-%m-%d %H:%M} ET · source: {src} · refreshed {datetime.now(tz=last_t.tz):%H:%M:%S} ET"
               + (f" · ⚠ last bar is {stale_min:.0f} min old (market closed or feed delayed)"
                  if stale_min > 3 * TIMEFRAMES[timeframe]["minutes"] and timeframe != "1d" else ""))

    state_banner(an)
    if mc and not mc["above_200"] and an.state == "BUY SETUP":
        st.warning("Broad market is below its 200-day average — the bot would skip new longs here.")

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

    if hold and my_entry > 0:
        pc = position_check(an, my_entry, S, my_high or None)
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

    st.plotly_chart(price_chart(an, symbol), width="stretch", config={"displaylogo": False})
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

    @st.fragment(run_every=REFRESH_S if REFRESH_S and REFRESH_S >= 60 else (60 if REFRESH_S else None))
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
