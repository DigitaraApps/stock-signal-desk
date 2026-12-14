# Stock Signal Desk

This web app tracks the same 24 indicators and composite score as the Webull bot, in real time, for any stock. For each stock it shows:

- **Signal:** BUY SETUP, WATCH, NEUTRAL or AVOID / EXIT, plus how many indicator groups agree.
- **Three entry plans:** buy now, a pullback limit (at EMA20/VWAP) and a breakout trigger (above the 20-bar high). Each comes with a stop-loss, targets T1, T2 and T3, and a share count sized to the risk you set.
- **Profit-taking plan:** sell ⅓ at T1 and move the stop to breakeven, sell ⅓ at T2, then trail the rest. If you enter your entry price, the app shows your P&L in R, which stop is active, which targets have been hit, and exit warnings (score drop, RSI overbought, Supertrend flip, MACD cross).
- **Live chart:** candles, EMA, VWAP and Bollinger overlays, entry/stop/target lines, past signals, and panels for score, RSI and MACD.
- **Indicators tab:** every indicator's vote, its weight and how much it adds to the score.
- **Watchlist scanner:** a whole list of tickers ranked by score.
- **Signal track record:** how the same rules would have performed on this stock and timeframe, measured in R.

The app never places orders. You decide, then trade through Webull.

## Run it on your PC (Windows)
```
cd C:\path\to\signal-app
py -m pip install -r requirements.txt
py -m streamlit run app.py
```
Or double-click `run_app.bat`. The app opens at http://localhost:8501. To check it from your phone on the same Wi-Fi, go to `http://<your-PC-IP>:8501`.

## Data sources
| Source | Cost | Speed | Covers |
|---|---|---|---|
| Yahoo | free, no key | near real-time for most US stocks | US stocks + Canadian (`SHOP.TO`) |
| Alpaca IEX | free key | real-time | US stocks only. Volume comes from IEX alone, so volume indicators are weaker |
| Webull OpenAPI | your keys | real-time | only if Webull gives your account API access |
| Demo | free | fake | for trying the app |

Yahoo is unofficial and sometimes blocks cloud servers. **If you host the app online, use Alpaca.** Sign up free at alpaca.markets, copy your API key and secret, and add them as secrets (see below).

## Host it online (so you can open it anywhere)
**Option A — Streamlit Community Cloud (free, easiest)**
1. Put this folder in a **private** GitHub repo. `.gitignore` already keeps your secrets file out.
2. Go to share.streamlit.io, click **New app**, pick the repo, and set the main file to `app.py`.
3. Open **Advanced settings → Secrets** and paste in the contents of `.streamlit/secrets.toml.example` with your values filled in. Set an `APP_PASSWORD`, otherwise anyone with the link can use the app.

**Option B — Render / Railway / any Docker host (about $7/mo for always-on)**
- Deploy using the `Dockerfile` that's included.
- Set `APP_PASSWORD`, `ALPACA_API_KEY` and `ALPACA_API_SECRET` as environment variables.
- Optionally, set `DEFAULT_PROVIDER=alpaca` so the app starts on Alpaca data.

Free hosting tiers go to sleep when no one is using them. The first load after a break takes about 30 seconds.

## Using the signals sensibly
- **Check the Signal track record tab before trusting a stock.** If the average is below zero over 30+ signals, this setup hasn't worked on that stock and timeframe.
- **Watch the market filter.** The bot skips new buys when SPY is below its 200-day average.
- **Treat the levels as rules, not predictions.** The stop and targets come from volatility (ATR); they aren't a forecast of where the price will go.
