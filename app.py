"""Phone-friendly watchlist scanner. Needs trading_bot.py and watchlist.py. Places no orders."""
import io
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import daily
import extras
import setups
import tomorrow
import trading_bot as b
import watchlist as w

DEFAULT = ("RELIANCE, HDFCBANK, ICICIBANK, SBIN, WIPRO, PNB, UNIONBANK, IOC, NIFTYBEES, "
           "ADANIPOWER, POWERGRID, SAIL, TECHM, JSWSTEEL, CDSL, ADANIGREEN, BAJFINANCE, "
           "AXISBANK, JPL, NTPC, TATASTEEL, HINDALCO, ONGC, BEL, BANKBARODA")


@st.cache_data(ttl=300, show_spinner=False)
def load(symbol):
    data = [b.fetch(symbol, i, p) for i, p in (("15m", "60d"), ("60m", "180d"), ("1d", "3y"))]
    if min(len(x) for x in data) < 50:
        raise ValueError("not enough data")   # errors are not cached, so a retry refetches
    return data


def symbols_from(text):
    return w.read_watchlist(io_path(text))


def io_path(text):
    import tempfile
    f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
    f.write(text)
    f.close()
    return f.name


def chart(m15, h1, d1, frame):
    w1 = d1.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                   "Close": "last", "Volume": "sum"}).dropna()
    df = {"15m": m15, "1H": h1, "1D": d1, "1W": w1}[frame].copy()
    df["EMA"] = df.Close.ewm(span=b.EMA_LEN, adjust=False).mean()
    view = df.tail(90)
    x = view.index.strftime("%d %b %H:%M" if frame in ("15m", "1H") else "%d %b %y")
    fig = go.Figure([
        go.Candlestick(x=x, open=view.Open, high=view.High, low=view.Low,
                       close=view.Close, name="Price"),
        go.Scatter(x=x, y=view.EMA, name="EMA 20", line=dict(width=2, color="#1e9bd7"))])
    if frame in ("1H", "1D"):
        zones = b.find_zones(df, b.H1 if frame == "1H" else pd.Timedelta("1D"))
        price = df.Close.iloc[-1]
        for kind, color in (("demand", "green"), ("supply", "red")):
            live = w.live_zones(zones, df, kind)
            live.sort(key=lambda z: abs((z["top"] + z["bot"]) / 2 - price))
            for z in live[:2]:
                fig.add_hrect(y0=z["bot"], y1=z["top"], fillcolor=color, opacity=0.18,
                              line_width=0)
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), dragmode=False,
                      xaxis=dict(type="category", nticks=5, rangeslider_visible=False),
                      yaxis=dict(side="right", fixedrange=True), showlegend=False)
    return fig


st.set_page_config(page_title="My Watchlist Scanner", layout="centered")
st.title("My Watchlist Scanner")
st.caption("Rule-based analysis on Yahoo data, which may be delayed. "
           "Not financial advice. Places no orders.")

saved = st.query_params.get("w", DEFAULT)
with st.expander("Watchlist and settings"):
    text = st.text_area("NSE symbols, separated by commas", saved, height=120)
    c1, c2 = st.columns(2)
    b.CAPITAL = c1.number_input("Capital ₹", 100.0, value=1000.0)
    b.MAX_RISK = c2.number_input("Max risk ₹", 1.0, value=25.0)
    b.LEVERAGE = c1.number_input("Margin (x)", 1.0, value=5.0)
    # defaults are Zerodha intraday: percentage brokerage (under ₹20 an order at this size)
    # plus taxes, about 0.107% of the position per round trip, without slippage
    b.BROKERAGE_PER_ORDER = c2.number_input("Flat brokerage ₹ per order", 0.0, value=0.0)
    b.MIN_RR = st.number_input("Minimum reward:risk after charges", 1.5, 4.0, 2.0, 0.1)
    b.OTHER_CHARGES_PCT = st.number_input(
        "Brokerage, taxes and slippage, % round trip", 0.0, value=0.107,
        format="%.3f") / 100
    st.caption("Set for Zerodha without slippage. Check current charges with your broker.")

def scanner_tab():
    if st.button("Scan watchlist", type="primary", width="stretch"):
        st.query_params["w"] = text          # bookmark the page to keep your list
        symbols, skipped = symbols_from(text)
        now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
        rows, failed = [], []
        bar = st.progress(0.0)
        for n, sym in enumerate(symbols, 1):
            bar.progress(n / max(len(symbols), 1), text=f"Scanning {sym}")
            try:
                m15, h1, d1 = load(sym)
                m15 = m15[m15.index + b.M15 <= now]
                h1 = h1[h1.index + b.H1 <= now]
                key, block = w.analyse(sym, m15, h1, d1, now)
                info = dict(line.split(":", 1) for line in block.splitlines()[1:] if ":" in line)
                rows.append(dict(sym=sym, key=key, price=m15.Close.iloc[-1],
                                 asof=m15.index[-1] + b.M15,
                                 info={k.strip(): v.strip() for k, v in info.items()},
                                 data=(m15, h1, d1)))
            except Exception as e:
                failed.append(f"{sym.split('.')[0]} ({e})")
        bar.empty()
        rows.sort(key=lambda r: r["key"], reverse=True)
        st.session_state.result = dict(rows=rows, failed=failed, skipped=skipped, at=now)

    res = st.session_state.get("result")
    if not res:
        st.info("Tap Scan watchlist to start.")
        return

    st.write(f"Scanned {res['at']:%d %b, %H:%M} IST")
    if res["failed"]:
        st.warning("Could not scan: " + ", ".join(res["failed"]))
    if res["skipped"]:
        st.warning("Skipped: " + ", ".join(res["skipped"]))
    if not res["rows"]:
        st.error("No stock data came back. Yahoo may be limiting requests. Try again later.")
        return

    st.subheader("Ranking")
    st.dataframe(pd.DataFrame([{"Stock": r["sym"].split(".")[0], "Price": round(r["price"], 2),
                                "Status": r["info"]["Status"]} for r in res["rows"]]),
                 hide_index=True, width="stretch")

    st.subheader("Stock details")
    by_name = {r["sym"].split(".")[0]: r for r in res["rows"]}
    name = st.selectbox("Choose a stock", list(by_name))
    r = by_name[name]
    st.metric(name, f"₹{r['price']:,.2f}")
    st.caption(f"Data up to {r['asof']:%d %b %H:%M} IST")
    st.write(f"**{r['info']['Status']}**")
    frame = st.radio("Timeframe", ["15m", "1H", "1D", "1W"], horizontal=True)
    st.plotly_chart(chart(*r["data"], frame), width="stretch",
                    config={"displayModeBar": False})
    st.caption("Green areas are demand and red are supply (shown on 1H and 1D).")
    labels = {"Plan": "Trade plan", "Rank": "Trend alignment", "Trend": "Trend",
              "1D zone": "Daily zones", "1H zone": "1H zones", "Levels": "Support and resistance",
              "15m": "EMA, volume and break levels", "Liquid.": "Liquidity", "FVG 15m": "15m FVG"}
    for key, label in labels.items():
        if key in r["info"]:
            st.markdown(f"**{label}**")
            st.text(r["info"][key].replace(" | ", "\n").replace("; ", "\n"))


names = symbols_from(text)[0]
tm, td, ta, tb, t1, t2, t3 = st.tabs(["Tomorrow", "Today's Trade", "All Setups",
                                      "Backtest", "Scanner", "Journal", "AI"])
with tm:
    tomorrow.tab(names)
with td:
    daily.tab(names)
with ta:
    setups.setups_tab(names)
with tb:
    setups.backtest_tab(names)
with t1:
    scanner_tab()
with t2:
    extras.journal_tab()
with t3:
    extras.ai_tab(st.session_state.get("result"))
