"""Run after the market closes. Lists the levels to watch next session for every stock in
watchlist.txt and saves tomorrow_levels.csv. Places no orders.     python tomorrow.py"""
import pandas as pd
import strats as s
import trading_bot as b
import watchlist as w

CAPITAL, LEVERAGE = 1000.0, 5.0
WORD = {1: "UP", -1: "DOWN", 0: "sideways"}


def row(name, m5, h1, d1):
    day = m5[m5.index.date == m5.index[-1].date()]
    high, low, close = day.High.max(), day.Low.min(), day.Close.iloc[-1]
    daily, hourly = s.trend(d1.tail(90)), s.trend(h1.tail(80))
    shares = int(CAPITAL * LEVERAGE // close)
    agree = daily if daily == hourly and daily != 0 else 0
    return {"Stock": name, "Date": f"{day.index[-1]:%d %b}", "Close": round(close, 2),
            "High (PDH)": round(high, 2), "Low (PDL)": round(low, 2),
            "1D": WORD[daily], "1H": WORD[hourly],
            "Watch": {1: "LONG", -1: "SHORT", 0: "-"}[agree], "Max shares": shares,
            # a sweep entry needs 3 shares; charges weigh less with more shares
            "Priority": 2 * (agree != 0) + (shares >= 3) + (shares >= 8),
            "Range %": round((high - low) / close * 100, 1)}


def build(symbols, progress=None):
    rows, notes = [], []
    for n, sym in enumerate(symbols, 1):
        name = sym.split(".")[0]
        if progress:
            progress(n / len(symbols), name)
        try:
            m5 = b.fetch(sym, "5m", "5d")
            h1, d1 = b.fetch(sym, "60m", "180d"), b.fetch(sym, "1d", "3y")
            if len(m5) < 50 or min(len(h1), len(d1)) < 50:
                raise ValueError("not enough data")
            rows.append(row(name, m5, h1, d1))
        except Exception as e:
            notes.append(f"{name} skipped: {type(e).__name__} {e}")
    table = pd.DataFrame(rows)
    if len(table):
        table = table.sort_values(["Priority", "Range %"], ascending=False)
    return table, notes


def tab(symbols):
    """The same list inside the app."""
    import streamlit as st
    st.write("**Levels to watch next session.** Use it after 3:30 pm.")
    if st.button("Make tomorrow's list", type="primary", width="stretch", key="tm_go"):
        bar = st.progress(0.0)
        st.session_state.tomorrow = build(
            symbols, lambda share, name: bar.progress(share, text=f"Loading {name}"))
        bar.empty()
    if "tomorrow" not in st.session_state:
        st.info("Tap the button. It can take a minute or more.")
        return
    table, notes = st.session_state.tomorrow
    if not len(table):
        st.error("No stock data came back. Try again later.")
    else:
        st.write("Data up to: **" + ", ".join(sorted(table.Date.unique())) + "**")
        st.dataframe(table.drop(columns="Date"), hide_index=True, width="stretch")
        st.caption("PDH and PDL are the last session's high and low: tomorrow's sweep "
                   "levels. Watch says LONG or SHORT only when the 1D and 1H trends agree. "
                   "Priority says what to watch first, not what will win.")
        st.download_button("Download list", table.to_csv(index=False),
                           "tomorrow_levels.csv", "text/csv", key="tm_dl")
    if notes:
        with st.expander("Not checked"):
            st.text("\n".join(notes))


def main():
    symbols, _ = w.read_watchlist("watchlist.txt")
    table, notes = build(symbols)
    for note in notes:
        print(note)
    if not len(table):
        print("No data downloaded.")
        return
    table.to_csv("tomorrow_levels.csv", index=False)
    print(table.to_string(index=False))
    print("\nSaved tomorrow_levels.csv. Priority says what to watch first, not what will win.")


if __name__ == "__main__":
    main()
