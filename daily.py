"""Today's Trade tab: one pick a day from two strategies, an analysis of every stock,
and the past record of each strategy."""
import pandas as pd
import streamlit as st
import chartview
import scorer
import strats as s
import trading_bot as b
import watchlist as w
from strategy_lab import flip


@st.cache_data(ttl=60, show_spinner=False)
def load5(symbol):
    data = [b.fetch(symbol, i, p) for i, p in (("5m", "60d"), ("60m", "180d"), ("1d", "3y"))]
    if min(len(x) for x in data) < 50:
        raise ValueError("not enough data")
    return data


def collect(symbols, now):
    by_day, stocks, notes, reasons = {}, {}, [], []
    bar = st.progress(0.0)
    for n, sym in enumerate(symbols, 1):
        name = sym.split(".")[0]
        bar.progress(n / len(symbols), text=f"Analysing {name}")
        try:
            m5, h1, d1 = load5(sym)
            m5 = m5[m5.index + s.M5 <= now]            # closed candles only
            h1 = h1[h1.index + b.H1 <= now]
            m15 = m5.resample("15min").agg(s.AGG).dropna()
            if w.data_problems(sym, m15, h1, d1, now):
                raise ValueError("data unreliable (bonus, split or gaps)")
            for date, found in s.candidates(name, m5, h1, d1, reasons).items():
                by_day.setdefault(date, []).extend(found)
            stocks[name] = (m5, h1, d1)
        except Exception as e:
            notes.append(f"{name}: {e}")
    bar.empty()
    return by_day, stocks, notes, reasons


def get_data(symbols, key):
    """One shared download for the three strategy tabs."""
    if st.button("Load / refresh data", type="primary", width="stretch", key="load_" + key):
        load5.clear()
        now = scorer.clock()
        st.session_state.strategy_data = (*collect(symbols, now), now)
        st.rerun()
    data = st.session_state.get("strategy_data")
    if not data:
        st.info("Tap Load / refresh data. It can take a minute or more.")
        return None
    if not data[0]:
        st.error("No stock data came back. Try again later.")
        st.text("\n".join(data[2]))
        return None
    return data


def status_text(c, r, today, now):
    if not today:
        return "info", f"LAST SESSION ({c['time']:%d %b}). For study only, do not place it."
    if r["status"] == "pending":
        if c["kind"] == "limit":
            until = c["time"] + c["bars"] * s.M5
            if now <= until:
                return "success", (f"ACTIVE: limit order valid until {until:%H:%M}. Cancel "
                                   "if price reaches the target first.")
        elif now <= c["time"] + s.M5:
            return "success", "ACTIVE NOW: enter at market only if price is near the entry."
        return "warning", "Waiting for newer data. Check your broker chart before acting."
    if r["status"] == "open":
        return "warning", "Already triggered and running. Do not chase it."
    return "warning", "Already finished today. No more trades."


def show_pick(c, r, today, now):
    entry, stop = abs(c["entry"]), abs(c["stop"])
    dist = c["entry"] - c["stop"]
    goal = c["target"] if c["target"] is not None else c["entry"] + c["rr"] * dist
    cost = b.charges(entry, c["qty"])
    loss = c["qty"] * dist + cost
    profit = c["qty"] * (goal - c["entry"]) - cost
    long = c["sign"] == 1
    if c["kind"] == "limit":
        action = "Buy limit" if long else "Sell (short) limit"
    else:
        action = "Buy at market near" if long else "Sell (short) at market near"
    with st.container(border=True):
        st.subheader(f"{c['symbol']} {'LONG' if long else 'SHORT'}")
        st.write(f"**{s.NAMES[c['strategy']]}** · signal {c['time']:%H:%M} · "
                 f"score {c['score']}/100")
        kind, text = status_text(c, r, today, now)
        getattr(st, kind)(text)
        st.write(f"**{action} {entry:.2f}** · Stop {stop:.2f} · Target {abs(goal):.2f}")
        st.write(f"Qty {c['qty']} · loses about ₹{loss:.1f} · makes about ₹{profit:.1f}")
        if profit <= 0:
            st.error("Charges eat the whole profit at this target. Skip it.")
        else:
            need = loss / (loss + profit)
            note = f"At this size you need more than {need:.0%} winners just to break even."
            (st.error if profit < loss else st.caption)(note)
        st.write("**Why:** " + c["why"])
        st.write("**Also agrees:** " + (", ".join(c["agree"]) or "none of 1D, 1H, VWAP"))
        if r["status"] in ("open", "closed"):
            word = "Result" if r["status"] == "closed" else "So far"
            st.write(f"{word}: {r['net']:+.2f}R after charges")
        chartview.show(c, goal, "pick", r)


def tab(symbols):
    st.write("**One trade a day at most**, taken from your two strategies. Intraday only, "
             "close by 15:10.")
    st.warning("A daily pick is not a high-probability promise. Read the past record below "
               "and paper trade first. Some days may have no trade.")
    data = get_data(symbols, "today")
    if not data:
        return
    by_day, stocks, notes, reasons, at = data
    last = max(by_day)
    today = last == at.date()
    st.caption(f"Checked {at:%d %b %H:%M} IST. Yahoo data may be delayed: confirm every "
               "price on your broker chart.")
    c, r = s.pick(by_day[last])
    if c:
        show_pick(c, r, today, at)
    elif today and at.strftime("%H:%M") < s.LAST_SIGNAL:
        st.info("No trade yet. Check again just after the next 5-minute candle closes.")
    else:
        st.info(f"Neither strategy gave a trade on {last:%d %b}.")

    st.subheader("Every stock analysed")
    table = []
    for name in stocks:
        mine = sorted((x for x in by_day[last] if x["symbol"] == name), key=lambda x: x["time"])
        table.append({"Stock": name, "Signals": "; ".join(
            f"{x['time']:%H:%M} {'LONG' if x['sign'] == 1 else 'SHORT'} "
            f"{s.NAMES[x['strategy']]}" for x in mine) or "none"})
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    if stocks:
        name = st.selectbox("Stock levels", list(stocks))
        m5, h1, d1 = stocks[name]
        if last in set(m5.index.date):
            lines = s.levels(s.prepare(m5, h1, d1),
                             s.prepare(flip(m5), flip(h1), flip(d1)), last)
            st.text("\n".join(lines))
        st.write("**What stopped each strategy**")
        st.text("\n".join(s.why_not(reasons, name, last)))
        for x in (x for x in by_day[last] if x["symbol"] == name):
            st.write(f"**{s.NAMES[x['strategy']]}:** {x['why']}")

    st.subheader("Which rule blocks trades")
    key = st.selectbox("Strategy", list(s.NAMES), format_func=s.NAMES.get)
    total, table = s.blockers(reasons, key)
    st.caption(f"{total} stock-days checked, either direction. Read from the top down.")
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download blocker report", pd.concat(
        [s.blockers(reasons, k)[1].assign(Strategy=v) for k, v in s.NAMES.items()]
    ).to_csv(index=False), "blockers.csv", "text/csv")

    st.subheader("Win rate by target")
    targets = s.by_target(by_day, at.date())
    st.dataframe(targets, hide_index=True, width="stretch")
    st.caption("Same signals, only the target changed. Win rate = target hits out of "
               "target and stop hits. A higher rate can still lose money: check R_after.")
    st.download_button("Download target comparison", targets.to_csv(index=False),
                       "targets.csv", "text/csv")

    st.subheader("Past record (about 60 days)")
    every, daily = s.history(by_day, at.date())
    st.dataframe(s.summary(every, daily), hide_index=True, width="stretch")
    st.caption("Win rate = target hits out of target and stop hits; 15:10 exits are not "
               "counted in it. R and Net ₹ include every trade, after estimated charges, "
               "without slippage.")
    if len(daily) and daily.net.mean() <= 0:
        st.error("The daily pick lost money in past data. Paper trade only.")
    if len(every):
        st.download_button("Download all past trades", every.to_csv(index=False),
                           "strategy_trades.csv", "text/csv")
    if notes:
        with st.expander("Not checked"):
            st.text("\n".join(notes))
