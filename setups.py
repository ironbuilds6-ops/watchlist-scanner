"""All Setups tab (every signal, scored) and the Backtest tab for the two strategies."""
import pandas as pd
import streamlit as st
import chartview
import daily
import losses
import strats as s
import trading_bot as b


def card(c, result, today, now, past):
    entry, stop = abs(c["entry"]), abs(c["stop"])
    goal = c["target"] if c["target"] is not None else \
        c["entry"] + c["rr"] * (c["entry"] - c["stop"])
    cost = b.charges(entry, c["qty"])
    loss = c["qty"] * (c["entry"] - c["stop"]) + cost
    profit = c["qty"] * (goal - c["entry"]) - cost
    side = "LONG" if c["sign"] == 1 else "SHORT"
    with st.container(border=True):
        st.write(f"**{c['symbol']} {side} · score {c['score']}/100**")
        st.write(f"{s.NAMES[c['strategy']]} · signal {c['time']:%H:%M}")
        if result["status"] == "cancelled":
            st.caption("CANCELLED: the order did not fill.")
        else:
            kind, text = daily.status_text(c, result, today, now)
            if result["status"] == "closed":
                text = "Finished." if today else text
            getattr(st, kind)(text)
        st.write(f"{'Limit' if c['kind'] == 'limit' else 'Market'} entry {entry:.2f} · "
                 f"Stop {stop:.2f} · Target {abs(goal):.2f}")
        st.write(f"Qty {c['qty']} · loses about ₹{loss:.1f} · makes about ₹{profit:.1f}")
        if result["status"] in ("open", "closed"):
            st.write(f"{'Result' if result['status'] == 'closed' else 'So far'}: "
                     f"{result['net']:+.2f}R after charges")
        same = past[(past.strategy == s.NAMES[c["strategy"]])
                    & (past.band == s.band(c["score"]))] if len(past) else past
        if len(same) < 30:
            st.caption(f"Past trades in this score band: {len(same)}, too few to judge.")
        else:
            r = s.record(same)
            text = (f"Past {len(same)} trades in this score band: {r['Won']} won, "
                    f"{r['Lost']} lost (win rate {r['Win rate']}), average "
                    f"{same.net.mean():+.2f}R after charges.")
            (st.error if same.net.mean() <= 0 else st.info)(text)
        with st.expander("Analysis, score and chart"):
            st.write("**Why:** " + c["why"])
            st.dataframe(pd.DataFrame(c["parts"], columns=["Check", "Points", "Out of"]),
                         hide_index=True, width="stretch")
            if st.toggle("Show chart", key=f"ch{c['symbol']}{c['strategy']}{c['sign']}"):
                chartview.show(c, goal, f"{c['symbol']}{c['strategy']}{c['sign']}", result)


def step(by, count):
    st.session_state.rp_i = (st.session_state.get("rp_i", 0) + by) % count


def replay(x, by_day, rr):
    """Shows any past trade on the chart, with its setup and execution."""
    st.subheader("Replay a trade")
    c1, c2 = st.columns(2)
    stock = c1.selectbox("Stock", ["All"] + sorted(x.symbol.unique()), key="rp_stock")
    outcome = c2.selectbox("Result", ["All", "Won", "Lost", "15:10 exit"], key="rp_out")
    if stock != "All":
        x = x[x.symbol == stock]
    if outcome != "All":
        x = x[x.reason == {"Won": "target", "Lost": "stop", "15:10 exit": "time"}[outcome]]
    if not len(x):
        st.info("No trades match.")
        return
    rows = x.sort_values(["date", "time"], ascending=False).to_dict("records")
    if st.session_state.get("rp_i", 0) >= len(rows):
        st.session_state.rp_i = 0

    def label(i):
        r = rows[i]
        return (f"{r['date']:%d %b} {r['time']} {r['symbol']} {r['side']} "
                f"{r['net']:+.2f}R · {r['strategy']}")

    i = st.selectbox(f"Trade ({len(rows)} found, newest first)", range(len(rows)),
                     format_func=label, key="rp_i")
    b1, b2 = st.columns(2)
    b1.button("◀ Newer", on_click=step, args=(-1, len(rows)), width="stretch")
    b2.button("Older ▶", on_click=step, args=(1, len(rows)), width="stretch")
    r = rows[i]
    c = next(c for c in by_day[r["date"]] if c["symbol"] == r["symbol"]
             and s.NAMES[c["strategy"]] == r["strategy"]
             and (c["sign"] == 1) == (r["side"] == "LONG"))
    if rr is not None:
        c = dict(c, target=None, rr=rr)
    result = s.simulate(c["day"], c)
    with st.container(border=True):
        st.write(f"**{r['symbol']} {r['side']} · {r['date']:%d %b %Y} · "
                 f"score {r['score']}/100**")
        st.write(r["strategy"])
        (st.success if r["rupees"] > 0 else st.error)(
            f"{chartview.REASONS[r['reason']]}: {'+' if r['rupees'] > 0 else '−'}"
            f"₹{abs(r['rupees']):.1f} ({r['net']:+.2f}R) after charges")
        chartview.show(c, result["goal"], "replay", result)


def setups_tab(symbols):
    st.write("**Every trade that matches one of your two strategies**, highest score first.")
    st.caption("Score = setup quality (50) + 1D, 1H, VWAP and charges (50). It ranks "
               "setups. It is not a win probability; the Backtest tab shows if it works.")
    data = daily.get_data(symbols, "setups")
    if not data:
        return
    by_day, stocks, notes, reasons, at = data
    last = max(by_day)
    today = last == at.date()
    st.caption(f"Session {last:%d %b}, checked {at:%d %b %H:%M} IST. Data may be delayed.")
    chosen = st.multiselect("Strategies", list(s.NAMES), default=list(s.NAMES),
                            format_func=s.NAMES.get, key="su_s")
    low = st.slider("Minimum score", 0, 90, 0, 5, key="su_m")
    found = [(c, s.simulate(c["day"], c)) for c in by_day[last]
             if c["strategy"] in chosen and c["score"] >= low]
    # active orders first, then by score
    found.sort(key=lambda x: (not (today and x[1]["status"] == "pending"), -x[0]["score"]))
    if not found:
        st.info("No setup matches on this session.")
    past = s.trades(by_day, at.date())
    for c, result in found:
        card(c, result, today, at, past)


def backtest_tab(symbols):
    st.write("**Backtest of your two strategies** on about 60 days of 5-minute data.")
    data = daily.get_data(symbols, "backtest")
    if not data:
        return
    by_day, stocks, notes, reasons, at = data
    chosen = st.multiselect("Strategies", list(s.NAMES.values()),
                            default=list(s.NAMES.values()), key="bt_s")
    names = st.multiselect("Stocks", list(stocks), default=list(stocks), key="bt_n")
    side = st.radio("Direction", ["Both", "LONG", "SHORT"], horizontal=True, key="bt_d")
    option = st.radio("Target", ["Strategy's own", "1R", "1.5R", "2R"], horizontal=True,
                      key="bt_t")
    low = st.slider("Minimum score", 0, 90, 0, 5, key="bt_m")
    one = st.checkbox("Only the one-trade-a-day pick", key="bt_o")
    rr = None if option == "Strategy's own" else float(option[:-1])
    x = s.trades(by_day, at.date(), rr)
    if len(x):
        x = x[x.strategy.isin(chosen) & x.symbol.isin(names) & (x.score >= low)]
        if side != "Both":
            x = x[x.side == side]
        if one:
            x = x[x.daily_pick]      # picked first, then your filters are applied
    if not len(x):
        st.info("No past trades match these filters.")
        return
    dates = sorted(d for d in by_day if d < at.date())
    st.caption(f"{dates[0]:%d %b} to {dates[-1]:%d %b}, {len(dates)} sessions. After "
               "estimated charges, no slippage. R is the amount risked.")
    total = s.stats(x)
    c1, c2, c3 = st.columns(3)
    c1.metric("Won", total["Won"])
    c2.metric("Lost", total["Lost"])
    c3.metric("Win rate", total["Win rate"])
    c1.metric("15:10 exits", total["15:10 exits"])
    c2.metric("Net ₹ (all trades)", total["Net ₹"])
    c3.metric("Average R", f"{total['R after']:+.2f}")
    st.caption("Win rate counts only target hits (won) and stop hits (lost). Net ₹ and "
               "R include every trade, after charges: judge profit by those.")

    def table(groups, label):
        rows = [{label: name, **s.stats(g)} for name, g in groups if len(g)]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    cut = dates[len(dates) * 2 // 3]
    losses.section(x, stocks, cut)
    replay(x, by_day, rr)

    st.write("**By strategy**")
    table(x.groupby("strategy"), "Strategy")
    st.write("**Does a higher score do better?**")
    table(x.groupby("band"), "Score")
    st.write("**Older two thirds against the newest third**")
    table((("Older", x[x.date < cut]), ("Newest", x[x.date >= cut])), "Period")
    st.caption("Trust a filter only if it is positive in both periods with 30 or more "
               "trades in each. Trying many filters will make one look good by luck.")
    st.write("**Running total in R**")
    st.line_chart(x.groupby("date").net.sum().cumsum())
    with st.expander("All trades"):
        st.dataframe(x.round(2), hide_index=True)
    st.download_button("Download backtest trades", x.to_csv(index=False),
                       "backtest_trades.csv", "text/csv")
    if notes:
        with st.expander("Stocks not tested"):
            st.text("\n".join(notes))
