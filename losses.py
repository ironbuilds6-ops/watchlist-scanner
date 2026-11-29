"""Why trades lose: how the losses happened, and which entry filters hold up on data
they were not first seen on. Every filter uses only what was known at the signal."""
import pandas as pd
import streamlit as st
import strats as s

MARKET = "NIFTYBEES"
# fixed in advance and kept short, so one is less likely to look good by luck
FILTERS = {
    "Signal before 10:30": lambda x: x.time < "10:30",
    "Signal at 12:00 or later": lambda x: x.time >= "12:00",
    "Stop at least 0.5% away": lambda x: x.stop_pct >= 0.5,
    "No resistance/support within 1R": lambda x: x.room_r >= 1,
    "No resistance/support within 2R": lambda x: x.room_r >= 2,
    "Signal candle volume 1.5x or more": lambda x: x.vol_ratio >= 1.5,
    "Strong signal candle (body 60%+)": lambda x: x.body >= 0.6,
    "Entry within 1R of VWAP": lambda x: x.vwap_r.abs() <= 1,
    "Gap under 0.5%": lambda x: x.gap_pct.abs() < 0.5,
    "1D trend agrees": lambda x: x.d1_agrees,
    "1H trend agrees": lambda x: x.h1_agrees,
    "Market (NIFTYBEES) agrees": lambda x: x.market_agrees == True,
    "Score 70 or more": lambda x: x.score >= 70,
}


def add_market(x, stocks):
    """Was NIFTYBEES on the trade's side of its VWAP when the signal came?"""
    x = x.copy()
    if MARKET not in stocks or not len(x):
        x["market_agrees"] = None
        return x
    m5 = stocks[MARKET][0]
    gap = m5.Close - s.vwap(m5)
    out = []
    for date, time, side in zip(x.date, x.time, x.side):
        at = pd.Timestamp(f"{date} {time}")
        seen = gap[(gap.index >= at.normalize()) & (gap.index + s.M5 <= at)]
        out.append(None if not len(seen) else
                   bool(seen.iloc[-1] > 0 if side == "LONG" else seen.iloc[-1] < 0))
    x["market_agrees"] = out
    return x


def how_lost(x):
    lost = x[x.net <= 0]
    stop = lost.reason == "stop"
    flat = ~stop & (lost.gross >= 0)
    rows = [("Stop hit", stop), ("Price went your way or stayed flat, charges made it a loss",
                                 flat),
            ("Closed against you at 15:10", ~stop & ~flat)]
    out = [{"How it lost": name, "Trades": int(m.sum()),
            "Share of losers": f"{m.mean():.0%}" if len(lost) else "0%"} for name, m in rows]
    return lost, pd.DataFrame(out)


def split(x, cut):
    return x[x.date < cut], x[x.date >= cut]


def numbers(x, name):
    return {f"{name} trades": len(x),
            f"{name} win": f"{(x.net > 0).mean():.0%}" if len(x) else "-",
            f"{name} R": round(x.net.mean(), 2) if len(x) else None}


def verdict(all_parts, kept_parts):
    if min(len(k) for k in kept_parts) < 30:
        return "too few trades"
    if all(k.net.mean() > 0 for k in kept_parts):
        return "positive in both, paper test it"
    if all(k.net.mean() >= a.net.mean() + 0.05 for a, k in zip(all_parts, kept_parts)):
        return "helps in both, still loses"
    return "no reliable help"


def test_filters(x, cut):
    base = split(x, cut)
    rows = [{"Filter": "No filter", **numbers(base[0], "Older"), **numbers(base[1], "Newest"),
             "Verdict": "compare with this"}]
    for name, rule in FILTERS.items():
        kept = split(x[rule(x)], cut)
        rows.append({"Filter": name, **numbers(kept[0], "Older"),
                     **numbers(kept[1], "Newest"), "Verdict": verdict(base, kept)})
    return pd.DataFrame(rows)


def section(x, stocks, cut):
    st.subheader("Why trades lose")
    x = add_market(x, stocks)
    lost, table = how_lost(x)
    st.write(f"**{len(lost)} of {len(x)} trades lost after charges.**")
    st.dataframe(table, hide_index=True, width="stretch")
    stopped = lost[lost.reason == "stop"]
    if len(stopped):
        st.caption(f"Of the {len(stopped)} stopped trades, "
                   f"{int((stopped.run_r >= 1).sum())} first moved 1R or more your way, and "
                   f"{int((stopped.run_r < 0.25).sum())} never moved even 0.25R "
                   "(full candles before the stop candle).")

    st.write("**Which filter separates winners from losers?**")
    group = st.selectbox("Test on", ["All shown trades"] + sorted(x.strategy.unique()),
                         key="lo_g")
    y = x if group == "All shown trades" else x[x.strategy == group]
    result = test_filters(y, cut)
    st.dataframe(result, hide_index=True, width="stretch")
    st.caption(f"Older = before {cut:%d %b}, Newest = from {cut:%d %b}. R is the average "
               "after charges. With this many filters, one or two can look good by luck.")
    good = result.Filter[result.Verdict.str.startswith("positive")]
    if len(good):
        st.info("Positive in both periods: " + ", ".join(good) + ". Not proven yet.")
    else:
        st.error("No single filter made these trades profitable in both periods.")

    chosen = st.multiselect("Try filters together", list(FILTERS), key="lo_f")
    if chosen:
        keep = pd.Series(True, index=y.index)
        for name in chosen:
            keep &= FILTERS[name](y)
        old, new = split(y, cut), split(y[keep], cut)
        st.dataframe(pd.DataFrame([
            {"Trades": "All", **numbers(old[0], "Older"), **numbers(old[1], "Newest")},
            {"Trades": "Kept", **numbers(new[0], "Older"), **numbers(new[1], "Newest")}]),
            hide_index=True, width="stretch")
        st.write(f"Result: **{verdict(old, new)}**")

    report = pd.concat([test_filters(g, cut).assign(Strategy=name) for name, g in
                        [("All", x)] + list(x.groupby("strategy"))])
    st.download_button("Download loss report", report.to_csv(index=False),
                       "loss_report.csv", "text/csv", key="lo_dl")
    st.download_button("Download trades with entry facts", x.to_csv(index=False),
                       "trade_facts.csv", "text/csv", key="lo_dl2")
