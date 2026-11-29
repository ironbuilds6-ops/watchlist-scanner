"""The user's PDH/PDL sweep playbook, coded as written, so it can be checked in this app:
on its own stocks, on stocks it never saw, and with real broker charges. Places no orders."""
import pandas as pd
import streamlit as st
import chartview
import daily
import scorer
import strats as s
import trading_bot as b
from strategy_lab import flip

FVG, REJ = "Sweep + FVG (1:2.5)", "Sweep + Rejection (1:1.5)"
CORE = ["TATASTEEL", "NTPC", "HINDALCO", "ONGC", "PNB", "UNIONBANK"]
STOCKS = {FVG: CORE + ["BEL", "BANKBARODA"], REJ: CORE}
# never named in the playbook, so its stock choices could not have been tuned on them
NEW = ["CANBK", "BPCL", "GAIL", "NMDC", "VEDL", "FEDERALBNK", "ASHOKLEY", "PFC", "RECLTD",
       "NHPC", "IDFCFIRSTB", "ITC"]
CLAIMS = {FVG: "275 trades, 46.2% win, +₹1505.55", REJ: "44 trades, 59.1% win, +₹356.33"}
# round-trip charges on a position worth v rupees (estimates: check your contract note)
CHARGES = {
    "No brokerage (playbook)": lambda v: v * 0.00036,
    "Zerodha (estimate)": lambda v: v * 0.00036 + 2 * 1.18 * min(20, v * 0.0003),
    "₹5 per order broker (estimate)": lambda v: v * 0.00036 + 11.8,
}
MINE, THEIRS = "My max risk, charges included", "Playbook: ₹50 plus charges"


def signals(m5, last="13:00"):
    """Every signal in one stock, both directions, by date."""
    out = {}
    for sign in (1, -1):
        m = (m5 if sign == 1 else flip(m5)).copy()
        m["VWAP"] = s.vwap(m5 if sign == 1 else flip(m5))
        for n in (9, 20, 21, 60):
            m[f"E{n}"] = m.Close.ewm(span=n, adjust=False).mean()
        m["EMA"] = m.E20                                # the line the chart draws
        m["VOL20"] = m.Volume.rolling(20).mean()
        days = [d for _, d in m.groupby(m.index.date)]
        for before, day in zip(days, days[1:]):
            pdl = before.Low.min()                      # previous day high when mirrored
            o, h, l, c = (day[v].values for v in ["Open", "High", "Low", "Close"])
            found = out.setdefault(day.index[0].date(), [])
            for i in range(2, len(day)):
                closed = day.index[i] + s.M5
                if not "09:45" <= s.hm(closed) <= "14:15":
                    continue
                base = dict(k=i, sign=sign, time=closed, day=day, target=None)
                a = max(i - 3, 0)
                low4 = l[a:i + 1].min()
                if s.hm(closed) <= last and low4 < pdl and h[i - 2] < l[i]:
                    entry, stop = (h[i - 2] + l[i]) / 2, low4 - abs(low4) * 0.001
                    if entry > stop:
                        j = a + int(l[a:i + 1].argmin())
                        found.append(dict(base, strategy=FVG, kind="limit", entry=entry,
                                          stop=stop, rr=2.5, bars=6, marks=[
                            s.line(0, None, pdl, "Previous day {low} %.2f" % abs(pdl)),
                            s.point(j, l[j], -1, "Sweep {below} the previous day {low}"),
                            s.box(i - 2, None, h[i - 2], l[i],
                                  "Fair value gap: limit entry at its midpoint")]))
                low3, bar = l[i - 2:i + 1].min(), day.iloc[i]
                spread = h[i] - l[i]
                if (low3 < pdl < c[i] and c[i] > o[i] and spread > 0
                        and (h[i] - c[i]) / spread <= 0.4 and c[i] > bar.VWAP
                        and c[i] > bar.E60 and bar.E9 > bar.E21 and bar.Volume > bar.VOL20):
                    stop = low3 - abs(low3) * 0.001
                    j = i - 2 + int(l[i - 2:i + 1].argmin())
                    found.append(dict(base, strategy=REJ, kind="market", entry=c[i],
                                      stop=stop, rr=1.5, bars=1, marks=[
                        s.line(0, None, pdl, "Previous day {low} %.2f" % abs(pdl)),
                        s.point(j, l[j], -1, "Sweep {below} the previous day {low}"),
                        s.point(i, h[i], 1, "Rejection candle closes back {above} the level, "
                                "{above} VWAP and the 60 EMA, 9 EMA {above} 21 EMA"),
                        dict(kind="volume", a=i, b=i, split=None,
                             text="Volume above its 20-candle average")]))
    return out


def money(x, mode, charge):
    """Result of one signal in rupees, or None if it never filled or cannot be sized."""
    r = s.simulate(x["day"], x)
    if "fill" not in r:
        return r, None
    price, dist = abs(r["fill"]), r["fill"] - x["stop"]
    qty = int(b.CAPITAL * b.LEVERAGE // price)
    if mode == THEIRS:
        qty = min(qty, int(50 // dist))
    else:
        while qty > 0 and qty * dist + charge(qty * price) > b.MAX_RISK:
            qty -= 1
    if qty < (2 if x["strategy"] == FVG else 3):
        return r, None
    cost = charge(qty * price)
    rupees = qty * (r["exit"] - r["fill"]) - cost
    return dict(r, qty=qty, cost=cost, rupees=rupees,
                net=rupees / (qty * dist + cost)), rupees


def take_first(found, mode, charge):
    """The first signal in time that fills, with no hindsight. Ties go to the FVG setup."""
    free = pd.Timestamp.min
    for x in sorted(found, key=lambda x: (x["time"], x["strategy"] != FVG, x["symbol"])):
        if x["time"] < free:
            continue
        r = s.simulate(x["day"], x)
        if r["status"] == "cancelled":
            free = r["at"]
            continue
        r, rupees = money(x, mode, charge)
        if r["status"] == "pending" or rupees is not None:
            return x, r
        # filled but not sizeable at this risk: it would not have been taken
    return None, None


def run(data, strategies, symbols, mode, charge, one_a_day=False):
    """Closed trades: one per stock per day, or one per day over all stocks."""
    groups = {}
    for sym in data:
        for date, found in data[sym].items():
            for x in found:
                name = x["strategy"]
                if name in strategies and sym in symbols[name]:
                    key = date if one_a_day else (date, sym, name)
                    groups.setdefault(key, []).append(dict(x, symbol=sym))
    rows, trades = [], []
    for key in sorted(groups):
        x, r = take_first(groups[key], mode, charge)
        if x and r["status"] == "closed":
            rows.append(dict(date=x["time"].date(), time=s.hm(x["time"]), symbol=x["symbol"],
                             strategy=x["strategy"],
                             side="LONG" if x["sign"] == 1 else "SHORT",
                             entry=round(abs(r["fill"]), 2), stop=round(abs(x["stop"]), 2),
                             target=round(abs(r["goal"]), 2), qty=r["qty"],
                             exit=round(abs(r["exit"]), 2), reason=r["reason"],
                             charges=round(r["cost"], 2), rupees=round(r["rupees"], 2)))
            trades.append((x, r))
    return pd.DataFrame(rows), trades


def stats(x):
    if not len(x):
        return {"Trades": 0}
    curve = x.rupees.cumsum()
    return {"Trades": len(x), "Win": f"{(x.rupees > 0).mean():.0%}",
            "Net ₹": round(x.rupees.sum()), "₹ per trade": round(x.rupees.mean(), 1),
            "Worst losing run": s.losing_run(x.rupees),
            "Biggest fall ₹": round((curve.cummax().clip(lower=0) - curve).max())}


def load(now):
    raw, notes = {}, []
    names = list(dict.fromkeys(STOCKS[FVG] + NEW))
    bar = st.progress(0.0)
    for n, name in enumerate(names, 1):
        bar.progress(n / len(names), text=f"Loading {name}")
        try:
            m5 = b.fetch(name + ".NS", "5m", "60d")
            m5 = m5[m5.index + s.M5 <= now]
            if len(m5) < 500:
                raise ValueError("not enough data")
            if (m5.Close.pct_change().abs() > 0.2).any():
                raise ValueError("a jump over 20% (possible split or bad data)")
            raw[name] = m5
        except Exception as e:
            notes.append(f"{name}: {e}")
    bar.empty()
    return raw, notes


def tab():
    st.write("**Your Liquidity Sweep playbook**, tested with the same rules you wrote.")
    st.warning("Paper trade only until it is profitable here on new stocks, at your broker's "
               "charges, and in your own forward record.")
    if st.button("Load / refresh data", type="primary", width="stretch", key="load_pb"):
        now = scorer.clock()
        st.session_state.pb = (*load(now), now)
    if "pb" not in st.session_state:
        st.info("Tap Load / refresh data. It can take a minute or more.")
        return
    raw, notes, at = st.session_state.pb
    if not raw:
        st.error("No stock data came back. Try again later.")
        return
    broker = st.radio("Charges", list(CHARGES), index=1, key="pb_c")
    mode = st.radio("Risk per trade", [MINE, THEIRS], key="pb_r",
                    help="Your max risk comes from Watchlist and settings.")
    last = st.radio("Latest FVG signal", ["13:00", "14:15"], horizontal=True, key="pb_t")
    charge = CHARGES[broker]
    data = {n: signals(m, last) for n, m in raw.items()}
    new = {name: NEW for name in STOCKS}
    first_day = min(d for v in data.values() for d in v)
    latest = max(d for v in data.values() for d in v)
    today = latest == at.date()
    done = {n: {d: f for d, f in v.items() if d < at.date()} for n, v in data.items()}

    st.subheader("One trade for the day")
    found = [dict(x, symbol=n) for n, v in data.items() for x in v.get(latest, [])
             if n in STOCKS[x["strategy"]]]
    x, r = take_first(found, mode, charge)
    st.caption(f"Session {latest:%d %b}, checked {at:%d %b %H:%M} IST. Rule: the first "
               "signal on the playbook stocks. Data may be delayed.")
    if not x:
        st.info("No signal so far." if today else "No signal on the last session.")
    else:
        side = "LONG" if x["sign"] == 1 else "SHORT"
        goal = x["entry"] + x["rr"] * (x["entry"] - x["stop"])
        if "qty" not in r:                              # order still waiting to fill
            dist = x["entry"] - x["stop"]
            qty = int(b.CAPITAL * b.LEVERAGE // abs(x["entry"]))
            while qty > 0 and (qty * dist > 50 if mode == THEIRS else
                               qty * dist + charge(qty * abs(x["entry"])) > b.MAX_RISK):
                qty -= 1
        else:
            qty = r["qty"]
        with st.container(border=True):
            st.write(f"**{x['symbol']} {side}** · {x['strategy']} · signal {x['time']:%H:%M}")
            kind, text = daily.status_text(x, r, today, at)
            getattr(st, kind)(text)
            st.write(f"{'Limit' if x['kind'] == 'limit' else 'Market'} entry "
                     f"{abs(x['entry']):.2f} · Stop {abs(x['stop']):.2f} · "
                     f"Target {abs(goal):.2f} · Qty {qty}")
            if qty < 2:
                st.error("No quantity fits your risk. Skip it.")
            else:
                cost = charge(qty * abs(x["entry"]))
                st.write(f"Loses about ₹{qty * (x['entry'] - x['stop']) + cost:.1f} · makes "
                         f"about ₹{qty * (goal - x['entry']) - cost:.1f} after charges")
            if st.toggle("Show chart", key="pb_chart"):
                chartview.show(x, r.get("goal", goal), "pbpick", r)

    st.subheader("Does it hold up?")
    st.caption(f"{first_day:%d %b} to {latest:%d %b}. One trade per stock per day. "
               "No slippage.")
    rows = []
    for name in STOCKS:
        for label, group in (("Playbook stocks", STOCKS), ("New stocks", new)):
            for cname, fn in CHARGES.items():
                t, _ = run(done, [name], group, mode, fn)
                rows.append({"Setup": name, "Stocks": label, "Charges": cname, **stats(t)})
    check = pd.DataFrame(rows)
    st.dataframe(check, hide_index=True, width="stretch")
    st.caption("Playbook's own claim: " + "; ".join(f"{n}: {v}" for n, v in CLAIMS.items())
               + ". It picked its stocks and hours after seeing results, so the New stocks "
               "rows are the fairer test.")
    st.download_button("Download playbook check", check.to_csv(index=False),
                       "playbook_check.csv", "text/csv", key="pb_d1")

    st.subheader("Taking only one trade a day")
    t, trades = run(done, list(STOCKS), STOCKS, mode, charge, one_a_day=True)
    if not len(t):
        st.info("No past trades.")
        return
    dates = sorted({d for v in done.values() for d in v})
    cut = dates[len(dates) * 2 // 3]
    st.dataframe(pd.DataFrame(
        [{"Period": "All", **stats(t)}, {"Period": "Older", **stats(t[t.date < cut])},
         {"Period": "Newest third", **stats(t[t.date >= cut])}]),
        hide_index=True, width="stretch")
    st.line_chart(t.set_index("date").rupees.cumsum())
    order = list(range(len(trades)))[::-1]
    i = st.selectbox("Replay a trade", order, key="pb_i", format_func=lambda i: (
        f"{t.date[i]:%d %b} {t.time[i]} {t.symbol[i]} {t.side[i]} ₹{t.rupees[i]:+.1f}"))
    if st.toggle("Show replay chart", key="pb_rc"):
        x, r = trades[i]
        chartview.show(x, r["goal"], "pbreplay", r)
    st.download_button("Download these trades", t.to_csv(index=False),
                       "playbook_trades.csv", "text/csv", key="pb_d2")
    if notes:
        with st.expander("Stocks not loaded"):
            st.text("\n".join(notes))
