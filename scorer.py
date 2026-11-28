"""Fixed rules must pass; flexible rules add points (0-100). A score is NOT a probability."""
import pandas as pd
import streamlit as st
import trading_bot as b
import watchlist as w

POINTS = {"1D trend": 15, "1H trend": 10, "1W trend": 5, "At 1H zone": 20,
          "Fresh 1H zone": 10, "At daily zone": 10, "Volume": 15,
          "Liquidity sweep": 10, "FVG": 5}
STEPS = ["Candles checked", "15m breakout + EMA", "Not against 1D and 1H",
         "Target level found", "Risk fits", "Reward:risk passes", "Entry filled"]


def prepare(m15, h1, d1):
    m15 = m15.copy()
    m15["EMA"] = m15.Close.ewm(span=b.EMA_LEN, adjust=False).mean()
    weekly = d1.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                       "Close": "last", "Volume": "sum"}).dropna()
    return m15, weekly, b.find_zones(h1, b.H1), b.find_zones(d1, pd.Timedelta("1D"))


def evaluate(i, m15, h1, d1, weekly, zh, zd, funnel):
    """Setup on closed candle i, using only data known at that time."""
    if i < max(b.VOL_LEN, b.SR_LOOKBACK, 2) or m15.index[i].strftime("%H:%M") >= b.LAST_ENTRY:
        return None
    funnel[STEPS[0]] += 1
    bar, now = m15.iloc[i], m15.index[i] + b.M15
    prior = m15.iloc[i - b.SR_LOOKBACK:i]
    if bar.Close > prior.High.max() and bar.Close > bar.EMA:
        s = 1
    elif bar.Close < prior.Low.min() and bar.Close < bar.EMA:
        s = -1
    else:
        return None
    funnel[STEPS[1]] += 1
    h = h1[h1.index + b.H1 <= now]
    d = d1[d1.index.normalize() < now.normalize()]
    wk = weekly[weekly.index < now.normalize()]
    td, th, tw = b.trend(d.tail(90)), b.trend(h.tail(80)), b.trend(wk.tail(80))
    if td == -s and th == -s:
        return None
    funnel[STEPS[2]] += 1

    own, opp = ("demand", "supply") if s == 1 else ("supply", "demand")
    day = m15.iloc[:i + 1]
    day = day[day.index.date == m15.index[i].date()]
    extreme = day.Low.min() if s == 1 else day.High.max()

    def touched(z):     # today's price reached the zone and has since closed away from it
        if z["kind"] != own or z["made"] > now or z["top"] <= z["bot"]:
            return False
        if s == 1:
            return extreme <= z["top"] and bar.Close > z["top"] and day.Close.min() >= z["bot"]
        return extreme >= z["bot"] and bar.Close < z["bot"] and day.Close.max() <= z["top"]

    near = [z for z in zh if touched(z)]
    # stop: beyond the zone if one was touched, otherwise beyond the recent swing
    if s == 1:
        stop = min(prior.Low.min(), bar.Low)
        if near and near[-1]["bot"] >= stop * 0.99:
            stop = min(stop, near[-1]["bot"])
        stop, entry = stop * 0.999, bar.High + 0.05
    else:
        stop = max(prior.High.max(), bar.High)
        if near and near[-1]["top"] <= stop * 1.01:
            stop = max(stop, near[-1]["top"])
        stop, entry = stop * 1.001, bar.Low - 0.05

    # target: the nearest real level, either an unbroken opposing zone or a 1H swing
    levels = []
    for zones, frame in ((zh, h), (zd, d)):
        for z in zones:
            if z["kind"] != opp or z["made"] > now:
                continue
            after = frame[frame.index >= z["made"]].Close
            if s == 1 and not (after > z["top"]).any():
                if z["bot"] <= entry <= z["top"]:
                    return None     # entering straight into an opposing zone
                levels.append(z["bot"])
            if s == -1 and not (after < z["bot"]).any():
                if z["bot"] <= entry <= z["top"]:
                    return None
                levels.append(z["top"])
    highs, lows = w.swings(h.tail(150))
    levels += [p for _, p in (highs if s == 1 else lows)]
    levels = [x for x in levels if (x - entry) * s > 0]
    if not levels:
        return None
    funnel[STEPS[3]] += 1
    target = min(levels) if s == 1 else max(levels)
    qty = int(b.CAPITAL * b.LEVERAGE // entry)
    while qty > 0 and qty * abs(entry - stop) + b.charges(entry, qty) > b.MAX_RISK:
        qty -= 1
    if qty == 0:
        return None
    funnel[STEPS[4]] += 1
    if not b.size_trade(entry, stop, target):
        return None
    funnel[STEPS[5]] += 1

    vol = bar.Volume / max(m15.Volume.iloc[i - b.VOL_LEN:i].mean(), 1)
    daily = any(z["kind"] == own and z["made"] <= now and
                (day.Low.min() <= z["top"] and bar.Close > z["bot"] if s == 1
                 else day.High.max() >= z["bot"] and bar.Close < z["top"]) for z in zd)
    a = m15.iloc[i - 2]
    got = {
        "1D trend": POINTS["1D trend"] * (td == s),
        "1H trend": POINTS["1H trend"] * (th == s),
        "1W trend": POINTS["1W trend"] * (tw == s),
        "At 1H zone": POINTS["At 1H zone"] * bool(near),
        "Fresh 1H zone": POINTS["Fresh 1H zone"] * any(b.untouched(z, h, now) for z in near),
        "At daily zone": POINTS["At daily zone"] * daily,
        "Volume": POINTS["Volume"] if vol >= 1.5 else 8 if vol >= 1.2 else 0,
        "Liquidity sweep": POINTS["Liquidity sweep"] *
                           bool(day.Low.min() < prior.Low.min() if s == 1
                                else day.High.max() > prior.High.max()),
        "FVG": POINTS["FVG"] * bool(bar.Low > a.High if s == 1 else bar.High < a.Low),
    }
    return dict(time=now, side="LONG" if s == 1 else "SHORT", s=s, entry=round(entry, 2),
                stop=round(stop, 2), target=round(target, 2), qty=b.size_trade(entry, stop, target),
                score=int(sum(got.values())), points=got, volume=round(float(vol), 1))


def grade(score):
    return "A (70+)" if score >= 70 else "B (50-69)" if score >= 50 else "C (below 50)"


def run(symbol, m15, h1, d1, min_score, funnel):
    m15, weekly, zh, zd = prepare(m15, h1, d1)
    trades, busy = [], pd.Timestamp.min
    for i in range(len(m15)):
        if m15.index[i] < busy:
            continue
        setup = evaluate(i, m15, h1, d1, weekly, zh, zd, funnel)
        if not setup or setup["score"] < min_score:
            continue
        t = b.simulate(i, setup, m15)
        if t:
            funnel[STEPS[6]] += 1
            trades.append({"symbol": symbol, **t})
            busy = t["exit_time"]
    return trades


def daily_limit(trades):
    """Time order; when two start together the higher score goes first."""
    kept, count = [], {}
    for t in sorted(trades, key=lambda x: (x["entry_time"], -x["score"])):
        day = t["entry_time"].date()
        if count.get(day, 0) < b.MAX_TRADES_PER_DAY:
            kept.append(t)
            count[day] = count.get(day, 0) + 1
    return kept


def usable(load, sym, now):
    m15, h1, d1 = load(sym)
    if w.data_problems(sym, m15, h1, d1, now):
        raise ValueError("data unreliable (bonus, split or gaps)")
    return m15[m15.index + b.M15 <= now], h1[h1.index + b.H1 <= now], d1


def clock():
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)


def signals_tab(load, symbols):
    st.write("Setups on the **latest closed 15m candle** that pass every fixed rule, "
             "ranked by score.")
    if st.button("Find setups", type="primary", width="stretch"):
        now, found, notes = clock(), [], []
        bar = st.progress(0.0)
        for n, sym in enumerate(symbols, 1):
            bar.progress(n / len(symbols), text=f"Checking {sym}")
            try:
                m15, h1, d1 = usable(load, sym, now)
                m15, weekly, zh, zd = prepare(m15, h1, d1)
                s = evaluate(len(m15) - 1, m15, h1, d1, weekly, zh, zd, dict.fromkeys(STEPS, 0))
                if s:
                    found.append({"symbol": sym.split(".")[0], **s})
            except Exception as e:
                notes.append(f"{sym.split('.')[0]}: {e}")
        bar.empty()
        found.sort(key=lambda x: -x["score"])
        st.session_state.signals = (found, notes, now)
    if "signals" not in st.session_state:
        return
    found, notes, at = st.session_state.signals
    st.caption(f"Checked {at:%d %b %H:%M} IST")
    if not found:
        st.info("No setup passes the fixed rules on the latest candle.")
    for x in found:
        old = at - x["time"] > pd.Timedelta("30min")
        with st.container(border=True):
            st.write(f"**{x['symbol']} {x['side']} · score {x['score']} · {grade(x['score'])}**")
            if old:
                st.warning(f"Old candle ({x['time']:%d %b %H:%M}). For study only.")
            st.write(f"Entry {x['entry']} · Stop {x['stop']} · Target {x['target']} · "
                     f"Qty {x['qty']} · Volume {x['volume']}x")
            st.caption(" | ".join(f"{k} {v}/{POINTS[k]}" for k, v in x["points"].items()))
    if notes:
        with st.expander("Not checked"):
            st.text("\n".join(notes))


def backtest_tab(load, symbols, summary):
    st.write("Tests the fixed rules and score on about 60 days of 15m data. "
             "Past results do not predict future ones.")
    names = {s.split(".")[0]: s for s in symbols}
    chosen = st.multiselect("Stocks", list(names), default=list(names))
    min_score = st.slider("Minimum score", 0, 90, 0, 5)
    if st.button("Run backtest", width="stretch", disabled=not chosen):
        now, trades, notes = clock(), [], []
        funnel = dict.fromkeys(STEPS, 0)
        bar = st.progress(0.0)
        for n, name in enumerate(chosen, 1):
            bar.progress(n / len(chosen), text=f"Testing {name}")
            try:
                m15, h1, d1 = usable(load, names[name], now)
                trades += run(name, m15, h1, d1, min_score, funnel)
            except Exception as e:
                notes.append(f"{name}: {e}")
        bar.empty()
        st.session_state.bt2 = (daily_limit(trades), notes, funnel)
    if "bt2" not in st.session_state:
        return
    trades, notes, funnel = st.session_state.bt2
    st.write("**Where candles drop out**")
    st.dataframe(pd.DataFrame({"Step": list(funnel), "Passed": list(funnel.values())}),
                 hide_index=True, width="stretch")
    st.caption("Counts are before the 2-trades-a-day limit. While a trade is open, "
               "that stock is not checked.")
    if notes:
        with st.expander("Skipped stocks"):
            st.text("\n".join(notes))
    if not trades:
        st.info("No trades. The table above shows the step that removes the most.")
        return
    d = pd.DataFrame(trades).sort_values("exit_time")
    summary(d)
    d["grade"] = d.score.map(grade)
    st.write("**Do higher scores do better?**")
    st.dataframe(d.groupby("grade").agg(trades=("pnl", "size"),
                 win_rate=("pnl", lambda x: f"{(x > 0).mean():.0%}"),
                 net=("pnl", "sum"), avg_R=("R", "mean")).round(2), width="stretch")
    show = d[["symbol", "entry_time", "side", "score", "entry", "stop", "target", "qty",
              "exit", "pnl", "R"]]
    st.dataframe(show, hide_index=True)
    st.download_button("Download trades", show.to_csv(index=False), "backtest.csv", "text/csv")
