"""Trade Ideas tab: four setup types, a confirmation rating and measured past results.
Short setups are found by mirroring prices and applying the long rules."""
import pandas as pd
import streamlit as st
import research
import scorer
import trading_bot as b
from strategy_lab import flip

TARGET = 1.5          # target as a multiple of the stop distance
RECENT = 4            # candles shown as current or just expired
CHECKS = ["1D trend", "1H trend", "EMA 20 side", "Volume 1.5x", "At 1H zone",
          "Liquidity sweep", "FVG"]
OWN = {"Liquidity": "Liquidity sweep", "Demand / Supply": "At 1H zone",
       "FVG + EMA": "FVG", "Breakout + volume": "Volume 1.5x"}


def find(m15, h1, d1):
    """Yields (index, setup, entry, stop, checks) for LONG setups, no future data."""
    m15 = m15.copy()
    m15["EMA"] = m15.Close.ewm(span=b.EMA_LEN, adjust=False).mean()
    zones = [z for z in b.find_zones(h1, b.H1)
             if z["kind"] == "demand" and z["top"] > z["bot"]]
    high, low = m15.High.values, m15.Low.values
    trends = {}
    for i in range(25, len(m15)):
        if m15.index[i].strftime("%H:%M") >= b.LAST_ENTRY:
            continue
        bar, now = m15.iloc[i], m15.index[i] + b.M15
        if not bar.Close > bar.Open:                   # every setup needs a turning candle
            continue
        prior = m15.iloc[i - b.SR_LOOKBACK:i]
        day = m15.iloc[max(0, i - 30):i + 1]
        day = day[day.index.date == m15.index[i].date()]
        vol = bar.Volume >= 1.5 * m15.Volume.iloc[i - b.VOL_LEN:i].mean()
        sweep = bar.Low < prior.Low.min() < bar.Close
        near = [z for z in zones if z["made"] <= now and bar.Low <= z["top"] < bar.Close
                and day.Close.min() >= z["bot"]]
        gap = None                                      # first return to a recent bullish gap
        for j in range(i - 1, i - 21, -1):
            bottom, top = high[j - 2], low[j]
            if top > bottom and low[j + 1:i].min(initial=float("inf")) > top \
                    and bar.Low <= top < bar.Close:
                gap = bottom
                break
        found = []
        if sweep:
            found.append(("Liquidity", bar.Low))
        if near:
            found.append(("Demand / Supply", min(near[-1]["bot"], bar.Low)))
        if gap is not None and bar.Close > bar.EMA:
            found.append(("FVG + EMA", min(gap, bar.Low)))
        if vol and bar.Close > prior.High.max() and bar.Close > bar.EMA:
            found.append(("Breakout + volume", min(prior.Low.min(), bar.Low)))
        if not found:
            continue
        hours = h1.index.searchsorted(now - b.H1, side="right")
        key = (hours, now.date())
        if key not in trends:
            d = d1[d1.index.normalize() < now.normalize()]
            trends[key] = (b.trend(d.tail(90)) == 1, b.trend(h1.iloc[:hours].tail(80)) == 1)
        checks = dict(zip(CHECKS, [*trends[key], bar.Close > bar.EMA, vol, bool(near),
                                   sweep, gap is not None]))
        for setup, stop in found:
            stop = stop - abs(stop) * 0.001
            yield i, setup, bar.High + 0.05, stop, {k: bool(v) for k, v in checks.items()}


def scan(symbol, m15, h1, d1):
    """Splits setups into past results (earlier days) and recent ideas (latest candles)."""
    history, recent = [], []
    last_day = m15.index[-1].date()
    for side in (1, -1):
        f15, f1, fd = (m15, h1, d1) if side == 1 else (flip(m15), flip(h1), flip(d1))
        for i, setup, entry, stop, checks in find(f15, f1, fd):
            extra = [k for k in CHECKS if k != OWN[setup]]
            row = {"symbol": symbol, "setup": setup, "side": "LONG" if side == 1 else "SHORT",
                   "rating": sum(checks[k] for k in extra),
                   "confirmed": [k for k in extra if checks[k]],
                   "missing": [k for k in extra if not checks[k]]}
            row["band"] = "Strong" if row["rating"] >= 4 else "Basic"
            if m15.index[i].date() < last_day:
                out = research.trade(f15, i, 1, entry, stop, TARGET)
                if out:
                    history.append({**row, "gross": out[f"gross_R_{TARGET}"],
                                    "net": out[f"net_R_{TARGET}"]})
            if i >= len(m15) - RECENT and m15.index[i].date() == last_day:
                target = entry + TARGET * (entry - stop)
                price, dist = abs(entry), entry - stop
                qty = int(b.CAPITAL * b.LEVERAGE // price)
                while qty > 0 and qty * dist + b.charges(price, qty) > b.MAX_RISK:
                    qty -= 1
                cost = b.charges(price, qty) if qty else 0
                recent.append({**row, "time": m15.index[i] + b.M15,
                               "live": i == len(m15) - 1,
                               "entry": abs(round(entry, 2)), "stop": abs(round(stop, 2)),
                               "target": abs(round(target, 2)), "qty": qty,
                               "loss": qty * dist + cost, "profit": qty * TARGET * dist - cost})
    return history, recent


def past(history, idea):
    """Past results of the same setup, side and strength."""
    x = history[(history.setup == idea["setup"]) & (history.side == idea["side"])
                & (history.band == idea["band"])] if len(history) else history
    if len(x) < 30:
        return dict(n=len(x), hit=None, win=None, net=None)
    net = x.net.dropna()
    return dict(n=len(x), hit=(x.gross >= TARGET - 1e-6).mean(), win=(x.gross > 0).mean(),
                net=net.mean() if len(net) >= 30 else None)


def tab(load, symbols):
    st.write("Four setup types, long and short. **Rating** counts extra confirmations out "
             "of 6. **Past results** show what the same setup did on earlier days.")
    st.warning("None of these setups has passed a full backtest. Use them for paper trading.")
    if st.button("Find trade ideas", type="primary", width="stretch"):
        now, history, recent, notes = scorer.clock(), [], [], []
        bar = st.progress(0.0)
        for n, sym in enumerate(symbols, 1):
            bar.progress(n / len(symbols), text=f"Checking {sym}")
            try:
                m15, h1, d1 = scorer.usable(load, sym, now)
                h, r = scan(sym.split(".")[0], m15, h1, d1)
                history += h
                recent += r
            except Exception as e:
                notes.append(f"{sym.split('.')[0]}: {e}")
        bar.empty()
        st.session_state.ideas = (pd.DataFrame(history), recent, notes, now)
    if "ideas" not in st.session_state:
        return
    history, recent, notes, at = st.session_state.ideas
    st.caption(f"Checked {at:%d %b %H:%M} IST. Probabilities come from the stocks scanned.")
    kind = st.multiselect("Setup types", list(OWN), default=list(OWN))
    rows = []
    for idea in recent:
        if idea["setup"] in kind:
            fresh = idea["live"] and at - idea["time"] <= pd.Timedelta("20min")
            rows.append((fresh, past(history, idea), idea))
    # fresh first, then best past result after charges, then rating
    rows.sort(key=lambda r: (r[0], r[1]["net"] if r[1]["net"] is not None else -99,
                             r[2]["rating"]), reverse=True)
    if not rows:
        st.info("No setups on the latest candles.")
    for fresh, p, x in rows:
        with st.container(border=True):
            st.write(f"**{x['symbol']} {x['side']} · {x['setup']}**")
            st.write(f"Rating **{x['rating']}/6** ({x['band']}) · candle {x['time']:%d %b %H:%M}")
            if not fresh:
                st.caption("EXPIRED: for study only")
            st.write(f"Entry {x['entry']} · Stop {x['stop']} · Target {x['target']}")
            if x["qty"]:
                st.write(f"Qty {x['qty']} · loss ₹{x['loss']:.1f} · profit ₹{x['profit']:.1f}")
            else:
                st.write("Skip: not even 1 share fits your risk.")
            if p["hit"] is None:
                st.write(f"Probability: too few past trades ({p['n']})")
            else:
                st.write(f"Past {p['n']} trades: target hit **{p['hit']:.0%}**, closed in "
                         f"profit before charges {p['win']:.0%}")
                if p["net"] is None:
                    st.write("After charges: too few affordable trades to judge")
                elif p["net"] > 0:
                    st.success(f"Past average after charges {p['net']:+.2f}R (not proven)")
                else:
                    st.error(f"Lost after charges in past data: {p['net']:+.2f}R per trade. Skip.")
            st.caption("Confirmed: " + (", ".join(x["confirmed"]) or "none")
                       + "  \nMissing: " + (", ".join(x["missing"]) or "none"))
    if len(history):
        st.write("**Scoreboard: all setup types**")
        board = history.groupby(["setup", "side", "band"]).agg(
            trades=("gross", "size"),
            target_hit=("gross", lambda v: f"{(v >= TARGET - 1e-6).mean():.0%}"),
            gross_R=("gross", "mean"), net_R=("net", "mean")).round(2)
        st.dataframe(board.reset_index(), hide_index=True, width="stretch")
    if notes:
        with st.expander("Not checked"):
            st.text("\n".join(notes))
