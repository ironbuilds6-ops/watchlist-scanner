"""Strategy tournament: complete setups, longer history, three time periods.
Needs trading_bot.py. Places no orders.   Run: python strategy_lab.py
INTRADAY: 1H candles, about 2 years, long and short, closed the same day.
SWING   : daily candles, 5 years, long only, delivery, held up to 15 days.
"""
import argparse
import numpy as np
import pandas as pd
import trading_bot as b

STOCKS = """RELIANCE HDFCBANK ICICIBANK SBIN WIPRO PNB UNIONBANK IOC NIFTYBEES ADANIPOWER
POWERGRID SAIL JSWSTEEL CDSL ADANIGREEN BAJFINANCE AXISBANK TECHM INFY TCS ITC ONGC NTPC
COALINDIA TATASTEEL HINDALCO VEDL BPCL GAIL BANKBARODA CANBK FEDERALBNK IDFCFIRSTB BEL
TATAPOWER NHPC IRFC ASHOKLEY MARUTI SUNPHARMA LT HCLTECH""".split()

# costs: change to your broker's real figures
COST = {"INTRADAY": dict(fixed=10.0, pct=0.0006, leverage=5),
        "SWING": dict(fixed=20.0, pct=0.0025, leverage=1)}
CAPITAL, RISK = 1000.0, 25.0
SETUPS = ["Zone retest", "Breakout + volume", "EMA pullback", "Liquidity sweep"]
FILTERS = [False, True]          # trend filter off / on
TARGETS = [1.5, 2.0]
HOLD_DAYS = 15
MIN_N = (100, 30, 30)


def flip(df):
    """Mirror prices so that short setups can reuse the long rules."""
    out = df.copy()
    out["Open"], out["Close"] = -df.Open, -df.Close
    out["High"], out["Low"] = -df.Low, -df.High
    return out


def signals(df, bar_len):
    """{setup: {candle index: stop}} for LONG setups, using only closed candles."""
    atr = b.atr(df)
    e20 = df.Close.ewm(span=20, adjust=False).mean()
    e50 = df.Close.ewm(span=50, adjust=False).mean()
    high20 = df.High.rolling(20).max().shift()
    low10 = df.Low.rolling(10).min().shift()
    low3 = df.Low.rolling(3).min()
    vol = df.Volume.rolling(20).mean().shift()
    o, h, l, c, v = (df[x].values for x in ["Open", "High", "Low", "Close", "Volume"])
    out = {s: {} for s in SETUPS}
    zones = sorted((z for z in b.find_zones(df, bar_len) if z["kind"] == "demand"),
                   key=lambda z: z["made"])
    active, nxt = [], 0
    for i in range(50, len(df)):
        pad = 0.1 * atr.iloc[i]
        while nxt < len(zones) and zones[nxt]["made"] <= df.index[i]:
            active.append(zones[nxt])
            nxt += 1
        for z in active[:]:
            if l[i] <= z["top"]:            # first touch uses up the zone
                active.remove(z)
                if c[i] > z["top"] and c[i] > o[i]:
                    out["Zone retest"][i] = z["bot"] - pad
        if c[i] > high20.iloc[i] and v[i] >= 1.5 * vol.iloc[i]:
            out["Breakout + volume"][i] = c[i] - 1.5 * atr.iloc[i]
        if e20.iloc[i] > e50.iloc[i] and l[i] <= e20.iloc[i] < c[i] and c[i] > o[i]:
            out["EMA pullback"][i] = low3.iloc[i] - pad
        if l[i] < low10.iloc[i] < c[i]:
            out["Liquidity sweep"][i] = l[i] - pad
    return out


def run(mode, df, sigs, allowed, target_mult):
    """One position at a time. Enter at next open; stop wins ties."""
    o, h, l, c = (df[x].values for x in ["Open", "High", "Low", "Close"])
    idx = df.index
    days = idx.normalize()
    cost = COST[mode]
    rows, free = [], 0
    for i, stop in sorted(sigs.items()):
        j = i + 1
        if i < free or j >= len(df) or not allowed[i]:
            continue
        if mode == "INTRADAY" and (days[j] != days[i] or idx[j].strftime("%H:%M") > "13:15"):
            continue
        entry = o[j]
        dist = entry - stop
        if not dist > abs(entry) * 0.001:
            continue
        target = entry + target_mult * dist
        exit_px, k = None, j
        while True:
            if l[k] <= stop:
                exit_px = min(o[k], stop)
            elif h[k] >= target:
                exit_px = target
            else:
                if mode == "INTRADAY":
                    last = k + 1 >= len(df) or days[k + 1] != days[j] \
                        or idx[k].strftime("%H:%M") >= "14:15"
                else:
                    last = k - j >= HOLD_DAYS - 1
                    if not last and k + 1 >= len(df):
                        break              # still open at the end of data: ignore
                if last:
                    exit_px = c[k]
            if exit_px is not None:
                break
            k += 1
        if exit_px is None:
            continue
        free = k
        price, move = abs(entry), exit_px - entry
        gross = move / dist
        # percentage costs only: shows whether an edge exists at larger size
        scaled = (move - price * cost["pct"]) / (dist + price * cost["pct"])
        # your capital: fixed charges included, whole shares only
        qty = int(min((RISK - cost["fixed"]) // (dist + price * cost["pct"]),
                      CAPITAL * cost["leverage"] // price))
        net = np.nan
        if qty >= 1:
            fees = cost["fixed"] + qty * price * cost["pct"]
            net = (qty * move - fees) / (qty * dist + fees)
        rows.append((idx[j], gross, scaled, net))
    return rows


def prepare(mode, symbol):
    if mode == "INTRADAY":
        df = b.fetch(symbol, "60m", "730d")
        d1 = b.fetch(symbol, "1d", "5y")
    else:
        df = d1 = b.fetch(symbol, "1d", "5y")
    if len(df) < 200 or len(d1) < 200:
        raise ValueError("not enough data")
    jumps = df.Close.pct_change().abs() > 0.25
    if jumps.any():                    # keep only data after the last suspicious jump
        df = df.iloc[int(np.where(jumps)[0][-1]) + 1:]
        if len(df) < 200:
            raise ValueError("bonus/split data problem")
    e50 = d1.Close.ewm(span=50, adjust=False).mean()
    up = np.sign(d1.Close - e50)
    if mode == "INTRADAY":             # use yesterday's daily trend
        known = up.shift().reindex(df.index.normalize(), method="ffill")
    else:                              # signal is taken after today's close
        known = up.reindex(df.index)
    return df, known.fillna(0).values


def collect(mode, symbols):
    trades, used = {}, []
    sides = [1, -1] if mode == "INTRADAY" else [1]
    for sym in symbols:
        try:
            df, trend = prepare(mode, sym + ".NS")
            for side in sides:
                frame = df if side == 1 else flip(df)
                found = signals(frame, b.H1 if mode == "INTRADAY" else pd.Timedelta("1D"))
                for setup in SETUPS:
                    for filt in FILTERS:
                        allowed = (trend == side) if filt else np.ones(len(df), bool)
                        for mult in TARGETS:
                            trades.setdefault((setup, filt, mult), []).extend(
                                run(mode, frame, found[setup], allowed, mult))
            used.append(sym)
            print(f"{mode} {sym} done")
        except Exception as e:
            print(f"{mode} {sym} skipped: {e}")
    return trades, used


def stats(x):
    scaled, net = x.scaled, x.net.dropna()
    daily = scaled.groupby(x.time.dt.date).mean()        # same-day trades move together
    t = daily.mean() / daily.std() * np.sqrt(len(daily)) if len(daily) > 2 else 0
    return dict(n=len(x), n_net=len(net), win=(x.scaled > 0).mean() if len(x) else np.nan,
                gross=x.gross.mean(), scaled=scaled.mean(), net=net.mean(), t=t)


def judge(mode, trades):
    every = [r[0] for rows in trades.values() for r in rows]
    if not every:
        return f"\n== {mode}: no trades ==\n", []
    days = pd.Series(sorted({t.normalize() for t in every}))
    cut1, cut2 = days.iloc[int(len(days) * .6)], days.iloc[int(len(days) * .8)]
    table, passed, edge = [], [], []
    for key, rows in trades.items():
        x = pd.DataFrame(rows, columns=["time", "gross", "scaled", "net"])
        parts = [x[x.time < cut1], x[(x.time >= cut1) & (x.time < cut2)], x[x.time >= cut2]]
        s = [stats(p) for p in parts]
        name = f"{key[0]} | trend filter {'on' if key[1] else 'off'} | target {key[2]}R"
        for period, v in zip(("train", "check", "final"), s):
            table.append({"mode": mode, "strategy": name, "period": period, **v})
        # chosen on the first two periods only; the final one is the exam
        if all(s[k]["scaled"] > 0 and s[k]["n"] >= MIN_N[k] for k in (0, 1)) and s[0]["t"] >= 2:
            edge.append((name, s))
            if all(s[k]["net"] > 0 and s[k]["n_net"] >= MIN_N[k] for k in (0, 1)):
                passed.append((name, s))
    text = (f"\n===== {mode} =====\nTrain before {cut1.date()}, check to {cut2.date()}, "
            f"final exam after.\nStrategies tried: {len(trades)}\n")
    if not edge:
        text += "NONE showed a reliable edge in train and check, even before fixed charges.\n"
    for name, s in edge:
        ok = s[2]["scaled"] > 0 and s[2]["n"] >= MIN_N[2]
        text += f"\n{name}\n"
        for period, v in zip(("train", "check", "FINAL"), s):
            text += (f"  {period}: trades {v['n']}, win {v['win']:.0%}, "
                     f"after % costs {v['scaled']:+.3f}R, with your capital "
                     f"{v['net']:+.3f}R on {v['n_net']}\n")
        yours = any(p[0] == name for p in passed) and s[2]["net"] > 0 \
            and s[2]["n_net"] >= MIN_N[2]
        text += ("  RESULT: " + ("PASSED all three, paper trade it next" if ok and yours else
                 "edge survived, but not proven with your capital and charges" if ok else
                 "FAILED the final exam") + "\n")
    best = sorted((r for r in table if r["period"] == "train" and r["n"] >= MIN_N[0]),
                  key=lambda r: -r["scaled"])[:5]
    text += "\nBest 5 on TRAIN only (not proof):\n"
    for r in best:
        text += (f"- {r['strategy']}: win {r['win']:.0%}, before costs {r['gross']:+.3f}R, "
                 f"after % costs {r['scaled']:+.3f}R, n={r['n']}\n")
    return text, table


def main(symbols):
    report = ("STRATEGY LAB REPORT\nR = result divided by amount risked. Costs are "
              f"estimates: {COST}\nCapital Rs {CAPITAL}, risk Rs {RISK}\n")
    table = []
    for mode in ("INTRADAY", "SWING"):
        trades, used = collect(mode, symbols)
        text, rows = judge(mode, trades)
        report += text + f"Stocks used: {len(used)}\n"
        table += rows
    report += ("\nCAUTION: today's well-known stocks flatter past results, no limit on "
               "simultaneous positions is applied, and passing is not a guarantee. If you "
               "change rules after seeing the FINAL period, it is no longer a fair exam.\n")
    print(report)
    open("strategy_report.txt", "w", encoding="utf-8").write(report)
    pd.DataFrame(table).round(4).to_csv("strategy_table.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--intraday-fixed", type=float, default=COST["INTRADAY"]["fixed"])
    p.add_argument("--swing-fixed", type=float, default=COST["SWING"]["fixed"])
    o = p.parse_args()
    COST["INTRADAY"]["fixed"], COST["SWING"]["fixed"] = o.intraday_fixed, o.swing_fixed
    main(STOCKS)
