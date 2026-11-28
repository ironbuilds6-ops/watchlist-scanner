"""Tests each rule separately. Does not change the app. Places no orders.
Needs trading_bot.py, watchlist.py and watchlist.txt in the same folder.
Run: python research.py watchlist.txt --brokerage 5 --other-pct 0.06
"""
import argparse
import pandas as pd
import trading_bot as b
import watchlist as w

TARGETS = (1.6, 2.0)      # target as a multiple of the stop distance
MIN_N = 30                # smallest group worth reading


def signals(sym, m15, h1, d1):
    """Every 10-candle breakout, tagged with which rules were true, plus its outcome."""
    m15 = m15.copy()
    m15["EMA"] = m15.Close.ewm(span=b.EMA_LEN, adjust=False).mean()
    weekly = d1.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                       "Close": "last", "Volume": "sum"}).dropna()
    zh, zd = b.find_zones(h1, b.H1), b.find_zones(d1, pd.Timedelta("1D"))
    rows = []
    for i in range(max(b.VOL_LEN, b.SR_LOOKBACK, 2), len(m15) - 1):
        if m15.index[i].strftime("%H:%M") >= b.LAST_ENTRY:
            continue
        bar, now = m15.iloc[i], m15.index[i] + b.M15
        prior = m15.iloc[i - b.SR_LOOKBACK:i]
        if bar.Close > prior.High.max():
            s, entry = 1, bar.High + 0.05
            stop = min(prior.Low.min(), bar.Low) * 0.999
        elif bar.Close < prior.Low.min():
            s, entry = -1, bar.Low - 0.05
            stop = max(prior.High.max(), bar.High) * 1.001
        else:
            continue
        outcome = {}
        for mult in TARGETS:
            outcome.update(trade(m15, i, s, entry, stop, mult))
        if not outcome:
            continue
        h = h1[h1.index + b.H1 <= now]
        d = d1[d1.index.normalize() < now.normalize()]
        wk = weekly[weekly.index < now.normalize()]
        day = m15.iloc[:i + 1]
        day = day[day.index.date == m15.index[i].date()]
        own = "demand" if s == 1 else "supply"

        def reached(z):
            if z["kind"] != own or z["made"] > now or z["top"] <= z["bot"]:
                return False
            if s == 1:
                return day.Low.min() <= z["top"] and bar.Close > z["top"] \
                    and day.Close.min() >= z["bot"]
            return day.High.max() >= z["bot"] and bar.Close < z["bot"] \
                and day.Close.max() <= z["top"]

        near = [z for z in zh if reached(z)]
        vol = bar.Volume / max(m15.Volume.iloc[i - b.VOL_LEN:i].mean(), 1)
        a = m15.iloc[i - 2]
        rows.append({
            "symbol": sym, "time": now, "side": "LONG" if s == 1 else "SHORT",
            "EMA 20 side": (bar.Close - bar.EMA) * s > 0,
            "1D trend agrees": b.trend(d.tail(90)) == s,
            "1H trend agrees": b.trend(h.tail(80)) == s,
            "1W trend agrees": b.trend(wk.tail(80)) == s,
            "At 1H zone": bool(near),
            "At fresh 1H zone": any(b.untouched(z, h, now) for z in near),
            "At daily zone": any(reached(z) for z in zd),
            "Volume 1.2x": vol >= 1.2,
            "Volume 1.5x": vol >= 1.5,
            "Liquidity sweep": bool(day.Low.min() < prior.Low.min() if s == 1
                                    else day.High.max() > prior.High.max()),
            "FVG": bool(bar.Low > a.High if s == 1 else bar.High < a.Low),
            "Before 11:30": now.strftime("%H:%M") <= "11:30",
            **outcome})
    return rows


def trade(m15, i, s, entry, stop, mult):
    """Result in R before and after charges. Stop wins if both are hit in one candle."""
    day = m15.index[i].date()
    j = i + 1
    first = m15.iloc[j]
    if m15.index[j].date() != day or m15.index[j].strftime("%H:%M") > b.LAST_ENTRY:
        return {}
    if (s == 1 and first.High < entry) or (s == -1 and first.Low > entry):
        return {}
    fill = max(first.Open, entry) if s == 1 else min(first.Open, entry)
    dist = (fill - stop) * s
    if dist <= 0:
        return {}
    target = fill + s * mult * dist
    exit_px = None
    for k in range(j, len(m15)):
        if m15.index[k].date() != day:
            break
        c = m15.iloc[k]
        if (s == 1 and c.Low <= stop) or (s == -1 and c.High >= stop):
            gap = k > j and (c.Open - stop) * s < 0
            exit_px = c.Open if gap else stop
        elif (s == 1 and c.High >= target) or (s == -1 and c.Low <= target):
            exit_px = target
        elif m15.index[k].strftime("%H:%M") >= b.SQUARE_OFF:
            exit_px = c.Close
        else:
            last = c.Close
        if exit_px is not None:
            break
    if exit_px is None:
        exit_px = last
    gross = (exit_px - fill) * s / dist
    qty = int(b.CAPITAL * b.LEVERAGE // abs(fill))   # abs: mirrored shorts
    while qty > 0 and qty * dist + b.charges(fill, qty) > b.MAX_RISK:
        qty -= 1
    net = float("nan")          # stays empty when not even 1 share fits your risk
    if qty:
        cost = b.charges(abs(fill), qty)
        net = ((exit_px - fill) * s * qty - cost) / (qty * dist + cost)
    return {f"gross_R_{mult}": gross, f"net_R_{mult}": net}


def compare(df, rule, col, cut):
    out = {}
    for period, part in (("older", df[df.time < cut]), ("newer", df[df.time >= cut])):
        yes, no = part[part[rule]][col].dropna(), part[~part[rule]][col].dropna()
        out[period] = (len(yes), yes.mean(), len(no), no.mean())
    return out


def report(df):
    days = sorted(df.time.dt.date.unique())
    cut = pd.Timestamp(days[int(len(days) * 2 / 3)])
    rules = [c for c in df.columns if df[c].dtype == bool]
    text = (f"RULE TEST REPORT\n{len(df)} signals, {df.symbol.nunique()} stocks, "
            f"{days[0]} to {days[-1]}. Older/newer split at {cut.date()}.\n"
            "R = result divided by amount risked. +0.10 means an average gain of 10% of risk.\n")
    table = []
    for mult in TARGETS:
        text += f"\n===== Target {mult} x stop =====\n"
        for kind in ("gross", "net"):
            col = f"{kind}_R_{mult}"
            x = df[col].dropna()
            if len(x):
                text += (f"All breakouts {kind}: n={len(x)}, win {(x > 0).mean():.0%}, "
                         f"average {x.mean():+.3f}R\n")
            else:
                text += f"All breakouts {kind}: no affordable trades\n"
        text += "Rule: gross R with rule / without (older | newer)\n"
        for rule in rules:
            g = compare(df, rule, f"gross_R_{mult}", cut)
            enough = all(min(v[0], v[2]) >= MIN_N for v in g.values())
            diff = [v[1] - v[3] for v in g.values()]
            with_rule = df[df[rule]][f"net_R_{mult}"].dropna()
            if not enough:
                verdict = "TOO FEW TRADES"
            elif min(diff) > 0.05:
                verdict = "HELPED in both periods"
            elif max(diff) < -0.05:
                verdict = "HURT in both periods"
            else:
                verdict = "NO CLEAR EFFECT"
            cells = " | ".join(f"{v[1]:+.2f}({v[0]}) / {v[3]:+.2f}({v[2]})" for v in g.values())
            net = (f"{with_rule.mean():+.2f}R on {len(with_rule)}" if len(with_rule)
                   else "none affordable")
            text += f"- {rule}: {cells}  -> {verdict}; net with rule {net}\n"
            table.append({"target": mult, "rule": rule, "older_with": g["older"][1],
                          "older_without": g["older"][3], "newer_with": g["newer"][1],
                          "newer_without": g["newer"][3], "net_with": with_rule.mean(),
                          "n_net": len(with_rule), "verdict": verdict})
    text += ("\nCAUTION: about 60 days is a small sample, many stocks move together, and "
             "testing many rules makes some look good by luck. Treat HELPED as a "
             "candidate to paper trade, not proof.\n")
    return text, pd.DataFrame(table)


def main(path):
    symbols, _ = w.read_watchlist(path)
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    rows, skipped = [], []
    for sym in symbols:
        try:
            m15 = b.fetch(sym, "15m", "60d")
            h1 = b.fetch(sym, "60m", "180d")
            d1 = b.fetch(sym, "1d", "3y")
            if min(len(m15), len(h1), len(d1)) < 50:
                raise ValueError("not enough data")
            if w.data_problems(sym, m15, h1, d1, now):
                raise ValueError("data unreliable")
            found = signals(sym, m15[m15.index + b.M15 <= now],
                            h1[h1.index + b.H1 <= now], d1)
            rows += found
            print(f"{sym}: {len(found)} signals")
        except Exception as e:
            skipped.append(f"{sym} ({e})")
    if not rows:
        print("No data to test.", skipped)
        return
    df = pd.DataFrame(rows)
    text, table = report(df)
    text += "Skipped: " + (", ".join(skipped) or "none")
    print(text)
    open("rule_report.txt", "w", encoding="utf-8").write(text)
    table.round(3).to_csv("rule_table.csv", index=False)
    df.to_csv("all_signals.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="?", default="watchlist.txt")
    p.add_argument("--brokerage", type=float, default=b.BROKERAGE_PER_ORDER)
    p.add_argument("--other-pct", type=float, default=b.OTHER_CHARGES_PCT * 100)
    o = p.parse_args()
    b.BROKERAGE_PER_ORDER, b.OTHER_CHARGES_PCT = o.brokerage, o.other_pct / 100
    main(o.file)
