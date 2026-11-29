"""Two intraday strategies on 5-minute data, plus an order simulator. Places no orders.
All rules are written for LONG trades; SHORT trades reuse them on mirrored prices."""
import numpy as np
import pandas as pd
import trading_bot as b
from strategy_lab import flip

M5 = pd.Timedelta("5min")
TICK = 0.05
LAST_SIGNAL = "14:30"      # no new orders after this time
EXIT_BAR = "15:05"         # open trades close at the end of this candle (15:10)
NAMES = {"REJ": "Sweep + Rejection", "ORB": "Opening Range Breakout"}
AGG = dict(Open="first", High="max", Low="min", Close="last", Volume="sum")


def hm(t):
    return t.strftime("%H:%M")


def trend(df):
    """Same result as trading_bot.trend (+1, -1, 0), computed much faster."""
    h, l = df.High.values, df.Low.values
    if len(h) < 5:
        return 0
    view = np.lib.stride_tricks.sliding_window_view
    hi = h[2:-2][h[2:-2] == view(h, 5).max(axis=1)]
    lo = l[2:-2][l[2:-2] == view(l, 5).min(axis=1)]
    if len(hi) < 2 or len(lo) < 2:
        return 0
    if hi[-1] > hi[-2] and lo[-1] > lo[-2]:
        return 1
    return -1 if hi[-1] < hi[-2] and lo[-1] < lo[-2] else 0


def vwap(m):
    day = m.index.date
    value = (m.High + m.Low + m.Close) / 3 * m.Volume
    return value.groupby(day).cumsum() / m.Volume.groupby(day).cumsum().replace(0, np.nan)


# Conditions in the order they are checked. "reach" records how many were passed.
STEPS = {
    "REJ": ["Swept the previous day level and closed back inside", "Strong rejection candle",
            "Right side of VWAP", "60 EMA and 9/21 EMA agree", "Volume above 20-candle average"],
    "ORB": ["Opening candle not bigger than 1.75%", "15m close outside range by 11:00",
            "Breakout volume 1.5x", "Right side of VWAP"]}
LAST_STEPS = ["Signal by 14:30", "Fits your risk after charges"]


def mark(reach, n):
    if reach is not None:
        reach[0] = max(reach[0], n)


def prepare(m5, h1, d1):
    """Everything needed for one direction (pass mirrored prices for shorts)."""
    m5 = m5.copy()
    m5["VWAP"] = vwap(m5)
    m5["EMA"] = m5.Close.ewm(span=20, adjust=False).mean()
    m15 = m5[list(AGG)].resample("15min").agg(AGG).dropna()
    m15["VWAP"] = m5.VWAP.resample("15min").last().reindex(m15.index)   # exact 5m VWAP
    m15["EMA"] = m15.Close.ewm(span=20, adjust=False).mean()
    m15["VOLAVG"] = m15.Volume.rolling(20).mean().shift()

    for n in (9, 21, 60):
        m5[f"E{n}"] = m5.Close.ewm(span=n, adjust=False).mean()
    m5["VOL20"] = m5.Volume.rolling(20).mean()
    return dict(m5=m5, m15=m15, h1=h1, d1=d1)


def tier(value, levels, default):
    """First (test, points) pair that passes, for scoring."""
    for limit, points in levels:
        if value >= limit:
            return points
    return default


def point(a, y, side, text):
    """Chart marker at candle a. side -1 draws it under the price, +1 over it (long view)."""
    return dict(kind="point", a=int(a), y=y, side=side, text=text)


def line(a, b, y, text):
    return dict(kind="line", a=int(a), b=b, y=y, text=text)


def box(a, b, y, y2, text):
    return dict(kind="box", a=int(a), b=b, y=y, y2=y2, text=text)


def order(strategy, k, kind, entry, stop, why, rr=None, target=None, bars=1, quality=(),
          marks=()):
    """k is the 5m candle (position in the day) whose close gives the signal."""
    return dict(strategy=strategy, k=k, kind=kind, entry=entry, stop=stop, rr=rr,
                target=target, bars=bars, why=why, quality=list(quality),
                marks=list(marks))


def rejection(day, prev_low, reach=None):
    """Sweep of yesterday's low and a strong close back above it (mirrored for shorts)."""
    o, h, l, c = (day[v].values for v in ["Open", "High", "Low", "Close"])
    for i in range(2, len(day)):
        closed = day.index[i] + M5
        if not "09:45" <= hm(day.index[i]) <= "14:15":
            continue
        bar, low3, spread = day.iloc[i], l[i - 2:i + 1].min(), h[i] - l[i]
        position = (h[i] - c[i]) / spread if spread > 0 else 1.0     # 0 = closed at the top
        volume = bar.Volume / bar.VOL20 if bar.VOL20 > 0 else 0.0
        checks = [low3 < prev_low < c[i], c[i] > o[i] and position <= 0.40,
                  c[i] > bar.VWAP, c[i] > bar.E60 and bar.E9 > bar.E21,
                  bar.Volume > bar.VOL20]
        passed = next((n for n, ok in enumerate(checks) if not ok), len(checks))
        mark(reach, passed)
        if passed < len(checks):
            continue
        stop = low3 - abs(c[i]) * 0.001
        at = i - 2 + int(np.argmin(l[i - 2:i + 1]))
        depth = (prev_low - low3) / abs(prev_low)
        marks = [
            line(0, None, prev_low, f"Yesterday's {{low}} {abs(prev_low):.2f}. Many stop "
                 "orders rest just {below} it."),
            point(at, low3, -1, f"Liquidity sweep ({hm(day.index[at])}): price reached "
                  f"{abs(low3):.2f}, {{below}} that level."),
            point(i, h[i], 1, f"Rejection candle closed at {abs(c[i]):.2f} ({hm(closed)}), "
                  "back {above} the level, {above} VWAP and the 60 EMA, with the 9 EMA "
                  "{above} the 21 EMA."),
            dict(kind="volume", a=i, split=None, b=i, text="Signal candle volume (orange) "
                 f"was {volume:.1f}x its 20-candle average.")]
        return order("REJ", i, "market", c[i], stop,
                     f"Swept yesterday's level {abs(prev_low):.2f} and closed back inside "
                     f"with a strong candle at {hm(closed)}, {volume:.1f}x volume.",
                     rr=1.5, marks=marks, quality=[
                         ("Close near the candle extreme",
                          tier(-position, [(-0.15, 20), (-0.25, 14)], 8), 20),
                         ("Signal volume", tier(volume, [(2, 15), (1.5, 10)], 5), 15),
                         ("Depth of the sweep", tier(depth, [(0.002, 15), (0.001, 10)], 5), 15)])
    return None


def opening_range(day, m15_day, reach=None):
    if not len(m15_day) or hm(m15_day.index[0]) != "09:15":
        return None
    first = m15_day.iloc[0]
    top, bottom = first.High, first.Low
    if (top - bottom) / abs(first.Close) > 0.0175:
        return None
    mark(reach, 1)
    for t, bar in m15_day.iloc[1:].iterrows():
        close_time = t + b.M15
        if hm(close_time) > "11:00":
            break
        if bar.Close > top:
            loud = bar.Volume >= 1.5 * bar.VOLAVG
            mark(reach, 2 + int(loud) + int(loud and bar.Close > bar.VWAP))
        if bar.Close > top and bar.Volume >= 1.5 * bar.VOLAVG and bar.Close > bar.VWAP:
            k = day.index.searchsorted(close_time) - 1
            if k < 0 or day.index[k] + M5 != close_time:
                return None
            mid = (top + bottom) / 2
            size_pc = (top - bottom) / abs(first.Close)
            marks = [
                box(0, 2, bottom, top, f"Opening range 9:15 to 9:30: {abs(bottom):.2f} and "
                    f"{abs(top):.2f} (size {size_pc:.1%})."),
                line(3, None, top, f"Breakout line: the range {{high}} {abs(top):.2f}."),
                line(3, None, mid, f"Range middle {abs(mid):.2f}: the stop."),
                point(k, bar.High, 1, f"Breakout: the 15m candle closed at "
                      f"{abs(bar.Close):.2f} ({hm(close_time)}), {{above}} the range and VWAP."),
                dict(kind="volume", a=k - 2, split=None, b=k, text="Breakout volume (orange "
                     f"bars) was {bar.Volume / bar.VOLAVG:.1f}x the 20-candle 15m average.")]
            return order("ORB", k, "market", bar.Close, mid,
                         f"15m candle closed beyond the opening range {abs(top):.2f} at "
                         f"{hm(close_time)} with {bar.Volume / bar.VOLAVG:.1f}x volume, "
                         "on the right side of VWAP.", rr=2.0, marks=marks, quality=[
                             ("Breakout volume",
                              tier(bar.Volume / bar.VOLAVG, [(3, 20), (2, 14)], 8), 20),
                             ("Narrow opening range",
                              tier(-(top - bottom) / abs(first.Close),
                                   [(-0.008, 15), (-0.012, 10)], 5), 15),
                             ("Early breakout", 15 if hm(close_time) <= "10:00" else
                              10 if hm(close_time) <= "10:30" else 5, 15)])
    return None


def day_orders(p):
    """{date: [orders]} for one direction."""
    m5, m15 = p["m5"], p["m15"]
    days = {d: x for d, x in m5.groupby(m5.index.date)}
    quarters = {d: x for d, x in m15.groupby(m15.index.date)}
    out, prev = {}, None
    for date, day in days.items():
        if prev is not None:
            q = quarters.get(date, m15.iloc[:0])
            reach = {k: [0] for k in STEPS}
            found = [rejection(day, prev.Low.min(), reach["REJ"]),
                     opening_range(day, q, reach["ORB"])]
            reach = {k: v[0] for k, v in reach.items()}
            for x in found:
                if x and hm(day.index[x["k"]] + M5) <= LAST_SIGNAL:
                    reach[x["strategy"]] += 1
            out[date] = (day, [x for x in found
                               if x and hm(day.index[x["k"]] + M5) <= LAST_SIGNAL], reach)
        prev = day
    return out


def size(price, dist):
    qty = int(b.CAPITAL * b.LEVERAGE // price)
    while qty > 0 and qty * dist + b.charges(price, qty) > b.MAX_RISK:
        qty -= 1
    return qty


def simulate(day, x):
    """Walks the candles after the signal. If stop and target share a candle, stop wins.
    status: pending | cancelled | open | closed."""
    o, h, l, c = (day[v].values for v in ["Open", "High", "Low", "Close"])
    idx, s, stop, n = day.index, x["k"] + 1, x["stop"], len(day)
    goal = x["target"] if x["target"] is not None else \
        x["entry"] + x["rr"] * (x["entry"] - stop)
    fill = None
    if x["kind"] == "market":
        if s >= n:
            return dict(status="pending")
        fill, f = o[s], s
        if fill <= stop:
            return dict(status="cancelled", at=idx[s] + M5)
        if x["target"] is None:
            goal = fill + x["rr"] * (fill - stop)
    else:
        for k in range(s, min(s + x["bars"], n)):
            if l[k] <= x["entry"]:
                fill, f = min(o[k], x["entry"]), k
                if fill <= stop:
                    return dict(status="cancelled", at=idx[k] + M5)
                break
            if h[k] >= goal or hm(idx[k]) >= "15:00":      # ran away, or too late
                return dict(status="cancelled", at=idx[k] + M5)
        if fill is None:
            if n >= s + x["bars"]:
                return dict(status="cancelled", at=idx[s + x["bars"] - 1] + M5)
            return dict(status="pending")
    exit_px, status, reason = None, "closed", None
    for k in range(f, n):
        if l[k] <= stop:
            exit_px, reason = (min(o[k], stop) if k > f else stop), "stop"
        elif h[k] >= goal and (k > f or x["kind"] == "market"):
            exit_px, reason = goal, "target"
        elif hm(idx[k]) >= EXIT_BAR:
            exit_px, reason = c[k], "time"
        if exit_px is not None:
            break
    if exit_px is None:
        exit_px, status, reason, k = c[-1], "open", "open", n - 1
    dist, price = fill - stop, abs(fill)
    qty = size(price, dist)
    net, cost, rupees = np.nan, 0.0, np.nan
    if qty:
        cost = b.charges(price, qty)
        rupees = qty * (exit_px - fill) - cost
        net = rupees / (qty * dist + cost)
    both = reason == "stop" and h[k] >= goal
    return dict(status=status, fill=fill, goal=goal, gross=(exit_px - fill) / dist, net=net,
                fill_k=f, exit_k=k, exit=exit_px, reason=reason, qty=qty, cost=cost,
                rupees=rupees, both=both,
                best=(h[f:k + 1].max() - fill) / dist, worst=(l[f:k + 1].min() - fill) / dist)


def facts(p, hours, day, k, entry, dist):
    """What was knowable when the signal candle closed (prices mirrored for shorts)."""
    m5, bar = p["m5"], day.iloc[k]
    i = m5.index.get_loc(day.index[k])
    usual = m5.Volume.iloc[max(i - 20, 0):i].mean()
    before = m5.iloc[:m5.index.get_loc(day.index[0])]
    levels, gap = [], np.nan
    if len(before):
        prev = before[before.index.date == before.index[-1].date()]
        levels.append(prev.High.max())
        gap = (day.Open.iloc[0] - prev.Close.iloc[-1]) / abs(prev.Close.iloc[-1]) * 100
    h = hours.High.values
    levels += [h[j] for j in range(2, len(h) - 2) if h[j] == h[j - 2:j + 3].max()]
    above = [v for v in levels if v > entry]
    spread = bar.High - bar.Low
    return dict(
        stop_pct=dist / abs(entry) * 100,
        room_r=min((min(above) - entry) / dist, 9.99) if above else 9.99,
        vol_ratio=bar.Volume / usual if usual > 0 else np.nan,
        body=(bar.Close - bar.Open) / spread if spread > 0 else 0.0,
        vwap_r=(bar.Close - bar.VWAP) / dist,
        gap_pct=gap)


def candidates(symbol, m5, h1, d1, reasons=None):
    """Affordable signals by date, long and short, with a 0-3 agreement score."""
    out = {}
    for sign in (1, -1):
        frames = (m5, h1, d1) if sign == 1 else (flip(m5), flip(h1), flip(d1))
        p = prepare(*frames)
        for date, (day, orders, reach) in day_orders(p).items():
            out.setdefault(date, [])
            fits = set()
            for x in orders:
                k = x["k"]
                time = day.index[k] + M5
                price, dist = abs(x["entry"]), x["entry"] - x["stop"]
                if dist <= 0:
                    continue
                qty = size(price, dist)
                if not qty or (x["strategy"] == "REJ" and qty < 3):
                    continue
                fits.add(x["strategy"])
                daily = p["d1"][p["d1"].index.normalize() < time.normalize()].tail(90)
                hours = p["h1"][p["h1"].index + b.H1 <= time].tail(80)
                agree = [name for name, yes in (
                    ("1D trend", trend(daily) == 1), ("1H trend", trend(hours) == 1),
                    ("VWAP side", day.Close.iloc[k] > day.VWAP.iloc[k])) if yes]
                share = b.charges(price, qty) / (qty * dist)
                parts = [("1D trend agrees", 15 * ("1D trend" in agree), 15),
                         ("1H trend agrees", 10 * ("1H trend" in agree), 10),
                         ("Right side of VWAP", 10 * ("VWAP side" in agree), 10),
                         ("Charges small against the stop",
                          15 if share <= 0.6 else 8 if share <= 1.0 else 0, 15)]
                parts = x["quality"] + parts
                known = facts(p, hours, day, k, x["entry"], dist)
                known.update(d1_agrees="1D trend" in agree, h1_agrees="1H trend" in agree)
                out[date].append(dict(x, symbol=symbol, sign=sign, time=time, qty=qty,
                                      facts=known,
                                      day=day, agree=agree, cost_share=share, parts=parts,
                                      score=int(sum(p[1] for p in parts))))
            # your rule: one rejection trade per stock per day, whichever comes first
            late = sorted((c for c in out[date] if c["strategy"] == "REJ"),
                          key=lambda c: c["time"])[1:]
            out[date] = [c for c in out[date] if not any(c is z for z in late)]
            if reasons is not None:
                for name, n in reach.items():
                    passed = n + int(name in fits)
                    reasons.append((symbol, date, sign, name, passed))
    return out


def blockers(reasons, strategy):
    """How many stock-days (either direction) get past each condition."""
    best = {}
    for symbol, date, _, name, n in reasons:
        if name == strategy:
            best[symbol, date] = max(n, best.get((symbol, date), 0))
    rows, before = [], len(best)
    for k, label in enumerate(STEPS[strategy] + LAST_STEPS, 1):
        left = sum(n >= k for n in best.values())
        rows.append({"Condition": label, "Passed": left, "Stopped here": before - left})
        before = left
    return len(best), pd.DataFrame(rows)


def why_not(reasons, symbol, date):
    lines = []
    for name, steps in STEPS.items():
        n = max((r[4] for r in reasons if r[:2] == (symbol, date) and r[3] == name), default=0)
        labels = steps + LAST_STEPS
        lines.append(f"{NAMES[name]}: " + ("signal" if n >= len(labels)
                                          else "stopped at '" + labels[n] + "'"))
    return lines


def by_target(by_day, before, targets=(1.0, 1.5, 2.0)):
    """The same past signals with different targets."""
    rows = []
    for date, day_list in by_day.items():
        if date >= before:
            continue
        for c in day_list:
            for rr in targets:
                r = simulate(c["day"], dict(c, target=None, rr=rr))
                if r["status"] == "closed" and pd.notna(r["net"]):
                    rows.append((NAMES[c["strategy"]], rr, r["reason"], r["gross"],
                                 r["net"]))
    x = pd.DataFrame(rows, columns=["Strategy", "Target R", "reason", "gross", "net"])
    if not len(x):
        return x
    return pd.DataFrame([
        {"Strategy": name, "Target R": rr, "Trades": len(g), **record(g),
         "R_before": round(g.gross.mean(), 2), "R_after": round(g.net.mean(), 2)}
        for (name, rr), g in x.groupby(["Strategy", "Target R"])])


def pick(day_list):
    """The one daily trade, chosen with no hindsight. Returns (candidate, result)."""
    free = pd.Timestamp.min
    for time in sorted({c["time"] for c in day_list}):
        if time < free:
            continue
        now = [c for c in day_list if c["time"] == time]
        best = min(now, key=lambda c: (-c["score"], c["cost_share"], c["symbol"],
                                       c["strategy"]))
        result = simulate(best["day"], best)
        if result["status"] != "cancelled":
            return best, result
        free = result["at"]
    return None, None


def record(x):
    """Won = target hit. Lost = stop hit. Trades closed at 15:10 are left out."""
    won, lost = int((x.reason == "target").sum()), int((x.reason == "stop").sum())
    return {"Won": won, "Lost": lost, "Win rate": f"{won / (won + lost):.0%}"
            if won + lost else "-", "15:10 exits": len(x) - won - lost}


def losing_run(values):
    worst = run = 0
    for v in values:
        run = run + 1 if v <= 0 else 0
        worst = max(worst, run)
    return worst


def band(score):
    return "70-100" if score >= 70 else "50-69" if score >= 50 else "0-49"


def trades(by_day, before, rr=None):
    """Every filled past signal. rr=None keeps each strategy's own target."""
    rows = []
    for date, day_list in sorted(by_day.items()):
        if date >= before:
            continue
        chosen, _ = pick(day_list)
        for c in sorted(day_list, key=lambda c: c["time"]):
            r = simulate(c["day"], c if rr is None else dict(c, target=None, rr=rr))
            if r["status"] == "closed" and pd.notna(r["net"]):
                rows.append(dict(date=date, time=hm(c["time"]), symbol=c["symbol"],
                                 strategy=NAMES[c["strategy"]],
                                 side="LONG" if c["sign"] == 1 else "SHORT",
                                 score=c["score"], band=band(c["score"]),
                                 entry=round(abs(r["fill"]), 2),
                                 stop=round(abs(c["stop"]), 2),
                                 target=round(abs(r["goal"]), 2), qty=r["qty"],
                                 exit=round(abs(r["exit"]), 2),
                                 exit_time=hm(c["day"].index[r["exit_k"]] + M5),
                                 reason=r["reason"], rupees=r["rupees"],
                                 gross=r["gross"], net=r["net"], daily_pick=c is chosen,
                                 run_r=max((c["day"].High.iloc[r["fill_k"] + 1:r["exit_k"]]
                                            .max() - r["fill"]) /
                                           (r["fill"] - c["stop"]), 0)
                                 if r["exit_k"] > r["fill_k"] + 1 else 0.0,
                                 **{n: round(v, 2) if isinstance(v, float) else v
                                    for n, v in c["facts"].items()}))
    return pd.DataFrame(rows)


def history(by_day, before):
    every = trades(by_day, before)
    return every, every[every.daily_pick] if len(every) else every


def stats(x):
    curve = x.net.cumsum()
    return {"Trades": len(x), **record(x), "R after": round(x.net.mean(), 2),
            "Net ₹": round(x.rupees.sum()), "Total R": round(x.net.sum(), 1),
            "Biggest fall R": round((curve.cummax().clip(lower=0) - curve).max(), 1),
            "Verdict": "too few" if len(x) < 30 else
            "positive, unproven" if x.net.mean() > 0 else "lost money"}


def summary(every, daily):
    rows = []
    groups = [(n, every[every.strategy == n] if len(every) else every) for n in NAMES.values()]
    for name, x in groups + [("YOUR DAILY PICK", daily)]:
        if not len(x):
            rows.append({"Strategy": name, "Trades": 0, "Verdict": "no trades"})
            continue
        net = x.net.mean()
        rows.append({"Strategy": name, "Trades": len(x), **record(x),
                     "R after charges": round(net, 2), "Net ₹": round(x.rupees.sum()),
                     "Verdict": "too few" if len(x) < 30 else
                     "positive, unproven" if net > 0 else "lost money"})
    return pd.DataFrame(rows)


def levels(p_long, p_short, date):
    """Plain-language levels for one stock, so every stock has an analysis."""
    m5, m15 = p_long["m5"], p_long["m15"]
    day = m5[m5.index.date == date]
    prev = m5[m5.index.date < date]
    if not len(day) or not len(prev):
        return ["Not enough data."]
    prev = prev[prev.index.date == prev.index[-1].date()]
    price, vw, high, low = day.Close.iloc[-1], day.VWAP.iloc[-1], prev.High.max(), prev.Low.min()
    q = m15[m15.index.date == date]
    top, bottom = q.High.iloc[0], q.Low.iloc[0]
    wide = (top - bottom) / q.Close.iloc[0]
    return [f"Price {price:.2f}, VWAP {vw:.2f}, 60 EMA {day.E60.iloc[-1]:.2f}",
            f"Sweep + Rejection: previous day high {high:.2f} "
            f"({'taken' if day.High.max() > high else 'not taken'}), low {low:.2f} "
            f"({'taken' if day.Low.min() < low else 'not taken'})",
            f"Opening range {bottom:.2f} to {top:.2f}, size {wide:.1%}"
            + (", too big: skip" if wide > 0.0175 else "")]
