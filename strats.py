"""Four intraday strategies on 5-minute data, plus an order simulator. Places no orders.
All rules are written for LONG trades; SHORT trades reuse them on mirrored prices."""
import numpy as np
import pandas as pd
import trading_bot as b
from strategy_lab import flip

M5 = pd.Timedelta("5min")
TICK = 0.05
LAST_SIGNAL = "14:30"      # no new orders after this time
EXIT_BAR = "15:05"         # open trades close at the end of this candle (15:10)
NAMES = {"SWEEP": "Liquidity Sweep + FVG", "VWAP": "VWAP + 20 EMA Pullback",
         "ORB": "Opening Range Breakout", "ZONE": "1H Zone + CHoCH"}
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
    "SWEEP": ["Opened inside yesterday's range and swept the level",
              "Closed back inside within 3 candles",
              "Strong candle (1.5x body) leaving a gap within 6 candles"],
    "VWAP": ["15m trend agrees (9:30 to 11:30)", "Pulled back to 20 EMA or VWAP",
             "Held VWAP", "Volume fell during pullback", "Engulfing or hammer candle"],
    "ORB": ["Opening candle not bigger than 1.75%", "15m close outside range by 11:00",
            "Breakout volume 1.5x", "Right side of VWAP"],
    "ZONE": ["Untested 1H zone exists", "Price reached the zone",
             "5m change of character inside zone", "Origin candle gives a valid entry",
             "Room for at least 1.5R"]}
LAST_STEPS = ["Signal by 14:30", "Fits your risk after charges"]


def mark(reach, n):
    if reach is not None:
        reach[0] = max(reach[0], n)


def prepare(m5, h1, d1):
    """Everything needed for one direction (pass mirrored prices for shorts)."""
    m5 = m5.copy()
    m5["VWAP"] = vwap(m5)
    m5["EMA"] = m5.Close.ewm(span=20, adjust=False).mean()
    m5["BODY"] = (m5.Close - m5.Open).abs().rolling(20).mean().shift()
    m15 = m5[list(AGG)].resample("15min").agg(AGG).dropna()
    m15["VWAP"] = m5.VWAP.resample("15min").last().reindex(m15.index)   # exact 5m VWAP
    m15["EMA"] = m15.Close.ewm(span=20, adjust=False).mean()
    m15["VOLAVG"] = m15.Volume.rolling(20).mean().shift()

    zones, h, c = b.find_zones(h1, b.H1), h1.High.values, h1.Close.values
    demand, supply = [], []
    for z in zones:
        if not z["top"] > z["bot"]:
            continue
        i = h1.index.searchsorted(z["made"] - b.H1)        # the strong exit candle
        after = h1[h1.index >= z["made"]]
        if z["kind"] == "demand":
            hit = after.index[after.Low <= z["top"]]
            if i < 10 or not c[i] > h[i - 10:i].max():     # must break structure
                continue
            demand.append({**z, "touch": hit[0] if len(hit) else None})
        else:
            broken = after.index[after.Close > z["top"]]
            supply.append({**z, "broken": broken[0] if len(broken) else None})
    return dict(m5=m5, m15=m15, h1=h1, d1=d1, demand=demand, supply=supply)


def fresh_zones(p, now):
    """Demand zones no earlier day has returned to."""
    return [z for z in p["demand"] if z["made"] <= now.normalize() + pd.Timedelta("9h15min")
            and (z["touch"] is None or z["touch"] >= now.normalize())]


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


def sweep(day, prev_low, body, reach=None):
    o, h, l, c = (day[x].values for x in ["Open", "High", "Low", "Close"])
    below = np.where(l < prev_low)[0]
    if not len(below) or o[0] < prev_low:
        return None
    mark(reach, 1)
    k = below[0]
    back = [r for r in range(k, min(k + 3, len(day))) if c[r] > prev_low]
    if not back:
        return None
    r = back[0]
    mark(reach, 2)
    low = l[k:r + 1].min()
    for j in range(max(r, 1), min(r + 7, len(day) - 1)):
        if l[r + 1:j + 2].min(initial=np.inf) < low:
            return None
        if c[j] - o[j] >= 1.5 * body[j] and l[j + 1] > h[j - 1]:
            mark(reach, 3)
            mid = (h[j - 1] + l[j + 1]) / 2
            at = k + int(np.argmin(l[k:r + 1]))
            t = day.index
            marks = [
                line(0, None, prev_low, f"Yesterday's {{low}} {abs(prev_low):.2f}. Many stop "
                     "orders rest just {below} it."),
                point(at, low, -1, f"Liquidity sweep ({hm(t[at])}): price reached "
                      f"{abs(low):.2f}, {{below}} yesterday's {{low}}."),
                point(r, h[r], 1, f"Closed back inside yesterday's range ({hm(t[r] + M5)})."),
                point(j, o[j], -1, f"Strong {{up}} candle ({hm(t[j])}), body "
                      f"{(c[j] - o[j]) / body[j]:.1f}x the recent average."),
                box(j - 1, j + 13, h[j - 1], l[j + 1], "Fair value gap "
                    f"{abs(h[j - 1]):.2f} to {abs(l[j + 1]):.2f}. Entry is the middle "
                    f"({abs(mid):.2f}); stop is just {{below}} the sweep.")]
            return order("SWEEP", j + 1, "limit", mid, low - 3 * TICK,
                         f"Swept previous day level {abs(prev_low):.2f} at {hm(day.index[k])}, "
                         "closed back inside, then a strong candle left a fair value gap. "
                         "Entry is the middle of the gap.", rr=2.5, bars=12, marks=marks,
                         quality=[
                             ("Fast close back inside", {0: 15, 1: 10}.get(r - k, 5), 15),
                             ("Strength of the reversal candle",
                              tier((c[j] - o[j]) / body[j], [(2.5, 20), (2.0, 14)], 8), 20),
                             ("Size of the gap", tier((l[j + 1] - h[j - 1]) / abs(c[j]),
                                                      [(0.001, 15), (0.0005, 10)], 5), 15)])
    return None


def pullback(day, m15_day, reach=None):
    o, h, l, c, v = (day[x].values for x in ["Open", "High", "Low", "Close", "Volume"])
    vw, ema = day.VWAP.values, day.EMA.values
    times = day.index
    for i in range(6, len(day)):
        now = times[i] + M5
        if hm(now) > "11:30":
            break
        if hm(now) < "09:30":
            continue
        closed = m15_day[m15_day.index + b.M15 <= now]
        if not len(closed):
            continue
        t = closed.iloc[-1]
        if not (t.Close > t.EMA > t.VWAP and t.Close > t.VWAP):
            continue
        mark(reach, 1)
        touched = any(l[k] <= max(ema[k], vw[k]) + abs(vw[k]) * 0.001 for k in range(i - 2, i + 1))
        held = all(c[k] >= vw[k] - abs(vw[k]) * 0.002 for k in range(i - 2, i + 1))
        quiet = v[i - 3:i].mean() < v[i - 6:i - 3].mean()
        body = c[i] - o[i]
        engulf = body > 0 and c[i - 1] < o[i - 1] and c[i] >= o[i - 1] and o[i] <= c[i - 1]
        hammer = body > 0 and o[i] - l[i] >= 2 * body and h[i] - c[i] <= body
        passed = 0
        for ok in (touched, held, quiet, (engulf or hammer) and c[i] > vw[i]):
            if not ok:
                break
            passed += 1
        mark(reach, 1 + passed)
        if touched and held and quiet and (engulf or hammer) and c[i] > vw[i]:
            stop = l[i - 5:i + 1].min() - TICK
            at = i - 5 + int(np.argmin(l[i - 5:i + 1]))
            fell = v[i - 3:i].mean() / v[i - 6:i - 3].mean()
            lines = [n for n, series in (("20 EMA", ema), ("VWAP", vw)) if any(
                l[k] <= series[k] + abs(vw[k]) * 0.001 for k in range(i - 2, i + 1))]
            marks = [
                dict(kind="note", text="15m trend: price {above} the 20 EMA and VWAP, and "
                     "the 20 EMA {above} VWAP."),
                box(i - 2, i, l[i - 2:i + 1].min(), h[i - 2:i + 1].max(),
                    "Pullback to the " + (" and ".join(lines) or "20 EMA / VWAP")
                    + " without a strong close {below} VWAP."),
                dict(kind="volume", a=i - 6, split=i - 3, b=i - 1,
                     text=f"Volume fell: the orange bars average {fell:.0%} of the purple "
                     "bars before them."),
                point(i, h[i], 1, f"{'Engulfing' if engulf else 'Hammer'} candle closed at "
                      f"{hm(now)}: this is the trigger."),
                point(at, l[at], -1, f"Pullback swing {{low}} {abs(l[at]):.2f}: the stop sits "
                      "just beyond it.")]
            return order("VWAP", i, "market", c[i], stop,
                         f"15m trend above 20 EMA and VWAP; quiet pullback, then a "
                         f"{'engulfing' if engulf else 'hammer'} candle at {hm(now)}.", rr=2.0,
                         marks=marks,
                         quality=[
                             ("How quiet the pullback was",
                              tier(-v[i - 3:i].mean() / v[i - 6:i - 3].mean(),
                                   [(-0.6, 20), (-0.8, 14)], 8), 20),
                             ("Candle pattern", 15 if engulf else 10, 15),
                             ("Stayed on the right side of VWAP",
                              15 if (l[i - 2:i + 1] >= vw[i - 2:i + 1]).all() else 8, 15)])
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


def zone_choch(day, zones, supply, now_day, reach=None):
    o, h, l, c = (day[x].values for x in ["Open", "High", "Low", "Close"])
    if zones:
        mark(reach, 1)
    for z in sorted(zones, key=lambda z: -z["top"]):
        inside = np.where(l <= z["top"])[0]
        if not len(inside) or o[0] < z["bot"]:
            continue
        t0 = inside[0]
        mark(reach, 2)
        for t in range(t0 + 3, len(day)):
            if c[t0:t + 1].min() < z["bot"]:
                break                                       # zone failed
            m = t0 + int(np.argmin(l[t0:t + 1]))
            if m <= t0 or m >= t or l[m] > z["top"]:
                continue
            highs = [k for k in range(2, m) if h[k] == h[k - 2:k + 3].max()]
            if not highs:
                continue
            level = h[highs[-1]]
            if not (c[t] > level and (c[m:t] <= level).all()):
                continue
            mark(reach, 3)
            bears = [k for k in range(max(m - 5, 0), min(m + 2, t)) if c[k] < o[k]]
            if not bears:
                continue
            entry, stop = h[bears[-1]], l[m] - TICK
            dist = entry - stop
            if dist <= 0 or entry > c[t]:
                continue
            mark(reach, 4)
            target = entry + 3 * dist
            cap = None
            ahead = [s["bot"] for s in supply if s["made"] <= now_day and
                     (s["broken"] is None or s["broken"] >= now_day) and s["bot"] > entry]
            if ahead:
                if min(ahead) < target:
                    target = cap = min(ahead)
            if target - entry < 1.5 * dist:
                continue
            mark(reach, 5)
            times, first_high, ob = day.index, highs[-1], bears[-1]
            marks = [
                box(0, None, z["bot"], z["top"], "Untested 1H {demand} zone "
                    f"{abs(z['bot']):.2f} and {abs(z['top']):.2f}."),
                point(t0, h[t0], 1, f"Price entered the zone ({hm(times[t0])})."),
                point(m, l[m], -1, f"Swing {{low}} inside the zone {abs(l[m]):.2f}: the stop "
                      "sits just beyond it."),
                line(first_high, t, level, f"Structure level {abs(level):.2f}: the last 5m "
                     "swing {high} before that."),
                point(t, h[t], 1, f"Change of character: a candle closed {{above}} the level "
                      f"({hm(times[t] + M5)})."),
                box(ob, t + 12, l[ob], h[ob], f"Origin candle ({hm(times[ob])}): entry at "
                    f"{abs(entry):.2f} when price retests it.")]
            if cap is not None:
                marks.append(line(t, None, cap, f"Next 1H {{supply}} zone at {abs(cap):.2f} "
                                  "limits the target."))
            return order("ZONE", t, "limit", entry, stop,
                         f"Price returned to an untested 1H zone {abs(z['bot']):.2f} / "
                         f"{abs(z['top']):.2f}, then changed character at "
                         f"{hm(day.index[t] + M5)}. Entry is a retest of the origin candle.",
                         target=target, bars=12, marks=marks, quality=[
                             ("Room to the target",
                              tier((target - entry) / dist, [(2.99, 20), (2.0, 12)], 6), 20),
                             ("Narrow zone",
                              tier(-(z["top"] - z["bot"]) / abs(entry),
                                   [(-0.005, 15), (-0.01, 10)], 5), 15),
                             ("Quick change of character",
                              15 if t - t0 <= 6 else 10 if t - t0 <= 12 else 5, 15)])
    return None


def day_orders(p):
    """{date: [orders]} for one direction."""
    m5, m15 = p["m5"], p["m15"]
    days = {d: x for d, x in m5.groupby(m5.index.date)}
    quarters = {d: x for d, x in m15.groupby(m15.index.date)}
    out, prev = {}, None
    for date, day in days.items():
        if prev is not None:
            start = pd.Timestamp(date) + pd.Timedelta("9h15min")
            q = quarters.get(date, m15.iloc[:0])
            reach = {k: [0] for k in STEPS}
            found = [sweep(day, prev.Low.min(), day.BODY.values, reach["SWEEP"]),
                     pullback(day, q, reach["VWAP"]),
                     opening_range(day, q, reach["ORB"]),
                     zone_choch(day, fresh_zones(p, start), p["supply"], start, reach["ZONE"])]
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
                if not qty:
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
                    rows.append((NAMES[c["strategy"]], rr, r["gross"], r["net"]))
    x = pd.DataFrame(rows, columns=["Strategy", "Target R", "gross", "net"])
    if not len(x):
        return x
    return x.groupby(["Strategy", "Target R"]).agg(
        Trades=("net", "size"),
        Win_before=("gross", lambda v: f"{(v > 0).mean():.0%}"),
        Win_after=("net", lambda v: f"{(v > 0).mean():.0%}"),
        R_before=("gross", "mean"), R_after=("net", "mean")).round(2).reset_index()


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
    return {"Trades": len(x), "Win before charges": f"{(x.gross > 0).mean():.0%}",
            "Win after charges": f"{(x.net > 0).mean():.0%}",
            "R before": round(x.gross.mean(), 2), "R after": round(x.net.mean(), 2),
            "Total R": round(x.net.sum(), 1),
            "Biggest fall R": round((curve.cummax().clip(lower=0) - curve).max(), 1),
            "Losing run": losing_run(x.net),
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
        rows.append({"Strategy": name, "Trades": len(x), "Win": f"{(x.net > 0).mean():.0%}",
                     "R before charges": round(x.gross.mean(), 2),
                     "R after charges": round(net, 2),
                     "Worst losing run": losing_run(x.net),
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
    t = q.iloc[-1]
    trend = "up (above 20 EMA and VWAP)" if t.Close > t.EMA > t.VWAP else \
        "down (below 20 EMA and VWAP)" if t.Close < t.EMA < t.VWAP else "mixed"
    top, bottom = q.High.iloc[0], q.Low.iloc[0]
    wide = (top - bottom) / q.Close.iloc[0]
    lines = [f"Price {price:.2f}, VWAP {vw:.2f}",
             f"1) Sweep: previous day high {high:.2f} "
             f"({'taken' if day.High.max() > high else 'not taken'}), low {low:.2f} "
             f"({'taken' if day.Low.min() < low else 'not taken'})",
             f"2) VWAP pullback: 15m trend {trend}",
             f"3) Opening range {bottom:.2f} to {top:.2f}, size {wide:.1%}"
             + (", too big: skip" if wide > 0.0175 else "")]
    start = pd.Timestamp(date) + pd.Timedelta("9h15min")
    for p, label, sign in ((p_long, "demand", 1), (p_short, "supply", -1)):
        near = [z for z in fresh_zones(p, start) if z["top"] < sign * price]
        if near:
            z = max(near, key=lambda z: z["top"])
            a, c = sorted((abs(z["bot"]), abs(z["top"])))
            lines.append(f"4) Nearest untested 1H {label}: {a:.2f} to {c:.2f}")
        else:
            lines.append(f"4) No untested 1H {label} found beyond price")
    return lines
