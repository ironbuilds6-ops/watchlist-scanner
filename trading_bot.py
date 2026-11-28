"""Strategy v0.2 bot: backtest + signal scan. Places NO orders.

Colab:  !pip install yfinance   then paste this file into a cell and run.
Laptop: pip install yfinance pandas ; python trading_bot.py
"""
import numpy as np
import pandas as pd

# ---------- settings (test values, change one at a time) ----------
SYMBOLS = ["TECHM.NS", "CDSL.NS", "TATASTEEL.NS", "ITC.NS", "ONGC.NS", "WIPRO.NS"]
CAPITAL, LEVERAGE = 1000, 5          # check real intraday margin with your broker
MAX_RISK = 25                        # rupees per trade, INCLUDING charges
MIN_RR = 2.0                         # reward:risk after charges
MAX_TRADES_PER_DAY = 2               # across all symbols
EMA_LEN, VOL_LEN, VOL_MULT = 20, 20, 1.5
SR_LOOKBACK = 10                     # 15m candles that define support/resistance
LAST_ENTRY, SQUARE_OFF = "14:30", "14:45"  # candle start times
BROKERAGE_PER_ORDER = 5.0            # ESTIMATE: put your broker's figure here
OTHER_CHARGES_PCT = 0.0006           # ESTIMATE: taxes + slippage, round trip
M15, H1 = pd.Timedelta("15min"), pd.Timedelta("60min")


def fetch(symbol, interval, period):
    import yfinance as yf
    df = yf.download(symbol, interval=interval, period=period,
                     auto_adjust=False, progress=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def atr(df, n=14):
    prev = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - prev).abs(),
                    (df.Low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def find_zones(df, bar_len):
    """Base of 1-5 small candles followed by a strong exit candle."""
    zones, a = [], atr(df)
    o, h, l, c = (df[x].values for x in ["Open", "High", "Low", "Close"])
    for i in range(20, len(df)):
        ref = a.iloc[i - 1]
        if not ref > 0 or abs(c[i] - o[i]) < 1.2 * ref:
            continue
        j = i - 1
        while j >= 0 and i - j <= 5 and abs(c[j] - o[j]) <= 0.5 * ref:
            j -= 1
        if j == i - 1:
            continue
        top, bot = h[j + 1:i].max(), l[j + 1:i].min()
        kind = "supply" if c[i] < bot else "demand" if c[i] > top else None
        if kind:
            zones.append(dict(kind=kind, top=top, bot=bot, made=df.index[i] + bar_len))
    return zones


def trend(df):
    """+1 higher highs & lows, -1 lower highs & lows, else 0 (confirmed swings only)."""
    hi, lo = [], []
    for i in range(2, len(df) - 2):
        if df.High.iloc[i] == df.High.iloc[i - 2:i + 3].max():
            hi.append(df.High.iloc[i])
        if df.Low.iloc[i] == df.Low.iloc[i - 2:i + 3].min():
            lo.append(df.Low.iloc[i])
    if len(hi) < 2 or len(lo) < 2:
        return 0
    if hi[-1] > hi[-2] and lo[-1] > lo[-2]:
        return 1
    if hi[-1] < hi[-2] and lo[-1] < lo[-2]:
        return -1
    return 0


def charges(entry, qty):
    return 2 * BROKERAGE_PER_ORDER + entry * qty * OTHER_CHARGES_PCT


def size_trade(entry, stop, target):
    """Largest quantity within risk and margin, or None if the trade fails the rules."""
    dist, reward = abs(entry - stop), abs(target - entry)
    qty = int(CAPITAL * LEVERAGE // entry)
    while qty > 0 and qty * dist + charges(entry, qty) > MAX_RISK:
        qty -= 1
    if qty == 0:
        return None
    cost = charges(entry, qty)
    if (qty * reward - cost) / (qty * dist + cost) < MIN_RR:
        return None
    return qty


def untouched(zone, h1, now):
    """True if no earlier day's candle has come back into the zone."""
    past = h1[(h1.index >= zone["made"]) & (h1.index < now.normalize())]
    if zone["kind"] == "supply":
        return not (past.High >= zone["bot"]).any()
    return not (past.Low <= zone["top"]).any()


def setup_at(i, m15, h1, d1, zh, zd):
    """Check candle i (just closed) for a trigger. Uses only data known at that time."""
    bar = m15.iloc[i]
    now = m15.index[i] + M15
    prior = m15.iloc[i - SR_LOOKBACK:i]
    avg_vol = m15.Volume.iloc[i - VOL_LEN:i].mean()
    if not bar.Volume >= VOL_MULT * avg_vol or avg_vol <= 0:
        return None
    if bar.Close < prior.Low.min() and bar.Close < bar.EMA:
        side = -1
    elif bar.Close > prior.High.max() and bar.Close > bar.EMA:
        side = 1
    else:
        return None
    own, opp = ("supply", "demand") if side == -1 else ("demand", "supply")

    h1_past = h1[h1.index + H1 <= now]
    d1_past = d1[d1.index.normalize() < now.normalize()]
    day = m15.iloc[:i + 1]
    day = day[day.index.date == m15.index[i].date()]
    hi, lo = day.High.max(), day.Low.min()

    def tapped(z):  # today's price reached the zone and has not closed through it
        if z["made"] > now:
            return False
        if side == -1:
            return hi >= z["bot"] and bar.Close < z["bot"] and day.Close.max() <= z["top"]
        return lo <= z["top"] and bar.Close > z["top"] and day.Close.min() >= z["bot"]

    at_daily = any(z["kind"] == own and tapped(z) for z in zd)
    t_d, t_h = trend(d1_past.tail(90)), trend(h1_past.tail(80))
    if not (at_daily or (t_d == side and t_h != -side)):
        return None
    zones = [z for z in zh if z["kind"] == own and tapped(z) and untouched(z, h1_past, now)]
    if not zones:   # note: v1 handles zone retests only, not plain broken-level retests
        return None
    z = zones[-1]
    stop = max(z["top"], hi if hi <= z["top"] * 1.003 else z["top"]) if side == -1 \
        else min(z["bot"], lo if lo >= z["bot"] * 0.997 else z["bot"])
    stop *= 1.001 if side == -1 else 0.999
    entry = bar.Low - 0.05 if side == -1 else bar.High + 0.05

    levels = []
    for q in zh:    # nearest opposing zone not yet broken
        if q["kind"] != opp or q["made"] > now:
            continue
        after = h1_past[h1_past.index >= q["made"]]
        if side == -1 and q["top"] < entry and not (after.Close < q["bot"]).any():
            levels.append(q["top"])
        if side == 1 and q["bot"] > entry and not (after.Close > q["top"]).any():
            levels.append(q["bot"])
    if not levels:
        return None
    target = max(levels) if side == -1 else min(levels)
    qty = size_trade(entry, stop, target)
    if not qty:
        return None

    sweep = (prior.High.max() < hi) if side == -1 else (prior.Low.min() > lo)
    a, c = m15.iloc[i - 2], bar
    fvg = (c.High < a.Low) if side == -1 else (c.Low > a.High)
    return dict(time=now, side="SHORT" if side == -1 else "LONG", s=side,
                entry=round(entry, 2), stop=round(stop, 2), target=round(target, 2),
                qty=qty, fvg=bool(fvg), sweep=bool(sweep))


def simulate(i, setup, m15):
    """Entry on a break in the next candle. If stop and target both hit, count the stop."""
    s, day = setup["s"], m15.index[i].date()
    j = i + 1
    if j >= len(m15) or m15.index[j].date() != day or \
            m15.index[j].strftime("%H:%M") > LAST_ENTRY:
        return None
    b = m15.iloc[j]
    if (s == -1 and b.Low > setup["entry"]) or (s == 1 and b.High < setup["entry"]):
        return None
    fill = min(b.Open, setup["entry"]) if s == -1 else max(b.Open, setup["entry"])
    if (setup["target"] - fill) * s <= 0 or (fill - setup["stop"]) * s <= 0:
        return None                                         # gapped past target/stop
    qty = size_trade(fill, setup["stop"], setup["target"])  # re-check after gaps
    if not qty:
        return None
    exit_px, k = None, j
    while k < len(m15) and m15.index[k].date() == day:
        b = m15.iloc[k]
        stop_hit = b.High >= setup["stop"] if s == -1 else b.Low <= setup["stop"]
        tgt_hit = b.Low <= setup["target"] if s == -1 else b.High >= setup["target"]
        if stop_hit:
            exit_px = max(b.Open, setup["stop"]) if (s == -1 and k > j) else \
                min(b.Open, setup["stop"]) if (s == 1 and k > j) else setup["stop"]
        elif tgt_hit:
            exit_px = setup["target"]
        elif m15.index[k].strftime("%H:%M") >= SQUARE_OFF:
            exit_px = b.Close
        if exit_px is not None:
            break
        k += 1
    if exit_px is None:
        k -= 1
        exit_px = m15.Close.iloc[k]
    cost = charges(fill, qty)
    pnl = (exit_px - fill) * s * qty - cost
    risk = abs(fill - setup["stop"]) * qty + cost
    return {**setup, "entry_time": m15.index[j], "exit_time": m15.index[k] + M15,
            "entry": round(fill, 2), "qty": qty, "exit": round(exit_px, 2),
            "pnl": round(pnl, 2), "R": round(pnl / risk, 2)}


def run_symbol(symbol, m15, h1, d1, scan_only=False):
    m15 = m15.copy()
    m15["EMA"] = m15.Close.ewm(span=EMA_LEN, adjust=False).mean()
    zh, zd = find_zones(h1, H1), find_zones(d1, pd.Timedelta("1D"))
    trades, busy_until = [], pd.Timestamp.min
    start = max(VOL_LEN, SR_LOOKBACK, 2)
    if scan_only:
        start = len(m15) - 1
    for i in range(start, len(m15)):
        if m15.index[i] < busy_until or m15.index[i].strftime("%H:%M") >= LAST_ENTRY:
            continue
        setup = setup_at(i, m15, h1, d1, zh, zd)
        if not setup:
            continue
        if scan_only:
            return [{"symbol": symbol, **setup}]
        t = simulate(i, setup, m15)
        if t:
            trades.append({"symbol": symbol, **t})
            busy_until = t["exit_time"]
    return trades


def daily_limit(trades):
    kept, count = [], {}
    for t in sorted(trades, key=lambda x: x["entry_time"]):
        d = t["entry_time"].date()
        if count.get(d, 0) < MAX_TRADES_PER_DAY:
            kept.append(t)
            count[d] = count.get(d, 0) + 1
    return kept


def report(trades):
    if not trades:
        print("\nNo trades matched every rule in this period.")
        return
    df = pd.DataFrame(trades).drop(columns="s")
    df = df.sort_values("exit_time")
    equity = np.r_[0, df.pnl.cumsum()]
    print(df.to_string(index=False))
    print(f"\nTrades: {len(df)} | Win rate: {(df.pnl > 0).mean():.0%} | "
          f"Net: Rs {df.pnl.sum():.2f} | Avg R: {df.R.mean():.2f} | "
          f"Max drawdown: Rs {(np.maximum.accumulate(equity) - equity).max():.2f}")
    for tag in ["side", "fvg", "sweep"]:
        print("\n", df.groupby(tag).R.agg(["count", "mean"]))
    if len(df) < 30:
        print("\nFewer than 30 trades: too few to judge the strategy.")
    df.to_csv("trades.csv", index=False)


def main(mode="backtest"):
    results = []
    for sym in SYMBOLS:
        try:
            m15 = fetch(sym, "15m", "60d")
            h1 = fetch(sym, "60m", "180d")
            d1 = fetch(sym, "1d", "2y")
            if min(len(m15), len(h1), len(d1)) < 50:
                print(sym, "- not enough data, skipped")
                continue
            now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
            m15 = m15[m15.index + M15 <= now]            # closed candles only
            h1 = h1[h1.index + H1 <= now]
            found = run_symbol(sym, m15, h1, d1, scan_only=(mode == "scan"))
            if mode == "scan":
                found = [f for f in found if now - f["time"] < M15]
            results += found
            print(sym, "-", len(found), "setup(s)")
        except Exception as e:
            print(sym, "- error:", e)
    if mode == "scan":
        print(pd.DataFrame(results).drop(columns="s") if results else "No fresh setup now.")
    else:
        report(daily_limit(results))


if __name__ == "__main__":
    main("backtest")      # change to "scan" to check the latest closed candle
