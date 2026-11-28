"""Reads a TradingView watchlist export and writes a breakdown of each stock.
Keep this next to trading_bot.py. Price data comes from Yahoo, NOT TradingView.
Run: python watchlist.py watchlist.txt --brokerage 5 --other-pct 0.06   Places no orders.
"""
import argparse
import re
import pandas as pd
import trading_bot as b

SPECIAL = {"M_M": "M&M", "M_MFIN": "M&MFIN", "BAJAJ_AUTO": "BAJAJ-AUTO",
           "J_KBANK": "J&KBANK"}
# Known corporate actions (add new ones): data near these dates is treated as unreliable
CORPORATE_ACTIONS = {"TECHM.NS": ("2026-11-30", "1:1 bonus")}


def read_watchlist(path):
    """Returns (yahoo_symbols, skipped). Accepts NSE:XXX / BSE:XXX, comma or line separated."""
    good, skipped = [], []
    for item in re.split(r"[,\n]", open(path, encoding="utf-8-sig").read()):
        item = item.strip().upper()
        if not item or item.startswith("###"):
            continue
        ex, _, name = item.rpartition(":")
        suffix = {"NSE": ".NS", "BSE": ".BO", "": ".NS"}.get(ex)
        if suffix is None or name in ("NIFTY", "BANKNIFTY", "SENSEX") or "!" in name:
            skipped.append(item)
            continue
        name = SPECIAL.get(name, name.replace("_", "&"))
        if name + suffix not in good:
            good.append(name + suffix)
    return good, skipped


def word(t):
    return {1: "UP", -1: "DOWN", 0: "RANGE/unclear"}[t]


def swings(df):
    hi, lo = [], []
    for i in range(2, len(df) - 2):
        if df.High.iloc[i] == df.High.iloc[i - 2:i + 3].max():
            hi.append((i, df.High.iloc[i]))
        if df.Low.iloc[i] == df.Low.iloc[i - 2:i + 3].min():
            lo.append((i, df.Low.iloc[i]))
    return hi, lo


def zone_text(zones, df, price):
    """Nearest unbroken demand below / supply above, with tested status."""
    out = []
    for kind in ("demand", "supply"):
        found = []
        for z in zones:
            if z["kind"] != kind or z["top"] <= z["bot"]:
                continue
            after = df[df.index >= z["made"]]
            if kind == "demand":
                broken = (after.Close < z["bot"]).any()
                tested = (after.Low <= z["top"]).any()
                dist = max(price - z["top"], 0)
            else:
                broken = (after.Close > z["top"]).any()
                tested = (after.High >= z["bot"]).any()
                dist = max(z["bot"] - price, 0)
            if not broken:
                found.append((dist, z, tested))
        if found:
            _, z, tested = min(found, key=lambda x: x[0])
            out.append(f"{kind} {z['bot']:.2f}-{z['top']:.2f} "
                       f"({'tested' if tested else 'untested'})")
        else:
            out.append(f"{kind}: none found")
    return "; ".join(out)


def sweep_text(df, label):
    """Did the last candle poke beyond a recent swing level and close back inside?"""
    hi, lo = swings(df.iloc[:-1].tail(60))
    bar = df.iloc[-1]
    prev_close = df.Close.iloc[-2]
    out = []
    for _, h in hi[-5:]:
        if prev_close < h < bar.High:
            out.append(f"{'swept' if bar.Close < h else 'closed above'} high {h:.2f}")
    for _, l in lo[-5:]:
        if bar.Low < l < prev_close:
            out.append(f"{'swept' if bar.Close > l else 'closed below'} low {l:.2f}")
    return f"{label}: " + (", ".join(dict.fromkeys(out)) if out else "no sweep or break on last candle")


def fvg_text(df):
    """Most recent unfilled three-candle gap."""
    for i in range(len(df) - 1, max(len(df) - 60, 2), -1):
        a, c, after = df.iloc[i - 2], df.iloc[i], df.iloc[i + 1:]
        if c.Low > a.High and not (after.Low <= a.High).any():
            return f"unfilled bullish gap {a.High:.2f}-{c.Low:.2f}"
        if c.High < a.Low and not (after.High >= a.Low).any():
            return f"unfilled bearish gap {c.High:.2f}-{a.Low:.2f}"
    return "no unfilled gap in recent candles"


def data_problems(sym, m15, h1, d1, now):
    """Reasons not to trust this stock's data."""
    out = []
    if sym in CORPORATE_ACTIONS:
        date, what = CORPORATE_ACTIONS[sym]
        if -30 <= (now.normalize() - pd.Timestamp(date)).days <= 30:
            out.append(f"{what} around {date}: price scales may be mixed")
    if (d1.Close.pct_change().tail(250).abs() > 0.25).any():
        out.append("a daily move over 25% (possible bonus/split error)")
    daily = d1.Close.groupby(d1.index.date).last()
    for name, df in (("15m", m15), ("1H", h1)):
        intra = df.Close.groupby(df.index.date).last()
        gap = (intra / daily.reindex(intra.index) - 1).abs().dropna()
        if (gap > 0.05).any():
            out.append(f"{name} and daily prices disagree by over 5%")
    if now - m15.index[-1] > pd.Timedelta("5D"):
        out.append("15m data is more than 5 days old")
    return out


def key_levels(d1, price):
    """Nearest daily swing levels at least half a daily range (ATR) away."""
    gap = 0.5 * b.atr(d1).iloc[-1]
    highs, lows = swings(d1.tail(250))
    res = min((h for _, h in highs if h >= price + gap), default=None)
    sup = max((l for _, l in lows if l <= price - gap), default=None)
    return res, sup


def live_zones(zones, df, kind):
    out = []
    for z in zones:
        if z["kind"] != kind or z["top"] <= z["bot"]:
            continue
        after = df[df.index >= z["made"]].Close
        broken = (after < z["bot"]).any() if kind == "demand" else (after > z["top"]).any()
        if not broken:
            out.append(z)
    return out


def plan(side, m15, h1, d1, zh, zd, res, sup):
    """Conditional plan for side +1/-1: (state, text, reward_risk)."""
    prior = m15.iloc[-b.SR_LOOKBACK:]
    price = m15.Close.iloc[-1]
    entry = prior.High.max() if side == 1 else prior.Low.min()
    own, opp = ("demand", "supply") if side == 1 else ("supply", "demand")
    stop = prior.Low.min() if side == 1 else prior.High.max()
    # widen the stop to the edge of a zone sitting within 1% of price
    for z in live_zones(zh, h1, own):
        edge = z["bot"] if side == 1 else z["top"]
        if 0 <= (stop - edge) * side <= 0.01 * price:
            stop = edge
    stop *= 1 - 0.001 * side

    zones = live_zones(zh, h1, opp) + live_zones(zd, d1, opp)
    for z in zones:
        if z["bot"] <= entry <= z["top"]:
            return "BLOCKED", (f"entry {entry:.2f} is inside {opp} "
                               f"{z['bot']:.2f}-{z['top']:.2f}"), 0
    ahead = [z["bot"] if side == 1 else z["top"] for z in zones]
    swing = res if side == 1 else sup
    if swing:
        ahead.append(swing)
    ahead = [x for x in ahead if (x - entry) * side > 0]
    if not ahead:
        return "NO TARGET", f"no opposing level found beyond {entry:.2f}; mark it yourself", 0
    target = min(ahead) if side == 1 else max(ahead)
    dist = abs(entry - stop)
    qty = int(b.CAPITAL * b.LEVERAGE // entry)
    while qty > 0 and qty * dist + b.charges(entry, qty) > b.MAX_RISK:
        qty -= 1
    base = f"entry {entry:.2f}, stop {stop:.2f}, first obstacle {target:.2f}"
    if qty == 0:
        return "TOO BIG", base + f": not even 1 share fits Rs {b.MAX_RISK} risk", 0
    cost = b.charges(entry, qty)
    gain, loss = qty * abs(target - entry) - cost, qty * dist + cost
    rr = gain / loss
    text = (base + f", qty {qty}, loss Rs {loss:.1f}, profit Rs {gain:.1f}, "
            f"reward:risk {rr:.2f}, charges Rs {cost:.1f}")
    if rr < b.MIN_RR:
        return "BLOCKED" if abs(target - entry) < 2 * dist else "FAILS RISK", text, rr
    return "PASSES", text, rr


def analyse(sym, m15, h1, d1, now):
    price = m15.Close.iloc[-1]
    problems = data_problems(sym, m15, h1, d1, now)
    if problems:
        return (-1, 0), (f"## {sym}   close {price:.2f}\nStatus : DATA UNRELIABLE, not ranked. "
                         + "; ".join(problems) + ". Check your own chart.")
    ema = m15.Close.ewm(span=b.EMA_LEN, adjust=False).mean().iloc[-1]
    vol = m15.Volume.iloc[-1] / max(m15.Volume.iloc[-b.VOL_LEN - 1:-1].mean(), 1)
    w1 = d1.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                   "Close": "last", "Volume": "sum"}).dropna()
    tw, td, th, tm = (b.trend(x) for x in (w1.tail(80), d1.tail(90), h1.tail(80), m15.tail(80)))
    res, sup = key_levels(d1, price)
    zh = b.find_zones(h1, b.H1)
    zd = b.find_zones(d1, pd.Timedelta("1D"))
    signal = b.run_symbol(sym, m15, h1, d1, scan_only=True)

    side = td if td and th != -td else 0
    align = sum(w for t, w in ((tw, 1), (td, 3), (th, 2), (tm, 1)) if side and t == side)
    if side:
        state, ptext, rr = plan(side, m15, h1, d1, zh, zd, res, sup)
        ema_ok = (price - ema) * side > 0
        score = align + int(ema_ok)
        name = "LONG" if side == 1 else "SHORT"
        status = {"PASSES": f"WATCH {name}: room and risk pass, wait for trigger",
                  "BLOCKED": f"{name} BLOCKED by a nearby level or zone",
                  "FAILS RISK": f"{name} fails your reward:risk after charges",
                  "TOO BIG": f"{name} stop too wide for your risk",
                  "NO TARGET": f"{name}: target needs manual marking"}[state]
        group = {"PASSES": 3, "NO TARGET": 2}.get(state, 1)
        if tw == -side:
            status += " (against weekly trend)"
    else:
        score, rr, group, status = 0, 0, 0, "NO SETUP: 1D unclear or 1H opposes it"
        ptext = "none"
    if signal:
        s = signal[0]
        status = f"{s['side']} TRIGGER on last candle (strategy rules)"
        ptext = f"entry {s['entry']}, stop {s['stop']}, target {s['target']}, qty {s['qty']}"
        group = 4

    prior = m15.iloc[-b.SR_LOOKBACK:]
    lines = [
        f"## {sym}   close {price:.2f}   (data up to {m15.index[-1] + b.M15:%d %b %H:%M})",
        f"Status : {status}",
        f"Rank   : trend alignment {align}/7 (1W=1, 1D=3, 1H=2, 15m=1)",
        f"Plan   : {ptext}",
        f"Trend  : 1W {word(tw)} | 1D {word(td)} | 1H {word(th)} | 15m {word(tm)}",
        f"1D zone: {zone_text(zd, d1, price)}",
        f"1H zone: {zone_text(zh, h1, price)}",
        f"Levels : daily resistance {f'{res:.2f}' if res else 'none found'}, "
        f"support {f'{sup:.2f}' if sup else 'none found'}",
        f"15m    : EMA20 {ema:.2f}, price {'above' if price > ema else 'below'}; "
        f"volume {vol:.1f}x average; break levels {prior.High.max():.2f} / {prior.Low.min():.2f}",
        f"Liquid.: {sweep_text(d1, '1D')} | {sweep_text(m15, '15m')}",
        f"FVG 15m: {fvg_text(m15)}",
    ]
    return (group, score), "\n".join(lines)


def main(path):
    symbols, skipped = read_watchlist(path)
    print(f"{len(symbols)} stocks to scan")
    results, failed = [], []
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    for sym in symbols:
        try:
            m15 = b.fetch(sym, "15m", "60d")
            h1 = b.fetch(sym, "60m", "180d")
            d1 = b.fetch(sym, "1d", "3y")
            if min(len(m15), len(h1), len(d1)) < 50:
                failed.append(sym + " (not enough data)")
                continue
            m15 = m15[m15.index + b.M15 <= now]
            h1 = h1[h1.index + b.H1 <= now]
            results.append((sym, *analyse(sym, m15, h1, d1, now)))
        except Exception as e:
            failed.append(f"{sym} ({e})")
    results.sort(key=lambda r: r[1], reverse=True)
    text = (f"Watchlist report, {now:%d %b %Y %H:%M} IST. Verify levels on your chart.\n"
            f"Capital Rs {b.CAPITAL}, margin {b.LEVERAGE}x, max risk Rs {b.MAX_RISK}, "
            f"brokerage Rs {b.BROKERAGE_PER_ORDER}/order, other costs "
            f"{b.OTHER_CHARGES_PCT * 100:.3f}%\n\nRANKING\n")
    for n, (sym, _, block) in enumerate(results, 1):
        text += f"{n}. {sym}: {block.split('Status : ')[1].splitlines()[0]}\n"
    text += "\n" + "\n\n".join(r[2] for r in results)
    if skipped:
        text += "\n\nSkipped (not NSE/BSE stocks): " + ", ".join(skipped)
    if failed:
        text += "\n\nFailed: " + ", ".join(failed)
    print(text)
    open("watchlist_report.txt", "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="?", default="watchlist.txt")
    p.add_argument("--brokerage", type=float, default=b.BROKERAGE_PER_ORDER,
                   help="rupees per order")
    p.add_argument("--other-pct", type=float, default=b.OTHER_CHARGES_PCT * 100,
                   help="taxes and slippage as percent of position, round trip")
    p.add_argument("--capital", type=float, default=b.CAPITAL)
    p.add_argument("--risk", type=float, default=b.MAX_RISK)
    p.add_argument("--leverage", type=float, default=b.LEVERAGE)
    o = p.parse_args()
    b.BROKERAGE_PER_ORDER, b.OTHER_CHARGES_PCT = o.brokerage, o.other_pct / 100
    b.CAPITAL, b.MAX_RISK, b.LEVERAGE = o.capital, o.risk, o.leverage
    main(o.file)
