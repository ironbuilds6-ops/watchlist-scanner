"""Scans watchlist.txt and sends Telegram alerts. Run by GitHub Actions. Places no orders."""
import os
import sys
import pandas as pd
import requests
import trading_bot as b
import watchlist as w

SENT_FILE = "sent.txt"
FRESH = pd.Timedelta("40min")     # ignore signals from older candles (Yahoo and GitHub delays)
SEND_WATCH = True                 # False = trigger alerts only


def send(text):
    token, chat = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat, "text": text[:4000]}, timeout=30)
    except requests.RequestException as e:
        # never print the exception text: it contains the token
        raise RuntimeError(f"Telegram connection failed ({type(e).__name__})") from None
    if not r.ok:
        raise RuntimeError(f"Telegram refused the message: {r.status_code} {r.text[:200]}")


def main(test=False):
    symbols, _ = w.read_watchlist("watchlist.txt")
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    sent = set(open(SENT_FILE).read().split("\n")) if os.path.exists(SENT_FILE) else set()
    scanned = alerts = 0
    for sym in symbols:
        try:
            m15 = b.fetch(sym, "15m", "60d")
            h1 = b.fetch(sym, "60m", "180d")
            d1 = b.fetch(sym, "1d", "3y")
            if min(len(m15), len(h1), len(d1)) < 50:
                continue
            m15 = m15[m15.index + b.M15 <= now]
            h1 = h1[h1.index + b.H1 <= now]
            (group, _), block = w.analyse(sym, m15, h1, d1, now)
            scanned += 1
            end = m15.index[-1] + b.M15
            if now - end > FRESH or end.strftime("%H:%M") > "14:30":
                continue
            if group == 4:
                key = f"T {sym} {end}"
            elif group == 3 and SEND_WATCH:
                key = f"W {sym} {end.date()} {block.splitlines()[1]}"
            else:
                continue
            if key in sent:
                continue
            keep = [l for l in block.splitlines()
                    if l.startswith(("## ", "Status", "Plan", "Trend"))]
            send("\n".join(keep).replace("## ", "") +
                 f"\nCandle closed {end:%H:%M}. Verify on your chart.")
            sent.add(key)
            with open(SENT_FILE, "a") as f:
                f.write(key + "\n")
            alerts += 1
        except RuntimeError:
            raise
        except Exception as e:
            print(sym, "error:", type(e).__name__, e)
    print(f"scanned {scanned}/{len(symbols)}, alerts sent {alerts}")
    if test:
        send(f"Test OK. Scanned {scanned} of {len(symbols)} stocks, {alerts} new alert(s).")


if __name__ == "__main__":
    main(test="--test" in sys.argv)
