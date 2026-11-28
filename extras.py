"""Journal, AI analysis and backtest tabs for app.py."""
import base64
import numpy as np
import pandas as pd
import requests
import streamlit as st
import trading_bot as b

COLS = ["date", "stock", "side", "tags", "entry", "stop", "target", "qty",
        "exit", "charges", "notes"]
NUMS = ["entry", "stop", "target", "qty", "exit", "charges"]


def clean(df):
    df = df.reindex(columns=COLS).copy()
    for c in NUMS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(float)
    for c in set(COLS) - set(NUMS):
        df[c] = df[c].fillna("").astype(str)
    return df.reset_index(drop=True)


def results(df):
    """Closed trades only (exit above 0), with net profit and R."""
    d = df[(df.exit > 0) & (df.entry > 0) & (df.qty > 0)
           & df.side.isin(["LONG", "SHORT"])].copy()
    sign = np.where(d.side == "LONG", 1, -1)
    d["pnl"] = (d.exit - d.entry) * sign * d.qty - d.charges
    risk = (d.entry - d.stop).abs() * d.qty + d.charges
    d["R"] = d.pnl / risk.where((d.stop > 0) & (risk > 0))
    return d.sort_values("date", kind="stable")


def summary(d, column="pnl"):
    equity = np.r_[0, d[column].cumsum()]
    cols = st.columns(2)
    cols[0].metric("Closed trades", len(d))
    cols[1].metric("Win rate", f"{(d[column] > 0).mean():.0%}")
    cols[0].metric("Net after charges", f"₹{d[column].sum():,.2f}")
    cols[1].metric("Average R", "n/a" if d.R.isna().all() else f"{d.R.mean():.2f}")
    cols[0].metric("Max drawdown", f"₹{(np.maximum.accumulate(equity) - equity).max():,.2f}")
    st.line_chart(pd.DataFrame({"Net ₹": equity}))
    if len(d) < 30:
        st.caption("Fewer than 30 trades is too few to judge a strategy.")


def journal_tab():
    st.warning("This app does not store your journal. Download it after every change, "
               "and restore the file next time.")
    state = st.session_state
    state.setdefault("journal", clean(pd.DataFrame()))
    state.setdefault("version", 0)
    up = st.file_uploader("Restore journal (CSV)", type="csv")
    if up is not None and st.button("Load this file (replaces the table)"):
        try:
            loaded = pd.read_csv(up)
            if not {"stock", "entry", "qty"} <= set(loaded.columns):
                raise ValueError("this is not a journal file")
            state.journal = state.latest = clean(loaded)
            state.version += 1
        except Exception as e:
            st.error(f"Could not load: {e}")

    with st.form("add", clear_on_submit=True):
        st.write("**Add a trade** (leave exit at 0 while it is open)")
        c1, c2 = st.columns(2)
        date = c1.date_input("Date", pd.Timestamp.now(tz="Asia/Kolkata").date())
        stock = c2.text_input("Stock")
        side = c1.selectbox("Side", ["LONG", "SHORT"])
        qty = c2.number_input("Quantity", 0, step=1)
        entry = c1.number_input("Entry", 0.0, format="%.2f")
        stop = c2.number_input("Stop", 0.0, format="%.2f")
        target = c1.number_input("Target", 0.0, format="%.2f")
        exit_ = c2.number_input("Exit", 0.0, format="%.2f")
        charge = st.number_input("Charges ₹ (0 = use estimate from settings)", 0.0)
        tags = st.text_input("Tags (zone, sweep, FVG, paper or real)")
        notes = st.text_input("Notes")
        if st.form_submit_button("Add trade"):
            if not (stock.strip() and entry > 0 and stop > 0 and qty > 0):
                st.error("Enter stock, entry, stop and quantity.")
            else:
                row = [str(date), stock.strip().upper(), side, tags, entry, stop, target,
                       qty, exit_, charge or round(b.charges(entry, qty), 2), notes]
                # start from the latest table so that cell edits are kept
                state.journal = state.latest = clean(pd.concat(
                    [state.get("latest", state.journal),
                     pd.DataFrame([row], columns=COLS)], ignore_index=True))
                state.version += 1

    st.write("**Your trades** (tap a cell to edit, for example to fill in the exit)")
    # the editor keeps its edits on top of a fixed base until the base is replaced
    edited = clean(st.data_editor(state.journal, num_rows="dynamic", hide_index=True,
                                  key=f"editor{state.version}"))
    state.latest = edited
    st.download_button("Download journal", edited.to_csv(index=False),
                       "trade_journal.csv", "text/csv", width="stretch")
    done = results(edited)
    if len(done):
        summary(done)
    else:
        st.info("Results appear after your first closed trade.")


RULES = """Check these rules: trend on 1W/1D/1H/15m; demand and supply zones; support and
resistance; liquidity sweep versus breakout; FVG (optional); 15m close beyond a level on the
correct side of EMA 20 with volume at least 1.5x; stop beyond zone or sweep; reward:risk at
least 2 after charges; no new intraday entry after 2:30 PM."""


def ai_tab(res):
    st.caption("Uses your own Gemini API key. On the free tier, Google may use what you "
               "send to improve its products.")
    key = st.text_input("Gemini API key (kept only for this session)", type="password")
    model = st.text_input("Model", "gemini-3.5-flash")
    if not res or not res["rows"]:
        st.info("Run a scan first.")
        return
    by_name = {r["sym"].split(".")[0]: r for r in res["rows"]}
    name = st.selectbox("Stock to analyse", list(by_name), key="aistock")
    images = st.file_uploader("Chart screenshots of this stock (optional, up to 4)",
                              type=["png", "jpg", "jpeg"], accept_multiple_files=True)
    if not st.button("Analyse with AI", width="stretch", disabled=not key):
        return
    r = by_name[name]
    report = "\n".join(f"{k}: {v}" for k, v in r["info"].items())
    prompt = (f"Analyse the Indian stock {name} against a trader's rules.\n{RULES}\n"
              f"Capital Rs {b.CAPITAL}, max risk Rs {b.MAX_RISK} including charges.\n"
              f"Rule-based scanner output (Yahoo data up to {r['asof']}, price "
              f"{r['price']:.2f}):\n{report}\n"
              "Use only this data and any screenshots; never invent levels. Point out "
              "mismatches. Reply briefly with verdict (LONG, SHORT, WAIT or NO TRADE), "
              "evidence per rule, plan, and the case against.")
    parts = [{"text": prompt}]
    for f in (images or [])[:4]:
        parts.append({"inline_data": {"mime_type": f.type,
                                      "data": base64.b64encode(f.getvalue()).decode()}})
    try:
        with st.spinner("Analysing..."):
            res_ = requests.post(
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model.strip()}:generateContent",
                headers={"x-goog-api-key": key.strip()},
                json={"contents": [{"parts": parts}]}, timeout=120)
        data = res_.json()
        if res_.status_code == 429:
            st.error("Free limit reached. Wait and try again.")
        elif not res_.ok:
            st.error(f"AI error {res_.status_code}: {data.get('error', {}).get('message')}")
        else:
            text = "".join(p.get("text", "") for p in
                           data["candidates"][0]["content"]["parts"])
            st.markdown(text or "No answer came back.")
            st.caption("AI can be wrong. Verify every level on your chart.")
    except Exception as e:
        st.error(f"Could not get an answer: {type(e).__name__}")


def backtest_tab(load, symbols):
    st.write("Tests the strategy rules on about the last 60 days of 15m data. It uses "
             "simpler rules than the chart analysis, and past results do not predict future ones.")
    names = {s.split(".")[0]: s for s in symbols}
    chosen = st.multiselect("Stocks (a few at a time is faster)", list(names),
                            default=list(names)[:3])
    if st.button("Run backtest", width="stretch", disabled=not chosen):
        trades, notes = [], []
        now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
        with st.spinner("Testing..."):
            for n in chosen:
                try:
                    m15, h1, d1 = load(names[n])
                    m15 = m15[m15.index + b.M15 <= now]
                    h1 = h1[h1.index + b.H1 <= now]
                    if (d1.Close.pct_change().tail(120).abs() > 0.25).any():
                        notes.append(f"{n}: skipped, possible bonus/split data error")
                        continue
                    trades += b.run_symbol(n, m15, h1, d1)
                except Exception as e:
                    notes.append(f"{n}: {e}")
        st.session_state.backtest = (b.daily_limit(trades), notes)
    if "backtest" not in st.session_state:
        return
    trades, notes = st.session_state.backtest
    for n in notes:
        st.warning(n)
    if not trades:
        st.info("No trades matched every rule in this period.")
        return
    d = pd.DataFrame(trades).sort_values("exit_time")
    summary(d)
    show = d[["symbol", "entry_time", "side", "entry", "stop", "target", "qty",
              "exit", "pnl", "R"]]
    st.dataframe(show, hide_index=True)
    st.download_button("Download trades", show.to_csv(index=False), "backtest.csv", "text/csv")
