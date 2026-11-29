"""Draws a trade on the 5-minute chart with every step of its strategy marked."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from strategy_lab import flip

M5 = pd.Timedelta("5min")
WORDS = {1: dict(low="low", high="high", below="below", above="above", up="up",
                 demand="demand", supply="supply"),
         -1: dict(low="high", high="low", below="above", above="below", up="down",
                  demand="supply", supply="demand")}
COLORS = ["#7b3fbf", "#0b7a75", "#b0306a", "#8a5a00", "#2f55a4", "#5a6b00", "#a33a00"]


def steps(c):
    """Numbered explanation lines, in the same order as the chart markers."""
    return [m["text"].format(**WORDS[c["sign"]]) for m in c["marks"]]


REASONS = {"target": "Target hit", "stop": "Stop hit",
           "time": "Closed at the 15:10 square-off", "open": "Still open"}


def execution(c, r):
    """Plain-language account of how a filled trade played out."""
    t, sign = c["day"].index, c["sign"]
    buy, sell = ("Buy", "Sell") if sign == 1 else ("Sell (short)", "Buy back")
    kind = "limit" if c["kind"] == "limit" else "market"
    lines = [f"**Signal** {c['time']:%H:%M}: {kind} order, planned entry "
             f"{abs(c['entry']):.2f}.",
             f"**Entry:** {buy} {r['qty']} at {abs(r['fill']):.2f} in the "
             f"{t[r['fill_k']]:%H:%M} candle. Stop {abs(c['stop']):.2f}, target "
             f"{abs(r['goal']):.2f}.",
             f"**While open:** best move {max(r['best'], 0):+.2f}R, worst "
             f"{min(r['worst'], 0):+.2f}R (candle extremes, before charges)."]
    done = f"**Exit:** {REASONS[r['reason']]}. "
    if r["status"] == "closed":
        done += (f"{sell} at {abs(r['exit']):.2f} in the "
                 f"{t[r['exit_k']]:%H:%M} candle.")
    else:
        done += f"Latest price {abs(r['exit']):.2f}."
    low = c["day"].Low.iloc[r["exit_k"]]
    if r["reason"] == "target" and low > r["goal"]:
        done += (" This candle traded wholly beyond the target, so the exit is counted "
                 "at the target price, not at a better one.")
    if r["both"]:
        done += " Stop and target were both inside this candle, so the stop is counted."
    lines.append(done)
    if r["qty"]:
        move = r["rupees"] + r["cost"]
        lines.append(f"**Money:** price {'gain' if move >= 0 else 'loss'} ₹{abs(move):.1f}, "
                     f"charges ₹{r['cost']:.1f}, **net {'+' if r['rupees'] >= 0 else '−'}"
                     f"₹{abs(r['rupees']):.1f}** ({r['net']:+.2f}R).")
    else:
        lines.append("**Money:** no quantity fits your risk at this fill price.")
    return lines


def figure(c, goal, full=False, result=None):
    day, sign, k = c["day"], c["sign"], c["k"]
    n = len(day)
    x = list(day.index.strftime("%H:%M"))
    prices = flip(day) if sign == -1 else day
    shaped = [m for m in c["marks"] if m["kind"] != "note"]
    # candles shown: the whole day, or from just before the setup to 30 after the signal
    starts = [m["a"] for m in shaped if m["a"] > 0]
    if any(m["kind"] == "box" and m["a"] == 0 and m["b"] == 2 for m in shaped):
        starts.append(0)                          # opening range must stay visible
    first = 0 if full else max(0, min(starts + [k]) - 6)
    last = n - 1 if full else min(n - 1, k + 30)
    done = result if result and "fill_k" in result else None
    if done and not full:
        last = min(n - 1, max(k + 12, done["exit_k"] + 6))
    view = prices.iloc[first:last + 1]
    pad = float((view.High - view.Low).median()) * 1.4 or abs(c["entry"]) * 0.001

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2],
                        vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=x, open=prices.Open, high=prices.High, low=prices.Low,
                                 close=prices.Close, name="Price", whiskerwidth=0.3,
                                 increasing=dict(line=dict(color="#14946f", width=1),
                                                 fillcolor="#14946f"),
                                 decreasing=dict(line=dict(color="#e0433b", width=1),
                                                 fillcolor="#e0433b")), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=day.VWAP.abs(), name="VWAP",
                             line=dict(color="#e08a00", width=1.6)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=day.EMA.abs(), name="20 EMA",
                             line=dict(color="#1e9bd7", width=1.6)), 1, 1)

    if c["strategy"] == "REJ":                    # this strategy also filters on the 60 EMA
        fig.add_trace(go.Scatter(x=x, y=day.E60.abs(), name="60 EMA",
                                 line=dict(color="#555555", width=1.4)), 1, 1)
    bars = ["#b8bec6"] * n
    placed, levels = [], [abs(c["entry"]), abs(c["stop"]), abs(goal)]
    # reward and risk areas, drawn from the signal onwards
    end = max(last, min(n - 1, k + 12)) + 0.5
    start = min(k + 0.5, end - 1)
    stop_at = end
    if done:                                      # shade only while the trade was open
        start, stop_at = done["fill_k"] - 0.5, done["exit_k"] + 0.5
    for other, color in ((goal, "green"), (c["stop"], "red")):
        fig.add_shape(type="rect", x0=start, x1=stop_at, y0=abs(c["entry"]), y1=abs(other),
                      fillcolor=color, opacity=0.09, line_width=0, layer="below", row=1, col=1)
    for level, color, label in ((c["entry"], "#1565c0", "Entry"), (c["stop"], "#d32f2f", "Stop"),
                                (goal, "#2e7d32", "Target")):
        fig.add_shape(type="line", x0=start, x1=end, y0=abs(level), y1=abs(level),
                      line=dict(color=color, width=2, dash="dash"), row=1, col=1)
        fig.add_annotation(x=end, y=abs(level), text=f"{label} {abs(level):.2f}",
                           showarrow=False, xanchor="right", yanchor="bottom",
                           font=dict(color=color, size=11), row=1, col=1)
    fig.add_shape(type="line", x0=k + 0.5, x1=k + 0.5, y0=0, y1=1, yref="y domain",
                  line=dict(color="#666", width=1, dash="dot"), row=1, col=1)

    def badge(i, y, side, number, color):
        i = min(max(i, first + 1), last)         # keep the number fully on screen
        # move away from other numbers so they stay readable
        while any(abs(i - j) < 2.5 and abs(y - other) < pad for j, other in placed):
            y += side * pad
        placed.append((i, y))
        levels.append(abs(y))
        fig.add_trace(go.Scatter(
            x=[x[i]], y=[abs(y)], mode="markers+text", text=[str(number)],
            textfont=dict(color="white", size=11), showlegend=False,
            marker=dict(size=19, color=color, line=dict(color="white", width=1)),
            hovertext=steps(c)[number - 1], hoverinfo="text"), 1, 1)

    for number, m in enumerate(c["marks"], 1):
        color = COLORS[(number - 1) % len(COLORS)]
        if m["kind"] == "volume":
            for i in range(max(m["a"], 0), m["b"] + 1):
                bars[i] = "#8e5bd0" if m["split"] is not None and i < m["split"] else "#f08c00"
            i = min(max(m["b"], first), last)
            fig.add_annotation(x=x[i], y=1, yref="y2 domain", text=f"<b>{number}</b>",
                               showarrow=False, font=dict(color=color, size=13))
        elif m["kind"] == "point":
            badge(m["a"], m["y"] + m["side"] * pad, m["side"], number, color)
        elif m["kind"] in ("line", "box"):
            b = last if m["b"] is None else min(m["b"], n - 1)
            a = m["a"]
            if m["kind"] == "box":
                low, high = sorted((abs(m["y"]), abs(m["y2"])))
                fig.add_shape(type="rect", x0=a - 0.5, x1=b + 0.5, y0=low, y1=high,
                              fillcolor=color, opacity=0.18, layer="below",
                              line=dict(color=color, width=1), row=1, col=1)
                levels.extend((low, high))
                badge(a + 1, max(m["y"], m["y2"]), 1, number, color)
            else:
                fig.add_shape(type="line", x0=a - 0.5, x1=b + 0.5, y0=abs(m["y"]),
                              y1=abs(m["y"]), line=dict(color=color, width=2), row=1, col=1)
                levels.append(abs(m["y"]))
                badge(a + 1, m["y"], 1, number, color)
    fig.add_trace(go.Bar(x=x, y=day.Volume, marker_color=bars, name="Volume"), 2, 1)
    if done:
        a, z = done["fill_k"], done["exit_k"]
        won = pd.notna(done["rupees"]) and done["rupees"] > 0
        spots = [(a, abs(done["fill"]), "IN", "#111111", "triangle-right"),
                 (z, abs(done["exit"]), "OUT" if done["status"] == "closed" else "NOW",
                  "#14946f" if won else "#e0433b", "x")]
        fig.add_trace(go.Scatter(x=[x[a], x[z]], y=[spots[0][1], spots[1][1]], mode="lines",
                                 line=dict(color="#111111", width=1.5, dash="dot"),
                                 hoverinfo="skip"), 1, 1)
        above = 1 if spots[0][1] >= spots[1][1] else -1      # is IN the higher price?
        for (i, price, word, color, symbol), lift, lean in zip(spots, (above, -above), (-1, 1)):
            levels.append(price)
            fig.add_trace(go.Scatter(x=[x[i]], y=[price], mode="markers", hoverinfo="text",
                                     hovertext=f"{word} {price:.2f}",
                                     marker=dict(size=13, color=color, symbol=symbol,
                                                 line=dict(color="white", width=1))), 1, 1)
            # keep the label inside the chart near either edge
            share = (i - first) / max(end - first, 1)
            side = 48 if share < 0.25 else -48 if share > 0.75 else 48 * lean
            fig.add_annotation(x=x[i], y=price, text=f"<b>{word} {price:.2f}</b>", ax=side,
                               ay=-38 * lift, arrowcolor=color, arrowwidth=1.5,
                               bgcolor=color, font=dict(color="white", size=11), row=1, col=1)

    low = min([float(view.Low.abs().min()), float(view.High.abs().min())] + levels)
    high = max([float(view.Low.abs().max()), float(view.High.abs().max())] + levels)
    edge = (high - low) * (0.14 if done else 0.05)       # room for the IN and OUT labels
    fig.update_xaxes(type="category", range=[first - 0.5, end], nticks=5,
                     rangeslider_visible=False)
    fig.update_yaxes(side="right", fixedrange=True)
    fig.update_yaxes(range=[low - edge, high + edge], row=1, col=1)
    fig.update_yaxes(range=[0, float(day.Volume.iloc[first:last + 1].max()) * 1.15 or 1],
                     showticklabels=False, row=2, col=1)
    fig.update_layout(height=540, margin=dict(l=0, r=0, t=8, b=0), dragmode=False,
                      showlegend=False, bargap=0.25)
    return fig


def show(c, goal, key, result=None):
    view = st.radio("Chart view", ["Setup", "Full day"], horizontal=True, key="view_" + key)
    st.plotly_chart(figure(c, goal, view == "Full day", result), width="stretch",
                    config={"displayModeBar": False}, key="fig_" + key)
    extra = " Grey line: 60 EMA." if c["strategy"] == "REJ" else ""
    st.caption("Orange line: VWAP. Blue line: 20 EMA." + extra + " Dotted vertical line: "
               "signal; everything to its right happened afterwards. Bottom bars: volume.")
    st.write("**Setup: why the trade was taken**")
    st.markdown("\n".join(f"{i}. {text}" for i, text in enumerate(steps(c), 1)))
    if result and "fill_k" in result:
        st.write("**Execution: what happened**")
        st.markdown("\n".join(f"- {line}" for line in execution(c, result)))
