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


def figure(c, goal, full=False):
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

    bars = ["#b8bec6"] * n
    placed, levels = [], [abs(c["entry"]), abs(c["stop"]), abs(goal)]
    # reward and risk areas, drawn from the signal onwards
    end = max(last, min(n - 1, k + 12)) + 0.5
    start = min(k + 0.5, end - 1)
    for other, color in ((goal, "green"), (c["stop"], "red")):
        fig.add_shape(type="rect", x0=start, x1=end, y0=abs(c["entry"]), y1=abs(other),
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

    low = min([float(view.Low.abs().min()), float(view.High.abs().min())] + levels)
    high = max([float(view.Low.abs().max()), float(view.High.abs().max())] + levels)
    edge = (high - low) * 0.05
    fig.update_xaxes(type="category", range=[first - 0.5, end], nticks=5,
                     rangeslider_visible=False)
    fig.update_yaxes(side="right", fixedrange=True)
    fig.update_yaxes(range=[low - edge, high + edge], row=1, col=1)
    fig.update_yaxes(range=[0, float(day.Volume.iloc[first:last + 1].max()) * 1.15 or 1],
                     showticklabels=False, row=2, col=1)
    fig.update_layout(height=540, margin=dict(l=0, r=0, t=8, b=0), dragmode=False,
                      showlegend=False, bargap=0.25)
    return fig


def show(c, goal, key):
    view = st.radio("Chart view", ["Setup", "Full day"], horizontal=True, key="view_" + key)
    st.plotly_chart(figure(c, goal, view == "Full day"), width="stretch",
                    config={"displayModeBar": False}, key="fig_" + key)
    st.caption("Orange line: VWAP. Blue line: 20 EMA. Dotted vertical line: signal; "
               "everything to its right happened afterwards. Bottom bars: volume.")
    st.markdown("\n".join(f"{i}. {text}" for i, text in enumerate(steps(c), 1)))
