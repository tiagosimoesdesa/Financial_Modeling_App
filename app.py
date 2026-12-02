"""Streamlit entry point for the Group BK portfolio simulator."""

import logging
from datetime import timedelta

import altair as alt
import streamlit as st

from backtest import (
    BALANCED,
    BASELINE,
    EQUAL_WEIGHT,
    SMA_WINDOWS,
    STRATEGY,
    evaluate,
)
from market_data import fetch_market_data
PORTFOLIOS = [STRATEGY, EQUAL_WEIGHT, BALANCED]
COLORS = ["#2DD4BF", "#AEBDE1", "#F3B85A"]

st.set_page_config(page_title="Group BK | Portfolio Simulator", layout="wide")


@st.cache_data(ttl=timedelta(days=1), show_spinner=False)
def load_market_data():
    return fetch_market_data()


def scenario_label(windows):
    short, long = windows
    suffix = " · notebook baseline" if windows == BASELINE else ""
    return f"{short} / {long}{suffix}"


def plot_history(values, drawdown=False):
    wide = values.rename_axis("Date").reset_index()
    date = alt.X("Date:T", title=None, axis=alt.Axis(format="%Y"))
    number_format = ".1%" if drawdown else "$.2f"
    y = alt.Y("Value:Q", title=None, axis=alt.Axis(format=number_format),
              scale=alt.Scale(zero=drawdown))
    palette = alt.Scale(domain=PORTFOLIOS, range=COLORS)
    line = alt.Chart(wide).transform_fold(
        PORTFOLIOS, as_=["Portfolio", "Value"],
    ).mark_line().encode(
        x=date,
        y=y,
        color=alt.Color("Portfolio:N", scale=palette, legend=None),
        strokeDash=alt.StrokeDash(
            "Portfolio:N",
            scale=alt.Scale(domain=PORTFOLIOS, range=[[1, 0], [7, 3], [2, 3]]),
            legend=None,
        ),
        strokeWidth=alt.condition(
            alt.datum.Portfolio == STRATEGY, alt.value(2.7), alt.value(1.6),
        ),
    )
    hover = alt.selection_point(nearest=True, on="pointerover", fields=["Date"],
                                empty=False, clear="pointerout")
    rule = alt.Chart(wide).mark_rule(color="#AEBDE1").encode(
        x=date,
        opacity=alt.condition(hover, alt.value(0.55), alt.value(0)),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y")] + [
            alt.Tooltip(f"{name}:Q", format=number_format) for name in PORTFOLIOS
        ],
    ).add_params(hover)
    points = line.mark_circle(size=65).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
    )
    return (line + points + rule).properties(height=330).configure_view(stroke=None)


def format_metrics(table, formats):
    return table.style.format(formats, na_rep="—")


intro, controls = st.columns([3, 2], gap="large", vertical_alignment="center")
with intro:
    st.title("Group BK Portfolio Simulator")
    st.write("Compare a trend-following portfolio of global stocks, U.S. bonds and gold with two benchmarks.")
    st.caption("31 Dec 2009 to 31 Dec 2025 · USD · Net of modeled trading costs")

with controls:
    with st.container(border=True):
        windows = st.selectbox(
            "Moving-average windows (trading days)", SMA_WINDOWS,
            index=SMA_WINDOWS.index(BASELINE), format_func=scenario_label,
        )
        st.caption("Choose a pair to update the backtest. Both benchmarks use fixed allocations.")

try:
    with st.spinner("Loading historical market data…"):
        prices, cash = load_market_data()
        results = evaluate(prices, cash, windows)
except Exception:
    logging.getLogger(__name__).exception("Backtest unavailable")
    st.error("The backtest could not load the complete price and Treasury yield history.")
    if st.button("Retry data download"):
        load_market_data.clear()
        st.rerun()
    st.stop()

strategy = results.performance.loc[STRATEGY]
primary = results.performance.loc[EQUAL_WEIGHT]
cagr, volatility, drawdown = st.columns(3)
for column, metric in zip((cagr, volatility, drawdown), ("CAGR", "Annualized volatility", "Maximum drawdown")):
    gap = (strategy[metric] - primary[metric]) * 100
    column.metric(metric, f"{strategy[metric]:.2%}", f"{gap:+.2f} pp vs. equal-weight",
                  delta_color="inverse" if metric == "Annualized volatility" else "normal",
                  border=True)

st.markdown(
    "**Chart series**　"
    ":green[━] Group BK strategy　"
    ":blue[┅] Equal-weight (⅓ VT / ⅓ BND / ⅓ GLD)　"
    ":orange[┈] 60/40 (60% VT / 40% BND)"
)
growth_tab, drawdown_tab = st.tabs(["Growth of $1", "Drawdown"])
with growth_tab:
    st.altair_chart(plot_history(results.wealth), width="stretch")
with drawdown_tab:
    st.altair_chart(plot_history(results.drawdown, drawdown=True), width="stretch")

st.subheader("Performance comparison")
percentages = [
    "Annualized average return", "CAGR", "Annualized volatility",
    "Maximum drawdown", "Average cash weight",
]
number_formats = {key: "{:.2%}" for key in percentages}
number_formats.update({"Ending value of $1": "${:.2f}", "Sharpe ratio": "{:.2f}"})
st.dataframe(format_metrics(results.performance, number_formats), width="stretch")
with st.expander("Benchmark-relative metrics"):
    st.dataframe(format_metrics(results.relative, {
        "Annualized alpha": "{:.2%}", "Beta": "{:.2f}", "Information ratio": "{:.2f}",
    }), width="stretch")
    st.caption("Alpha and beta use a regression of daily excess returns against each benchmark. "
               "Information ratio is annualized active return divided by annualized tracking error.")

with st.expander("Backtest methodology"):
    st.markdown(
        "- The portfolio uses VT for global equities, BND for U.S. aggregate bonds and GLD for gold. "
        "Any unallocated weight goes to cash.\n"
        "- Daily adjusted ETF closes come from Yahoo Finance. A session is included when all three ETFs have prices. "
        "The 2009 data warms up the moving averages.\n"
        "- On the last common trading day of each month, the strategy uses the previous close’s signal. "
        "An ETF receives a one-third target weight when its short moving average exceeds its long average. "
        "The new weights earn returns from the next session and drift between trades.\n"
        "- All portfolios pay 10 basis points on ETF purchases and sales at each rebalance. "
        "Initial allocation and the final close carry no fees.\n"
        "- Cash earns the latest available FRED DGS3MO yield as of the previous trading session, divided by 252 "
        "after conversion from percent to decimal.\n"
        "- CAGR uses elapsed calendar years. Average return, sample volatility and the Sharpe ratio "
        "use 252 trading days per year. Drawdown measures the decline from the running peak."
    )
