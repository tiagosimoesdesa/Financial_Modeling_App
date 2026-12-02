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
    TRANSACTION_COST,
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


def plot_series(values, unit, mark="line"):
    data = values.rename_axis("Date").reset_index()
    chart = alt.Chart(data).transform_fold(list(values.columns), as_=["Series", "Value"])
    chart = chart.mark_area() if mark == "area" else chart.mark_line()
    return chart.encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%Y")),
        y=alt.Y("Value:Q", title=None, axis=alt.Axis(format=unit)),
        color=alt.Color("Series:N", title=None, sort=list(values.columns)),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Series:N",
                 alt.Tooltip("Value:Q", format=unit)],
    ).properties(height=230)


def show_implementation(results):
    st.markdown("**End-of-day allocation**")
    st.altair_chart(plot_series(results.allocation, ".1%", mark="area"), width="stretch")
    st.markdown("**Two-way ETF turnover at each rebalance**")
    trades = results.turnover.rename_axis("Date").reset_index()
    chart = alt.Chart(trades).mark_bar(size=4).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%Y")),
        y=alt.Y("Traded fraction:Q", title=None, axis=alt.Axis(format="%")),
        color=alt.Color("Trade type:N", title=None),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Trade type:N",
                 alt.Tooltip("Traded fraction:Q", format=".2%")],
    ).properties(height=220)
    st.altair_chart(chart, width="stretch")
    formats = dict.fromkeys(results.implementation.columns, "{:.2%}")
    formats.update({"Rebalancing dates": "{:d}", "Signal-driven switches": "{:d}"})
    st.dataframe(format_metrics(results.implementation, formats), width="stretch")
    st.caption(f"All three portfolios pay {TRANSACTION_COST * 1e4:g} bp per dollar of ETF turnover. "
               "Cost drag is the difference between CAGR before and after costs.")
    st.dataframe(results.signal_activity, width="stretch")
    st.caption("An executed entry or exit is counted at a monthly rebalance. Daily crossovers count "
               "every change in an ETF’s daily signal.")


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
    "Maximum drawdown", "Average drawdown", "Average cash weight",
]
number_formats = {key: "{:.2%}" for key in percentages}
number_formats.update({
    "Ending value of $1": "${:.2f}", "Sharpe ratio": "{:.2f}", "Drawdown days per year": "{:.2f}",
})
st.dataframe(format_metrics(results.performance, number_formats), width="stretch")
st.caption(f"Average annualized 3-month Treasury yield over the sample {results.annual_risk_free_rate:.2%}.")
with st.expander("Benchmark-relative metrics"):
    relative_formats = dict.fromkeys(results.relative.columns, "{:.2f}")
    for metric in ("Annualized alpha", "Annualized active return", "Annualized tracking error"):
        relative_formats[metric] = "{:.2%}"
    st.dataframe(format_metrics(results.relative, relative_formats), width="stretch")
    st.caption("Alpha and beta use a regression of daily excess returns against each benchmark. "
               "Information ratio scales active return by tracking error. Appraisal ratio scales "
               "annualized alpha by annualized residual volatility.")

with st.expander("Allocation, turnover and trading costs"):
    show_implementation(results)

with st.expander("Rolling risk and performance"):
    st.caption("Each chart uses a trailing 252-session window.")
    for title, values, units in (
        ("Annualized volatility", results.rolling_volatility, ".1%"),
        ("Sharpe ratio", results.rolling_sharpe, ".2f"),
        ("Strategy beta vs. each benchmark", results.rolling_beta, ".2f"),
        ("Annualized active return vs. equal-weight", results.rolling_active, ".1%"),
    ):
        st.markdown(f"**{title}**")
        st.altair_chart(plot_series(values.dropna(how="all"), units), width="stretch")

with st.expander("Calendar-year returns"):
    annual = results.annual_returns.reset_index()
    chart = alt.Chart(annual).transform_fold(PORTFOLIOS, as_=["Portfolio", "Return"]).mark_bar().encode(
        x=alt.X("Year:O", title=None),
        xOffset=alt.XOffset("Portfolio:N", sort=PORTFOLIOS),
        y=alt.Y("Return:Q", title=None, axis=alt.Axis(format="%")),
        color=alt.Color("Portfolio:N", scale=alt.Scale(domain=PORTFOLIOS, range=COLORS)),
        tooltip=["Year:O", "Portfolio:N", alt.Tooltip("Return:Q", format=".2%")],
    ).properties(height=240)
    st.altair_chart(chart, width="stretch")
    st.dataframe(format_metrics(results.annual_returns, dict.fromkeys(PORTFOLIOS, "{:.2%}")),
                 width="stretch")

with st.expander("Sensitivity to SMA windows and trading costs"):
    formats = {"CAGR": "{:.2%}", "Sharpe ratio": "{:.2f}", "Maximum drawdown": "{:.2%}"}
    st.markdown(f"**Moving-average scenarios at {TRANSACTION_COST * 1e4:g} bp per trade**")
    st.dataframe(format_metrics(results.sma_sensitivity, formats), width="stretch")
    st.markdown("**Trading cost scenarios for the 50/200 baseline**")
    st.dataframe(format_metrics(results.cost_sensitivity, formats), width="stretch")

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
