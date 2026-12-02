"""Daily Group BK backtest using the notebook's execution and cost conventions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

TICKERS = ["VT", "BND", "GLD"]
DATA_START = "2009-01-01"
DATA_END = "2026-01-01"
INCEPTION_SESSION = pd.Timestamp("2009-12-31")
FINAL_SESSION = pd.Timestamp("2025-12-31")
TRADING_DAYS = 252
TRANSACTION_COST = 0.001
BASELINE = (50, 200)
SMA_WINDOWS = [(20, 100), (50, 150), BASELINE, (100, 200)]
STRATEGY = "Group BK strategy"
EQUAL_WEIGHT = "Equal-weight benchmark"
BALANCED = "60/40 benchmark"
BENCHMARKS = {
    EQUAL_WEIGHT: [1 / 3, 1 / 3, 1 / 3, 0.0],
    BALANCED: [0.60, 0.40, 0.00, 0.0],
}


@dataclass
class Backtest:
    wealth: pd.DataFrame
    drawdown: pd.DataFrame
    performance: pd.DataFrame
    relative: pd.DataFrame


def prepare_market_data(adjusted_closes, treasury_yields):
    """Keep common sessions and align yields before shifting them one session."""
    prices = adjusted_closes.loc[:, TICKERS].dropna().sort_index()
    prices = prices.loc[DATA_START:FINAL_SESSION]
    if prices.empty or prices.index[-1] != FINAL_SESSION:
        raise ValueError("Adjusted prices do not cover the full notebook period.")
    if not prices.index.is_unique or (~np.isfinite(prices) | (prices <= 0)).any().any():
        raise ValueError("Adjusted prices contain invalid observations.")

    yields = pd.to_numeric(treasury_yields, errors="coerce").dropna().sort_index()
    cash = yields.reindex(prices.index, method="ffill").shift(1) / (100 * TRADING_DAYS)
    return prices, cash


def _simulate(returns, rebalance, targets):
    weights = targets[0].copy()
    net = np.empty(len(returns) - 1)
    end_weights = np.empty((len(net), len(weights)))
    for i in range(1, len(returns)):
        daily_returns = returns[i]
        gross = weights @ daily_returns
        if not np.isfinite(gross) or 1 + gross <= 0:
            raise ValueError("Market data produced an invalid portfolio return.")
        drifted = weights * (1 + daily_returns) / (1 + gross)
        weights = drifted
        net[i - 1] = gross
        if rebalance[i]:
            weights = targets[i]
            traded_fraction = np.abs(weights[:-1] - drifted[:-1]).sum()
            net[i - 1] = (1 + gross) * (1 - TRANSACTION_COST * traded_fraction) - 1
        end_weights[i - 1] = weights
    return net, end_weights


def evaluate(prices, cash, windows=BASELINE):
    """Evaluate an SMA pair and both benchmarks on the same historical sessions."""
    if windows not in SMA_WINDOWS:
        raise ValueError("Choose a moving-average pair from the notebook.")
    short, long = windows
    short_mean, long_mean = prices.rolling(short).mean(), prices.rolling(long).mean()
    if INCEPTION_SESSION not in prices.index:
        raise ValueError("Missing 31 December 2009 inception prices.")
    dates = prices.loc[INCEPTION_SESSION:FINAL_SESSION].index
    if dates[-1] != FINAL_SESSION:
        raise ValueError("Adjusted prices do not cover the full notebook period.")
    months = dates.to_period("M")
    missing_months = pd.period_range(INCEPTION_SESSION, FINAL_SESSION, freq="M").difference(months)
    if len(missing_months):
        raise ValueError(f"No common price sessions in {missing_months[0]}.")
    if not long_mean.shift(1).loc[INCEPTION_SESSION].notna().all():
        raise ValueError("Insufficient price history to initialize the trend rule.")

    asset_returns = prices.div(prices.shift(1)).sub(1).loc[dates]
    cash = cash.reindex(dates)
    if not np.isfinite(cash).all():
        raise ValueError("Treasury yields are missing during the evaluation window.")
    returns = asset_returns.assign(Cash=cash).to_numpy()
    risky = (short_mean > long_mean).shift(1).loc[dates].to_numpy(dtype=float) / 3
    targets = {STRATEGY: np.column_stack((risky, 1 - risky.sum(axis=1)))}
    targets.update({
        name: np.broadcast_to(weights, returns.shape)
        for name, weights in BENCHMARKS.items()
    })
    rebalance = np.r_[months[:-1] != months[1:], False]
    runs = {name: _simulate(returns, rebalance, target) for name, target in targets.items()}
    net = pd.DataFrame({name: result[0] for name, result in runs.items()}, index=dates[1:])
    wealth = pd.concat([pd.DataFrame(1.0, index=dates[:1], columns=net.columns),
                        (1 + net).cumprod()])
    drawdown = wealth.div(wealth.cummax()).sub(1)
    years = (dates[-1] - dates[0]).days / 365.25
    excess = net.sub(cash.loc[net.index], axis=0)
    performance = pd.DataFrame({
        "Annualized average return": net.mean() * TRADING_DAYS,
        "CAGR": wealth.iloc[-1] ** (1 / years) - 1,
        "Annualized volatility": net.std() * np.sqrt(TRADING_DAYS),
        "Sharpe ratio": excess.mean().div(excess.std().replace(0, np.nan)) * np.sqrt(TRADING_DAYS),
        "Maximum drawdown": drawdown.min(),
        "Ending value of $1": wealth.iloc[-1],
        "Average cash weight": pd.Series({
            name: weights[:, -1].mean() for name, (_, weights) in runs.items()
        }),
    })
    relative = {}
    for name in BENCHMARKS:
        benchmark = excess[name]
        strategy = excess[STRATEGY]
        beta = strategy.cov(benchmark) / benchmark.var() if benchmark.var() > 0 else np.nan
        alpha = (strategy.mean() - beta * benchmark.mean()) * TRADING_DAYS
        active = net[STRATEGY] - net[name]
        tracking_error = active.std() * np.sqrt(TRADING_DAYS)
        relative[name] = {
            "Annualized alpha": alpha,
            "Beta": beta,
            "Information ratio": active.mean() * TRADING_DAYS / tracking_error
            if tracking_error > 0 else np.nan,
        }
    return Backtest(wealth, drawdown, performance, pd.DataFrame.from_dict(relative, orient="index"))
