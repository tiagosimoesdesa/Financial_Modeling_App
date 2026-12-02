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
COST_SCENARIOS = [0.0, TRANSACTION_COST, 0.0025, 0.005]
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
    allocation: pd.DataFrame
    turnover: pd.DataFrame
    implementation: pd.DataFrame
    signal_activity: pd.DataFrame
    rolling_volatility: pd.DataFrame
    rolling_sharpe: pd.DataFrame
    rolling_beta: pd.DataFrame
    rolling_active: pd.DataFrame
    annual_returns: pd.DataFrame
    sma_sensitivity: pd.DataFrame
    cost_sensitivity: pd.DataFrame
    annual_risk_free_rate: float


@dataclass
class Simulation:
    net: np.ndarray
    gross: np.ndarray
    weights: np.ndarray
    turnover: np.ndarray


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
    gross_returns = np.empty(len(returns) - 1)
    end_weights = np.empty((len(gross_returns), len(weights)))
    turnover = np.zeros(len(gross_returns))
    for i in range(1, len(returns)):
        daily_returns = returns[i]
        gross = weights @ daily_returns
        if not np.isfinite(gross) or 1 + gross <= 0:
            raise ValueError("Market data produced an invalid portfolio return.")
        drifted = weights * (1 + daily_returns) / (1 + gross)
        weights = drifted
        gross_returns[i - 1] = gross
        if rebalance[i]:
            weights = targets[i]
            turnover[i - 1] = np.abs(weights[:-1] - drifted[:-1]).sum()
        end_weights[i - 1] = weights
    return Simulation(_net_returns(gross_returns, turnover, TRANSACTION_COST),
                      gross_returns, end_weights, turnover)


def _net_returns(gross, turnover, cost):
    return np.where(turnover > 0, (1 + gross) * (1 - cost * turnover) - 1, gross)


def _signal(prices, windows):
    short, long = windows
    return prices.rolling(short).mean() > prices.rolling(long).mean()


def _strategy_targets(signal, dates):
    risky = signal.shift(1).loc[dates].to_numpy(dtype=float) / len(TICKERS)
    return np.column_stack((risky, 1 - risky.sum(axis=1)))


def _sensitivity_metrics(returns, cash, years):
    wealth = np.r_[1.0, (1 + returns).cumprod()]
    excess = returns - cash
    risk = excess.std(ddof=1)
    return {
        "CAGR": wealth[-1] ** (1 / years) - 1,
        "Sharpe ratio": np.sqrt(TRADING_DAYS) * excess.mean() / risk if risk > 0 else np.nan,
        "Maximum drawdown": (wealth / np.maximum.accumulate(wealth) - 1).min(),
    }


def _relative_metrics(net, excess):
    relative = {}
    strategy = excess[STRATEGY]
    for name in BENCHMARKS:
        benchmark = excess[name]
        variance = benchmark.var()
        beta = strategy.cov(benchmark) / variance if variance > 0 else np.nan
        alpha = strategy.mean() - beta * benchmark.mean()
        residuals = strategy - alpha - beta * benchmark
        observations = len(residuals)
        residual_risk = np.sqrt(residuals.pow(2).sum(min_count=1) / (observations - 2))
        alpha_error = np.nan
        if variance > 0:
            alpha_error = residual_risk * np.sqrt(
                1 / observations + benchmark.mean() ** 2 / ((observations - 1) * variance),
            )
        active = net[STRATEGY] - net[name]
        active_return = active.mean() * TRADING_DAYS
        tracking_error = active.std() * np.sqrt(TRADING_DAYS)
        relative[name] = {
            "Correlation": net[STRATEGY].corr(net[name]),
            "Beta": beta,
            "Annualized alpha": alpha * TRADING_DAYS,
            "Alpha t-statistic": alpha / alpha_error if alpha_error > 0 else np.nan,
            "Annualized active return": active_return,
            "Annualized tracking error": tracking_error,
            "Information ratio": active_return / tracking_error if tracking_error > 0 else np.nan,
            "Appraisal ratio": alpha * np.sqrt(TRADING_DAYS) / residual_risk
            if residual_risk > 0 else np.nan,
        }
    return pd.DataFrame.from_dict(relative, orient="index")


def evaluate(prices, cash, windows=BASELINE):
    """Evaluate an SMA pair and both benchmarks on the same historical sessions."""
    if windows not in SMA_WINDOWS:
        raise ValueError("Choose a moving-average pair from the notebook.")
    prices = prices.loc[:, TICKERS]
    if INCEPTION_SESSION not in prices.index:
        raise ValueError("Missing 31 December 2009 inception prices.")
    dates = prices.loc[INCEPTION_SESSION:FINAL_SESSION].index
    if dates[-1] != FINAL_SESSION:
        raise ValueError("Adjusted prices do not cover the full notebook period.")
    months = dates.to_period("M")
    missing_months = pd.period_range(INCEPTION_SESSION, FINAL_SESSION, freq="M").difference(months)
    if len(missing_months):
        raise ValueError(f"No common price sessions in {missing_months[0]}.")
    longest_window = max(long for _, long in SMA_WINDOWS)
    warmup = prices.loc[:INCEPTION_SESSION].iloc[:-1].tail(longest_window)
    if len(warmup) < longest_window or warmup.isna().any().any():
        raise ValueError("Insufficient price history to initialize the trend rule.")

    asset_returns = prices.div(prices.shift(1)).sub(1).loc[dates]
    cash = cash.reindex(dates)
    if not np.isfinite(cash).all():
        raise ValueError("Treasury yields are missing during the evaluation window.")
    returns = asset_returns.assign(Cash=cash).to_numpy()
    signals = {pair: _signal(prices, pair) for pair in SMA_WINDOWS}
    strategy_targets = {pair: _strategy_targets(signal, dates) for pair, signal in signals.items()}
    targets = {STRATEGY: strategy_targets[windows]}
    targets.update({
        name: np.broadcast_to(weights, returns.shape)
        for name, weights in BENCHMARKS.items()
    })
    rebalance = np.r_[False, months[1:-1] != months[2:], False]
    runs = {name: _simulate(returns, rebalance, target) for name, target in targets.items()}
    net = pd.DataFrame({name: run.net for name, run in runs.items()}, index=dates[1:])
    wealth = pd.concat([pd.DataFrame(1.0, index=dates[:1], columns=net.columns),
                        (1 + net).cumprod()])
    drawdown = wealth.div(wealth.cummax()).sub(1)
    daily_drawdown = drawdown.iloc[1:]
    years = (dates[-1] - dates[0]).days / 365.25
    daily_cash = cash.loc[net.index]
    excess = net.sub(daily_cash, axis=0)
    performance = pd.DataFrame({
        "Annualized average return": net.mean() * TRADING_DAYS,
        "CAGR": wealth.iloc[-1] ** (1 / years) - 1,
        "Annualized volatility": net.std() * np.sqrt(TRADING_DAYS),
        "Sharpe ratio": excess.mean().div(excess.std().replace(0, np.nan)) * np.sqrt(TRADING_DAYS),
        "Maximum drawdown": drawdown.min(),
        "Average drawdown": daily_drawdown.mean(),
        "Drawdown days per year": daily_drawdown.lt(0).sum() / years,
        "Ending value of $1": wealth.iloc[-1],
        "Average cash weight": pd.Series({
            name: run.weights[:, -1].mean() for name, run in runs.items()
        }),
    })

    allocation = pd.DataFrame(runs[STRATEGY].weights, index=net.index, columns=[*TICKERS, "Cash"])
    trade_days = rebalance[1:]
    allocation_changes = np.diff(targets[STRATEGY][np.r_[True, trade_days], :-1], axis=0) != 0
    signal_activity = pd.DataFrame({
        "Executed entries and exits": allocation_changes.sum(axis=0),
        "Daily SMA crossovers": signals[windows].loc[dates].astype(int).diff().abs().sum().astype(int),
    }, index=TICKERS)
    turnover = pd.DataFrame({
        "Traded fraction": runs[STRATEGY].turnover[trade_days],
        "Trade type": np.where(allocation_changes.any(axis=1), "Signal switch", "Routine rebalance"),
    }, index=net.index[trade_days])
    implementation = {}
    for name, run in runs.items():
        before_costs = (1 + run.gross).prod() ** (1 / years) - 1
        after_costs = performance.loc[name, "CAGR"]
        implementation[name] = {
            "Rebalancing dates": int(trade_days.sum()),
            "Signal-driven switches": int(allocation_changes.sum()) if name == STRATEGY else 0,
            "Average traded fraction": run.turnover[trade_days].mean(),
            "Annualized turnover": run.turnover.sum() / years,
            "Sum of modeled costs": TRANSACTION_COST * run.turnover.sum(),
            "CAGR before costs": before_costs,
            "CAGR after costs": after_costs,
            "CAGR cost drag": before_costs - after_costs,
        }

    rolling_excess = excess.rolling(TRADING_DAYS)
    rolling_beta = pd.DataFrame({
        name: excess[STRATEGY].rolling(TRADING_DAYS).cov(excess[name])
        .div(excess[name].rolling(TRADING_DAYS).var().replace(0, np.nan))
        for name in BENCHMARKS
    })
    rolling_active = (net[STRATEGY] - net[EQUAL_WEIGHT]).rolling(TRADING_DAYS).mean() * TRADING_DAYS
    rolling_active = rolling_active.to_frame("Strategy vs. equal-weight")
    scenarios = {pair: runs[STRATEGY] if pair == windows else _simulate(returns, rebalance, target)
                 for pair, target in strategy_targets.items()}
    sma_sensitivity = pd.DataFrame.from_dict({
        f"{short}/{long} SMA": _sensitivity_metrics(run.net, daily_cash.to_numpy(), years)
        for (short, long), run in scenarios.items()
    }, orient="index")
    baseline = scenarios[BASELINE]
    cost_sensitivity = pd.DataFrame.from_dict({
        f"{cost * 1e4:g} bp": _sensitivity_metrics(
            _net_returns(baseline.gross, baseline.turnover, cost), daily_cash.to_numpy(), years,
        )
        for cost in COST_SCENARIOS
    }, orient="index")
    annual_returns = (1 + net).groupby(net.index.year).prod().sub(1).rename_axis("Year")
    return Backtest(
        wealth=wealth, drawdown=drawdown, performance=performance,
        relative=_relative_metrics(net, excess), allocation=allocation, turnover=turnover,
        implementation=pd.DataFrame.from_dict(implementation, orient="index"),
        signal_activity=signal_activity,
        rolling_volatility=net.rolling(TRADING_DAYS).std() * np.sqrt(TRADING_DAYS),
        rolling_sharpe=rolling_excess.mean().div(rolling_excess.std().replace(0, np.nan))
        * np.sqrt(TRADING_DAYS),
        rolling_beta=rolling_beta, rolling_active=rolling_active, annual_returns=annual_returns,
        sma_sensitivity=sma_sensitivity, cost_sensitivity=cost_sensitivity,
        annual_risk_free_rate=daily_cash.mean() * TRADING_DAYS,
    )
