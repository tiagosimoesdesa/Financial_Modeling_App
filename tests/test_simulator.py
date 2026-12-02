"""Regression tests for the fixed-sample portfolio simulator."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from backtest import (
    BALANCED,
    BASELINE,
    DATA_START,
    EQUAL_WEIGHT,
    FINAL_SESSION,
    SMA_WINDOWS,
    STRATEGY,
    TICKERS,
    _simulate,
    evaluate,
    prepare_market_data,
)
from market_data import _adjusted_close

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
INCEPTION = pd.Timestamp("2009-12-31")


def sample_prices():
    dates = pd.bdate_range(DATA_START, FINAL_SESSION)
    steps = np.arange(len(dates))
    return pd.DataFrame(
        {
            "VT": 70 * np.exp(0.0003 * steps + 0.12 * np.sin(steps / 39)),
            "BND": 80 * np.exp(0.0001 * steps + 0.03 * np.sin(steps / 65)),
            "GLD": 90 * np.exp(0.0002 * steps + 0.08 * np.cos(steps / 53)),
        },
        index=dates,
    )


class MarketDataTests(unittest.TestCase):
    def test_only_common_sessions_and_lagged_yield(self):
        dates = pd.to_datetime(["2025-12-24", "2025-12-26", "2025-12-29", "2025-12-31"])
        prices = pd.DataFrame(100.0, index=dates, columns=TICKERS)
        prices.loc[dates[1], "GLD"] = np.nan
        yields = pd.Series(["2.52", ".", "5.04", "7.56"], index=dates)
        common, cash = prepare_market_data(prices.iloc[::-1], yields.iloc[::-1])
        self.assertTrue(common.index.equals(dates[[0, 2, 3]]))
        np.testing.assert_allclose(cash, [np.nan, 0.0001, 0.0002])

    def test_invalid_price_history_is_rejected(self):
        prices = sample_prices()
        yields = pd.Series(2.52, index=prices.index)
        for bad_value in (0, -1, np.inf):
            with self.subTest(price=bad_value):
                invalid = prices.copy()
                invalid.iloc[-1, 0] = bad_value
                with self.assertRaisesRegex(ValueError, "invalid observations"):
                    prepare_market_data(invalid, yields)
        duplicate = pd.concat([prices, prices.tail(1)])
        with self.assertRaisesRegex(ValueError, "invalid observations"):
            prepare_market_data(duplicate, yields)
        with self.assertRaisesRegex(ValueError, "full notebook period"):
            prepare_market_data(prices.iloc[:-1], yields)

    def test_yahoo_uses_adjusted_prices_and_falls_back_to_second_host(self):
        payload = {
            "chart": {"result": [{
                "timestamp": [1767191400],
                "indicators": {"quote": [{"close": [101]}], "adjclose": [{"adjclose": [99]}]},
            }]},
        }
        with patch("market_data._download", side_effect=[URLError("offline"), json.dumps(payload)]) as download:
            closes = _adjusted_close("VT")
        self.assertEqual(closes.name, "VT")
        self.assertEqual(closes.iloc[0], 99)
        self.assertEqual(closes.index[0], FINAL_SESSION)
        self.assertIn("query1.finance.yahoo.com", download.call_args_list[0].args[0])
        self.assertIn("query2.finance.yahoo.com", download.call_args_list[1].args[0])

    def test_yahoo_reports_failure_when_both_hosts_fail(self):
        with patch("market_data._download", side_effect=[b"broken", URLError("offline")]) as download:
            with self.assertRaisesRegex(ValueError, "adjusted closes for GLD"):
                _adjusted_close("GLD")
        self.assertEqual(download.call_count, 2)


class BacktestTests(unittest.TestCase):
    def setUp(self):
        self.prices = sample_prices()
        self.cash = pd.Series(0.0001, index=self.prices.index)

    def test_all_scenarios_have_finite_metrics_and_fixed_benchmarks(self):
        baseline = evaluate(self.prices, self.cash)
        for windows in SMA_WINDOWS:
            with self.subTest(windows=windows):
                result = evaluate(self.prices, self.cash, windows)
                self.assertEqual(result.wealth.index[0], INCEPTION)
                self.assertEqual(result.wealth.index[-1], FINAL_SESSION)
                np.testing.assert_array_equal(result.wealth.iloc[0], 1)
                self.assertTrue((result.wealth > 0).all().all())
                self.assertTrue((result.drawdown <= 0).all().all())
                self.assertTrue(np.isfinite(result.performance).all().all())
                self.assertTrue(np.isfinite(result.relative).all().all())
                pd.testing.assert_frame_equal(result.wealth[[EQUAL_WEIGHT, BALANCED]],
                                              baseline.wealth[[EQUAL_WEIGHT, BALANCED]])
                pd.testing.assert_series_equal(
                    result.performance["Ending value of $1"], result.wealth.iloc[-1], check_names=False,
                )
                if windows != BASELINE:
                    self.assertFalse(result.wealth[STRATEGY].equals(baseline.wealth[STRATEGY]))

    def test_flat_prices_leave_the_strategy_entirely_in_cash(self):
        result = evaluate(self.prices * 0 + 100, self.cash)
        sessions = len(result.wealth) - 1
        self.assertAlmostEqual(result.wealth[STRATEGY].iloc[-1], (1.0001 ** sessions), places=10)
        np.testing.assert_allclose(result.wealth[[EQUAL_WEIGHT, BALANCED]], 1)
        self.assertAlmostEqual(result.performance.loc[STRATEGY, "Average cash weight"], 1)

    def test_initial_signal_uses_the_previous_close(self):
        prices = self.prices * 0 + 100
        prices.loc[INCEPTION:, "VT"] = 200
        next_session = prices.index[prices.index.get_loc(INCEPTION) + 1]
        prices.loc[next_session:, "VT"] = 400
        result = evaluate(prices, self.cash)
        self.assertAlmostEqual(result.wealth.loc[next_session, STRATEGY], 1.0001)

    def test_rebalance_charges_both_etf_trades_and_applies_new_weights_next_day(self):
        returns = np.array([[0, 0, 0, 0], [0.1, 0, 0, 0], [0.2, 0.1, 0, 0]])
        rebalance = np.array([False, True, False])
        targets = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
        run = _simulate(returns, rebalance, targets)
        np.testing.assert_allclose(run.net, [1.1 * (1 - 0.001 * 2) - 1, 0.1])
        np.testing.assert_allclose(run.weights, [[0, 1, 0, 0], [0, 1, 0, 0]])
        np.testing.assert_allclose(run.turnover, [2, 0])

    def test_notebook_diagnostics_reconcile_with_daily_results(self):
        baseline = evaluate(self.prices, self.cash)
        alternative = evaluate(self.prices, self.cash, (20, 100))
        np.testing.assert_allclose(baseline.allocation.sum(axis=1), 1)
        self.assertEqual(len(baseline.turnover), 191)
        self.assertNotIn(FINAL_SESSION, baseline.turnover.index)
        self.assertEqual(baseline.implementation.loc[STRATEGY, "Signal-driven switches"],
                         baseline.signal_activity["Executed entries and exits"].sum())
        np.testing.assert_allclose((1 + baseline.annual_returns).prod(), baseline.wealth.iloc[-1])
        self.assertEqual(baseline.rolling_volatility.first_valid_index(), baseline.allocation.index[251])
        self.assertAlmostEqual(baseline.cost_sensitivity.loc["10 bp", "CAGR"],
                               baseline.performance.loc[STRATEGY, "CAGR"])
        self.assertAlmostEqual(baseline.cost_sensitivity.loc["0 bp", "CAGR"],
                               baseline.implementation.loc[STRATEGY, "CAGR before costs"])
        self.assertTrue(baseline.cost_sensitivity["CAGR"].is_monotonic_decreasing)
        pd.testing.assert_frame_equal(baseline.cost_sensitivity, alternative.cost_sensitivity)
        self.assertAlmostEqual(alternative.sma_sensitivity.loc["20/100 SMA", "CAGR"],
                               alternative.performance.loc[STRATEGY, "CAGR"])

    def test_invalid_inputs_fail_before_displaying_results(self):
        with self.assertRaisesRegex(ValueError, "moving-average pair"):
            evaluate(self.prices, self.cash, (1, 2))
        with self.assertRaisesRegex(ValueError, "Insufficient price history"):
            evaluate(self.prices.loc["2009-11-01":], self.cash)
        missing_cash = self.cash.drop(pd.Timestamp("2020-05-01"))
        with self.assertRaisesRegex(ValueError, "Treasury yields are missing"):
            evaluate(self.prices, missing_cash)

    def test_a_missing_inception_close_cannot_shift_the_sample_start(self):
        with self.assertRaisesRegex(ValueError, "inception"):
            evaluate(self.prices.drop(INCEPTION), self.cash)

    def test_a_missing_month_cannot_silently_skip_a_rebalance(self):
        prices = self.prices.drop(self.prices.loc["2020-05"].index)
        with self.assertRaisesRegex(ValueError, "2020-05"):
            evaluate(prices, self.cash)


class DashboardTests(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        self.prices = sample_prices()
        self.cash = pd.Series(0.0001, index=self.prices.index)

    def test_dashboard_renders_all_scenarios_and_updates_tables(self):
        with patch("market_data.fetch_market_data", return_value=(self.prices, self.cash)):
            app = AppTest.from_file(APP_PATH, default_timeout=20).run()
            self.assertEqual(app.selectbox[0].value, BASELINE)
            self.assertEqual(len(app.selectbox[0].options), 4)
            for windows in SMA_WINDOWS:
                with self.subTest(windows=windows):
                    app.selectbox[0].set_value(windows).run()
                    self.assertFalse(app.exception)
                    self.assertFalse(app.error)
                    self.assertEqual([tab.label for tab in app.tabs], ["Growth of $1", "Drawdown"])
                    charts = app.get("vega_lite_chart") + app.get("arrow_vega_lite_chart")
                    self.assertEqual(len(charts), 9)
                    self.assertEqual(len(app.metric), 3)
                    expected = evaluate(self.prices, self.cash, windows)
                    self.assertEqual(app.metric[0].value, f"{expected.performance.loc[STRATEGY, 'CAGR']:.2%}")
                    pd.testing.assert_frame_equal(app.dataframe[0].value, expected.performance)
                    pd.testing.assert_frame_equal(app.dataframe[1].value, expected.relative)
                    pd.testing.assert_frame_equal(app.dataframe[2].value, expected.implementation)
                    pd.testing.assert_frame_equal(app.dataframe[5].value, expected.sma_sensitivity)

    def test_data_error_shows_retry_and_successful_retry_recovers(self):
        outcomes = [URLError("provider unavailable"), (self.prices, self.cash)]
        with patch("market_data.fetch_market_data", side_effect=outcomes) as fetch:
            app = AppTest.from_file(APP_PATH, default_timeout=20)
            with self.assertLogs(level="ERROR"):
                app.run()
            self.assertFalse(app.exception)
            self.assertIn("could not load", app.error[0].value)
            self.assertFalse(app.metric)
            self.assertEqual(app.button[0].label, "Retry data download")
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.metric), 3)
        self.assertEqual(fetch.call_count, 2)
