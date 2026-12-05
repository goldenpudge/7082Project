"""Offline tests for the code-computed market block and its findings floor."""

from datetime import timedelta
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from agent.graph import _normalize_findings
from agent.verify import build_metric_index, traceable_value
from tools.client import ToolClient
from tools.demo_provider import DemoTicker
from tools.derived import derive_market, derive_relative


def price_table(sessions=800):
    index = pd.date_range("2023-01-02", periods=sessions, freq="B")
    adjusted = [100.0 + 0.1 * position for position in range(sessions)]
    if sessions > 400:
        adjusted[400] *= 0.80  # one visible peak-to-trough drawdown
    return pd.DataFrame(
        {
            "Close": [value + 1 for value in adjusted],
            "Adj Close": adjusted,
            "Volume": [1_000_000 + position for position in range(sessions)],
        },
        index=index,
    )


def bench_table(sessions=800):
    index = pd.date_range("2023-01-02", periods=sessions, freq="B")
    adjusted = [100.0 + 0.05 * position for position in range(sessions)]
    return pd.DataFrame(
        {
            "Close": adjusted,
            "Adj Close": adjusted,
            "Volume": [2_000_000 for _ in range(sessions)],
        },
        index=index,
    )


def market_block():
    return {
        "status": "ok",
        "window": {"first_session": "2023-01-03", "last_session": "2026-12-04", "sessions": 800},
        "currency": "USD",
        "metrics": {
            "price_return_1m": {"value": 3.1, "unit": "percent", "display": "3.1%"},
            "price_return_3m": {"value": 8.4, "unit": "percent", "display": "8.4%"},
            "price_return_6m": {"value": 15.2, "unit": "percent", "display": "15.2%"},
            "price_return_12m": {"value": 24.7, "unit": "percent", "display": "24.7%"},
            "max_drawdown_pct": {
                "value": 19.4, "unit": "percent", "display": "19.4%",
                "peak_date": "2025-06-02", "trough_date": "2025-08-11",
            },
            "mean_volume": {"value": 61_400_000.0, "unit": "count", "display": "61.40 million"},
        },
        "warnings": [],
    }


class MarketBlockTests(unittest.TestCase):
    def test_full_window_computes_returns_drawdown_and_volume(self):
        table = price_table()
        block = derive_market(table, "USD")
        self.assertEqual(block["status"], "ok")
        self.assertEqual(block["window"]["sessions"], len(table))

        dates = [stamp.date() for stamp in table.index]
        target = dates[-1] - timedelta(days=30)
        base_index = max(position for position, day in enumerate(dates) if day <= target)
        expected = (table["Adj Close"].iloc[-1] / table["Adj Close"].iloc[base_index] - 1) * 100
        self.assertAlmostEqual(block["metrics"]["price_return_1m"]["value"], expected, places=2)

        for name in ("price_return_3m", "price_return_6m", "price_return_12m",
                     "price_return_ytd", "high_52w", "low_52w", "pct_from_52w_high",
                     "max_drawdown_pct", "volatility_annualized_pct", "mean_volume",
                     "volume_20d_vs_252d"):
            self.assertIn(name, block["metrics"], name)

        drawdown = block["metrics"]["max_drawdown_pct"]
        self.assertGreater(drawdown["value"], 15)
        self.assertLess(drawdown["value"], 25)
        self.assertIn("peak_date", drawdown)
        self.assertIn("trough_date", drawdown)
        self.assertEqual(block["metrics"]["last_close"]["value"], round(table["Close"].iloc[-1], 2))

    def test_short_window_is_partial_and_skips_returns(self):
        table = price_table(sessions=15)
        block = derive_market(table, "USD")
        self.assertNotEqual(block["status"], "ok")
        self.assertNotIn("price_return_1m", block["metrics"])
        self.assertNotIn("price_return_12m", block["metrics"])
        self.assertTrue(block["warnings"])

    def test_moving_averages_are_computed_from_adjusted_close(self):
        table = price_table()
        block = derive_market(table, "USD")
        adjusted = table["Adj Close"].tolist()
        for periods in (20, 50, 200):
            expected = sum(adjusted[-periods:]) / periods
            self.assertAlmostEqual(block["metrics"][f"sma_{periods}"]["value"],
                                   round(expected, 2), places=2)
            gap = (adjusted[-1] / expected - 1) * 100
            self.assertAlmostEqual(block["metrics"][f"pct_vs_sma_{periods}"]["value"],
                                   round(gap, 2), places=2)
        ratio = block["metrics"]["sma_50_vs_200"]["value"]
        self.assertAlmostEqual(
            ratio, round(block["metrics"]["sma_50"]["value"]
                         / block["metrics"]["sma_200"]["value"], 4), places=3)

    def test_relative_returns_are_the_arithmetic_difference_against_the_etf(self):
        stock = derive_market(price_table(), "USD")
        bench = derive_market(bench_table(), "USD")
        merged = derive_relative(stock, bench, "XLK", "Technology")
        self.assertEqual(merged["relative"]["status"], "ok")
        self.assertEqual(merged["relative"]["benchmark_symbol"], "XLK")
        for label in ("1m", "3m", "6m", "12m"):
            window = merged["relative"]["windows"][label]
            self.assertAlmostEqual(
                window["excess_pct"], round(window["stock_pct"] - window["benchmark_pct"], 2),
                places=2)
            self.assertEqual(merged["metrics"][f"excess_return_{label}"]["value"],
                             window["excess_pct"])
        # A cheaper-growing ETF leaves positive excess returns on every window.
        self.assertGreater(merged["metrics"]["excess_return_12m"]["value"], 0)

    def test_relative_returns_skip_when_currencies_differ(self):
        stock = derive_market(price_table(), "USD")
        bench = derive_market(bench_table(), "EUR")
        merged = derive_relative(stock, bench, "XLK", "Technology")
        self.assertEqual(merged["relative"]["status"], "unavailable")
        self.assertNotIn("excess_return_1m", merged["metrics"])
        self.assertTrue(merged["warnings"])

    def test_event_window_uses_the_filing_date(self):
        table = price_table()
        dates = [stamp.date() for stamp in table.index]
        filings = [{"date": dates[650].isoformat(), "form_type": "10-Q"}]
        block = derive_market(table, "USD", filings=filings)
        self.assertEqual(len(block["events"]), 1)
        event = block["events"][0]
        adjusted = table["Adj Close"].tolist()
        volume = table["Volume"].tolist()
        self.assertAlmostEqual(event["return_1d_pct"],
                               round((adjusted[650] / adjusted[649] - 1) * 100, 2), places=2)
        self.assertAlmostEqual(event["return_5d_pct"],
                               round((adjusted[654] / adjusted[649] - 1) * 100, 2), places=2)
        prior = sorted(volume[590:650])
        baseline = (prior[29] + prior[30]) / 2
        self.assertEqual(event["volume_ratio"], round(volume[650] / baseline, 2))
        for name in ("latest_event_return_1d", "latest_event_return_5d",
                     "latest_event_volume_ratio"):
            self.assertEqual(block["metrics"][name]["event_date"], dates[650].isoformat())
            self.assertEqual(block["metrics"][name]["form_type"], "10-Q")

    def test_compute_market_metrics_surfaces_the_market_block(self):
        with TemporaryDirectory() as temp:
            client = ToolClient(temp, ticker_factory=DemoTicker, demo=True)
            client.call_tool("get_price_history", {
                "symbol": "AAPL", "start": "2024-01-02", "end": "2024-01-04"})
            client.call_tool("get_financial_statements", {
                "symbol": "AAPL", "frequency": "annual", "periods": 2})
            derived = client.call_tool("compute_market_metrics", {})["data"]
        self.assertEqual(derived["market"]["window"]["sessions"], 2)
        self.assertIn("mean_volume", derived["market"]["metrics"])


class FindingFloorTests(unittest.TestCase):
    def derived(self):
        periods = [{
            "period_end": "2025-12-31",
            "metrics": {f"metric_{position}": {"value": float(position), "unit": "percent"}
                        for position in range(10)},
        }]
        return {"periods": periods, "market": market_block()}

    def derived_with_extra_market_fields(self):
        derived = self.derived()
        derived["market"]["metrics"].update({
            "pct_vs_sma_50": {"value": 4.2, "unit": "percent", "display": "4.2%"},
            "pct_vs_sma_200": {"value": 11.8, "unit": "percent", "display": "11.8%"},
            "sma_50_vs_200": {"value": 1.06, "unit": "ratio", "display": "1.06"},
            "excess_return_1m": {"value": -1.2, "unit": "percent", "display": "-1.2%",
                                 "benchmark_symbol": "XLK"},
            "excess_return_3m": {"value": 2.4, "unit": "percent", "display": "2.4%",
                                 "benchmark_symbol": "XLK"},
            "excess_return_6m": {"value": 5.1, "unit": "percent", "display": "5.1%",
                                 "benchmark_symbol": "XLK"},
            "excess_return_12m": {"value": 7.6, "unit": "percent", "display": "7.6%",
                                  "benchmark_symbol": "XLK"},
            "excess_return_ytd": {"value": 3.3, "unit": "percent", "display": "3.3%",
                                  "benchmark_symbol": "XLK"},
            "latest_event_return_1d": {"value": -2.1, "unit": "percent", "display": "-2.1%",
                                       "event_date": "2025-10-30", "form_type": "10-Q"},
            "latest_event_return_5d": {"value": 1.4, "unit": "percent", "display": "1.4%",
                                       "event_date": "2025-10-30", "form_type": "10-Q"},
            "latest_event_volume_ratio": {"value": 1.7, "unit": "ratio", "display": "1.70",
                                          "event_date": "2025-10-30", "form_type": "10-Q"},
        })
        return derived

    def financial_findings(self, count=10):
        return [
            {
                "claim": f"Metric {position} moved.",
                "metric": f"metric_{position}",
                "value": float(position),
                "unit": "percent",
                "period_end": "2025-12-31",
                "source": "derived",
            }
            for position in range(count)
        ]

    def test_market_findings_are_added_and_survive_the_cap(self):
        raw = {"findings": self.financial_findings()}
        kept, dropped = _normalize_findings(raw, {"focus": []}, self.derived(), [])
        self.assertEqual(dropped, [])
        self.assertEqual(len(kept), 12)
        market = {item["metric"] for item in kept if item["source"] == "price"}
        self.assertEqual(market, {
            "price_return_1m", "price_return_3m", "price_return_6m",
            "price_return_12m", "max_drawdown_pct", "mean_volume",
        })
        self.assertEqual([item["id"] for item in kept], [f"F{number}" for number in range(1, 13)])

    def test_price_finding_is_aligned_to_the_computed_cell(self):
        raw = {"findings": [{
            "claim": "Adjusted close returned a lot.",
            "metric": "price_return_1m",
            "value": 999.0,
            "unit": "percent",
            "period_end": "2020-01-01",
            "source": "price",
        }]}
        kept, _ = _normalize_findings(raw, {"focus": []}, self.derived(), [])
        finding = next(item for item in kept if item["metric"] == "price_return_1m")
        self.assertEqual(finding["value"], 3.1)
        self.assertEqual(finding["period_end"], "2026-12-04")

    def test_new_market_fields_grow_the_cap_and_stay_protected(self):
        raw = {"findings": self.financial_findings()}
        kept, dropped = _normalize_findings(
            raw, {"focus": []}, self.derived_with_extra_market_fields(), [])
        self.assertEqual(dropped, [])
        market = [item for item in kept if item["source"] == "price"]
        financial = [item for item in kept if item["source"] == "derived"]
        self.assertEqual(len(market), 17)
        self.assertIn("excess_return_12m", {item["metric"] for item in market})
        self.assertIn("latest_event_return_1d", {item["metric"] for item in market})
        self.assertEqual(len(kept), 12 + 11)
        self.assertEqual(len(financial), 6)

    def test_event_finding_uses_the_event_date_as_period_end(self):
        raw = {"findings": [{
            "claim": "The filing moved the stock.",
            "metric": "latest_event_return_1d",
            "value": 999.0,
            "unit": "percent",
            "period_end": "2020-01-01",
            "source": "price",
        }]}
        kept, _ = _normalize_findings(
            raw, {"focus": []}, self.derived_with_extra_market_fields(), [])
        finding = next(item for item in kept if item["metric"] == "latest_event_return_1d")
        self.assertEqual(finding["value"], -2.1)
        self.assertEqual(finding["period_end"], "2025-10-30")

    def test_market_value_is_traceable_and_indexed(self):
        derived = self.derived()
        self.assertTrue(traceable_value(19.4, "percent", [], derived))
        index = build_metric_index([], derived)
        self.assertEqual(index[("price", "2026-12-04", "max_drawdown_pct")], 19.4)


if __name__ == "__main__":
    unittest.main()
