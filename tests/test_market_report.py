"""Offline regressions for the price and volume section of an equity report."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from langchain_core.messages import AIMessage

from agent import config
from agent.graph import build_graph
from agent.market import market_paragraph
from agent.verify import verify_report
from tools.client import ToolClient
from tools.demo_provider import DemoTicker


MISSING_CLAIM = (
    "The permitted quantitative evidence does not provide a usable "
    "price-window series or trading-volume figures."
)


def draft(market):
    sections = []
    for heading in config.REPORT_SECTIONS:
        body = market if heading == "Price and volume performance" else "Example discussion."
        sections.append(f"## {heading}\n{body}")
    return "\n\n".join(sections) + "\n\n**Key uncertainties**\n- Timing\n- Scope\n- Coverage"


class MarketReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.client = ToolClient(self.temp.name, ticker_factory=DemoTicker, demo=True)
        start, end = config.DEMO_PRICE_WINDOW
        self.price = self.client.call_tool(
            "get_price_history", {"symbol": "AAPL", "start": start, "end": end}
        )
        self.assertEqual(self.price["status"], "ok")

    def paragraph(self):
        return market_paragraph(self.price, symbol="AAPL", window=config.DEMO_PRICE_WINDOW)

    def test_uses_observed_sessions_zero_return_and_mean_volume(self):
        paragraph = self.paragraph()
        for text in ("2024-01-02", "2024-01-03", "0.00%", "1,500", "[M1]"):
            self.assertIn(text, paragraph)

    def test_negative_return_and_zero_volume_are_not_missing(self):
        self.price["data"]["summary"].update(
            adjusted_close_change_pct=-12.3456, mean_daily_volume_shares=0
        )
        paragraph = self.paragraph()
        self.assertIn("12.35%", paragraph)
        self.assertRegex(paragraph.lower(), r"(?:-|−|fell |decreased (?:by )?|declined (?:by )?)12\.35%")
        self.assertRegex(paragraph, r"\b0 shares")

    def test_partial_result_keeps_available_values(self):
        self.price["status"] = "partial"
        self.price["data"]["summary"]["mean_daily_volume_shares"] = None
        paragraph = self.paragraph()
        self.assertIn("0.00%", paragraph)
        self.assertNotIn("1,500", paragraph)
        self.assertIn("volume", paragraph.lower())
        self.assertIn("[M1]", paragraph)

    def test_single_session_does_not_claim_a_period_return(self):
        summary = self.price["data"]["summary"]
        summary.update(last_session=summary["first_session"], trading_rows=1)
        paragraph = self.paragraph()
        self.assertNotIn("%", paragraph)
        self.assertIn("1,500", paragraph)

    def test_other_company_window_or_source_cannot_supply_market_figures(self):
        cases = [("NVDA", config.DEMO_PRICE_WINDOW, self.price),
                 ("AAPL", ("2023-01-01", "2024-01-04"), self.price)]
        for bad_source in ("NVDA:unexpected:price_history", self.price["sources"][1]["source_id"]):
            mismatch = deepcopy(self.price)
            mismatch["data"]["summary"]["source_id"] = bad_source
            cases.append(("AAPL", config.DEMO_PRICE_WINDOW, mismatch))
        for symbol, window, envelope in cases:
            with self.subTest(symbol=symbol, window=window, source=envelope["data"]["summary"]["source_id"]):
                paragraph = market_paragraph(envelope, symbol=symbol, window=window)
                self.assertNotIn("1,500", paragraph)
                self.assertNotIn("[M1]", paragraph)

    def test_apple_error_empty_section_and_wrong_volume_are_rejected(self):
        good = self.paragraph()
        evidence = [self.price]
        self.assertEqual(verify_report(draft(good), evidence, {})["blocking"], [])
        for market in ("", MISSING_CLAIM, good.replace("1,500", "2,000")):
            with self.subTest(market=market):
                self.assertTrue(verify_report(draft(market), evidence, {})["blocking"])

    def test_provider_failure_reports_the_gap_without_inventing_a_return(self):
        self.price.update(status="error", error={"code": "NO_DATA"}, data=None, sources=[])
        paragraph = self.paragraph()
        self.assertTrue(paragraph)
        self.assertNotIn("%", paragraph)
        self.assertNotIn("[M1]", paragraph)
        self.assertEqual(verify_report(draft(paragraph), [self.price], {})["blocking"], [])

    def run_graph_with_draft(self, writer_output):
        model = Mock()
        planner, summarizer = Mock(), Mock()
        planner.invoke.return_value = {"frequency": "annual", "periods": 2}
        summarizer.invoke.return_value = {"findings": [
            {"metric": metric, "value": value, "claim": metric, "unit": "money",
             "source": "income_statement", "period_end": "2024-12-31",
             "materiality": "high", "confidence": "medium"}
            for metric, value in [("revenue", 120), ("gross_profit", 60), ("net_income", 10)]
        ]}
        model.with_structured_output.side_effect = [planner, summarizer]
        model.bind_tools.return_value.invoke.return_value = AIMessage(content="Financial analysis.")
        model.invoke.return_value = AIMessage(content=writer_output)
        output = Path(self.temp.name) / "reports"
        graph = build_graph(self.client, model, demo=True, output_dir=output)
        state = graph.invoke({"symbol": "AAPL", "request": "Test the market evidence."})
        return model, state

    def test_graph_keeps_price_evidence_when_model_discards_it(self):
        model, state = self.run_graph_with_draft(draft(MISSING_CLAIM))
        report = Path(state["report_path"]).read_text(encoding="utf-8")
        self.assertEqual(len(state["findings"]["findings"]), 3)
        paragraph = state["market_summary"]
        self.assertTrue(any(paragraph in str(call.args[0]) for call in model.invoke.call_args_list))
        self.assertIn(paragraph, report)
        self.assertNotIn(MISSING_CLAIM, report)
        price = next(item for item in state["evidence"] if item["tool"] == "get_price_history")
        _, sources = report.split("## Sources")
        self.assertTrue(any("[M1]" in line and price["data"]["summary"]["source_id"] in line
                            for line in sources.splitlines()))
        self.assertFalse(state["verify_blocking"])

    def test_missing_market_heading_after_retry_saves_flagged_draft(self):
        model, state = self.run_graph_with_draft(draft("").replace("## Price and volume performance", ""))
        self.assertEqual(model.invoke.call_count, 2)
        self.assertTrue(state["verify_blocking"])
        report = Path(state["report_path"]).read_text(encoding="utf-8")
        self.assertIn("Draft requires review", report)
