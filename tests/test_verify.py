"""Traceability rules for figures the writer derived by subtraction."""

import unittest

from agent.verify import (
    _TOKEN,
    _candidate,
    _check_numbers,
    _mask_window_labels,
    build_metric_index,
    check_finding_citations,
    collect_evidence_numbers,
    match_statement_finding,
    traceable_value,
)

EVIDENCE = [{
    "status": "ok",
    "data": {"total_debt": [111_088_000_000.0, 80_111_000_000.0]},
}]

STATEMENTS = [{
    "status": "ok",
    "data": {"statements": {
        "income_statement": {"periods": [
            {"period_end": "2026-09-30", "metrics": {
                "revenue": {"value": 478_834_000_000.0},
                "gross_profit": {"value": 233_602_000_000.0},
            }},
            {"period_end": "2025-09-30", "metrics": {
                "revenue": {"value": 416_161_000_000.0},
            }},
        ]},
    }},
}]

DERIVED = {
    "periods": [{
        "period_end": "2026-09-30",
        "metrics": {"gross_margin": {"value": 48.79, "unit": "percent"}},
    }],
}


class MoneyDifferenceTests(unittest.TestCase):
    def test_rounded_difference_of_two_evidence_values_is_traceable(self):
        self.assertTrue(traceable_value(31_000_000_000.0, "money", EVIDENCE, {}))

    def test_exact_difference_is_traceable(self):
        self.assertTrue(traceable_value(30_977_000_000.0, "money", EVIDENCE, {}))

    def test_unrelated_money_figure_is_not_traceable(self):
        self.assertFalse(traceable_value(45_000_000_000.0, "money", EVIDENCE, {}))

    def test_percentage_change_still_uses_the_old_allowance(self):
        self.assertTrue(traceable_value(-27.9, "percent", EVIDENCE, {}))


class StatementTripleTests(unittest.TestCase):
    def setUp(self):
        self.index = build_metric_index(STATEMENTS, DERIVED)

    def test_index_covers_statements_and_derived(self):
        self.assertEqual(
            self.index[("income_statement", "2026-09-30", "revenue")],
            478_834_000_000.0,
        )
        self.assertEqual(self.index[("derived", "2026-09-30", "gross_margin")], 48.79)

    def test_correct_triple_passes(self):
        metric, value, problem = match_statement_finding(
            self.index, "income_statement", "revenue", "2026-09-30", 478_834_000_000.0,
        )
        self.assertIsNone(problem)
        self.assertEqual(metric, "revenue")
        self.assertEqual(value, 478_834_000_000.0)

    def test_value_from_another_period_is_rejected(self):
        _, _, problem = match_statement_finding(
            self.index, "income_statement", "revenue", "2025-09-30", 478_834_000_000.0,
        )
        self.assertIsNotNone(problem)

    def test_value_of_another_metric_is_rejected(self):
        _, _, problem = match_statement_finding(
            self.index, "income_statement", "gross_profit", "2026-09-30",
            478_834_000_000.0,
        )
        self.assertIsNotNone(problem)

    def test_display_label_resolves_to_stable_name(self):
        metric, _, problem = match_statement_finding(
            self.index, "income_statement", "Total Revenue", "2026-09-30",
            478_834_000_000.0,
        )
        self.assertIsNone(problem)
        self.assertEqual(metric, "revenue")

    def test_billions_notation_matches_raw_dollars(self):
        metric, value, problem = match_statement_finding(
            self.index, "income_statement", "revenue", "2026-09-30", 478.834,
        )
        self.assertIsNone(problem)
        self.assertEqual(metric, "revenue")
        self.assertEqual(value, 478_834_000_000.0)


class FigureTokenTests(unittest.TestCase):
    def test_parenthesized_figure_with_thousand_suffix_is_one_token(self):
        match = _TOKEN.search("deficit of (3,562,390) thousand USD")
        self.assertEqual(_candidate(match), (3_562_390_000.0, "money"))

    def test_suffix_x_ratio_is_a_plain_number(self):
        match = _TOKEN.search("operating cash flow was 0.40x net income")
        self.assertEqual(_candidate(match), (0.40, "number"))


class CitationBindingTests(unittest.TestCase):
    FINDINGS = {"findings": [
        {"id": "F1", "metric": "revenue", "value": 478_834_000_000.0,
         "unit": "money", "period_end": "2026-09-30", "source": "income_statement"},
        {"id": "F2", "metric": "revenue", "value": 416_161_000_000.0,
         "unit": "money", "period_end": "2025-09-30", "source": "income_statement"},
    ]}

    def test_citation_next_to_its_own_figure_passes(self):
        report = "Revenue reached 478.834 billion USD in FY2026 [F1]."
        self.assertEqual(check_finding_citations(report, self.FINDINGS), [])

    def test_citation_next_to_a_different_figure_is_flagged(self):
        report = "Revenue reached 391.035 billion USD in FY2026 [F1]."
        self.assertEqual(len(check_finding_citations(report, self.FINDINGS)), 1)

    def test_derived_difference_is_allowed_when_both_figures_appear(self):
        report = ("Revenue rose from 416.161 billion USD [F2] to 478.834 billion USD "
                  "[F1], a gain of roughly 62 billion USD [F1].")
        self.assertEqual(check_finding_citations(report, self.FINDINGS), [])

    def test_same_metric_in_another_period_is_allowed(self):
        index = build_metric_index(STATEMENTS, DERIVED)
        report = "Revenue rose from 416.161 billion USD [F1] in the prior year."
        self.assertEqual(
            check_finding_citations(report, self.FINDINGS, index=index), [],
        )

    def test_growth_rate_from_evidence_pairs_is_allowed(self):
        values = collect_evidence_numbers(STATEMENTS, DERIVED)
        report = "Revenue grew 15.1% [F1]."
        self.assertEqual(
            check_finding_citations(report, self.FINDINGS, values=values), [],
        )

    def test_x_suffix_ratio_from_evidence_pairs_is_allowed(self):
        values = collect_evidence_numbers(STATEMENTS, DERIVED)
        report = "Revenue was 2.05x gross profit [F1]."
        self.assertEqual(
            check_finding_citations(report, self.FINDINGS, values=values), [],
        )

    def test_citation_without_a_figure_is_ignored(self):
        report = "The demand backdrop improved through the year [F1]."
        self.assertEqual(check_finding_citations(report, self.FINDINGS), [])

    def test_table_rows_are_not_treated_as_sentences(self):
        report = "| Revenue | 478.834 billion [F1] |"
        self.assertEqual(check_finding_citations(report, self.FINDINGS), [])


class WindowLabelTests(unittest.TestCase):
    def test_table_header_windows_are_not_money_claims(self):
        report = ("| Window | 1M | 3M |\n|---|---:|---:|\n"
                  "| 1M | -0.97% | -8.89% |\n| 3M | 8.18% | -14.03% |")
        self.assertEqual(
            _check_numbers(_mask_window_labels(report), [-0.97, -8.89, 8.18, -14.03]),
            [],
        )

    def test_prose_list_of_window_labels_is_masked(self):
        masked = _mask_window_labels("periods 1M, 3M, 6M, 12M and YTD to 2026-12-04")
        self.assertNotIn("1M", masked)
        self.assertIn("2026-12-04", masked)

    def test_currency_amount_is_still_checked(self):
        problems = _check_numbers(_mask_window_labels("Debt fell to $1M from $2M."), [])
        self.assertEqual(len(problems), 2)

    def test_warning_snippet_is_single_line(self):
        problems = _check_numbers("| 1M |\n| 1234 |", [])
        self.assertTrue(problems)
        self.assertFalse(any("\n" in problem for problem in problems))


if __name__ == "__main__":
    unittest.main()
