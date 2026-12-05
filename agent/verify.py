"""Deterministic checks on the writer's draft: no model, no network, no randomness.

The same draft always gets the same verdict, which is what makes these checks
usable as a gate: a failed number is either in the evidence or it is not.

Checked here:
1. every figure in the draft must be traceable to a tool result or to the
   code-computed metrics block (percentage changes, simple ratios and money
   differences of two evidence numbers are allowed, because the prompts permit
   them);
2. no investment-advice wording (target price, rating, recommendation);
3. the required section headings and the "Key uncertainties" list are present.
"""

import bisect
import re

from agent import config as cfg
from agent.market import market_paragraph


# Match one Markdown level-two section, stopping before the next section.
_MARKET_SECTION = re.compile(
    r"^(?P<heading>##[ \t]+Price and volume performance[ \t]*)\r?\n"
    r"(?P<body>.*?)(?=^#{1,2}[ \t]+|\Z)", re.MULTILINE | re.DOTALL,
)


def fill_market_section(draft, paragraph):
    """Fill only the market section. Missing or duplicate headings go to the verifier."""
    if len(list(_MARKET_SECTION.finditer(draft))) != 1:
        return draft
    return _MARKET_SECTION.sub(lambda m: f"{m['heading']}\n\n{paragraph}\n\n", draft)

_UNIT = {
    "thousand": 1e3, "k": 1e3,
    "million": 1e6, "mn": 1e6, "m": 1e6,
    "billion": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "t": 1e12,
}

_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?P<cur>[$€£¥])?"
    r"(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?:\)?\s*(?P<unit>thousand|million|billion|trillion|bn|mn|k|m|b))?"
    r"(?:\s*(?P<pct>%))?"
    r"(?P<mult>x)?"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_ADVICE = re.compile(
    r"\b(price target|target price|buy rating|sell rating|hold rating|"
    r"we recommend (buying|selling|holding)|recommend (buying|selling|holding)|"
    r"investment recommendation|buy/sell/hold)\b",
    re.IGNORECASE,
)


def _candidate(match):
    """Return (comparable value, kind) or None when the token is not a claim."""
    raw = match.group("num")
    value = float(raw.replace(",", ""))
    unit = (match.group("unit") or "").lower()
    if match.group("pct"):
        return value, "percent"
    if unit:
        return value * _UNIT[unit], "money"
    if match.group("mult"):
        # "0.40x" is a ratio of two figures, not a money amount.
        return value, "number"
    if match.group("cur"):
        return value, "money"
    if "." in raw:
        return value, "number"
    if 1900 <= value <= 2100:  # calendar years and fiscal-year labels
        return None
    if value < 1000:  # counts such as "5 quarters" are not evidence claims
        return None
    return value, "number"


def _walk(value, out):
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if value == value and value not in (float("inf"), float("-inf")):
            out.append(float(value))
    elif isinstance(value, dict):
        for item in value.values():
            _walk(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _walk(item, out)


def collect_evidence_numbers(evidence, derived):
    values = []
    for envelope in evidence:
        if envelope.get("status") == "error":
            continue
        _walk(envelope.get("data"), values)
    _walk(derived, values)
    return values


def traceable_value(value, kind, evidence, derived):
    """One-number check used by the summarizer before a finding reaches the writer."""
    values = collect_evidence_numbers(evidence, derived)
    return (_matches_number(value, values, percent=(kind == "percent"))
            or _matches_pair_arithmetic(value, values, kind))


def _close(token, reference, *, percent=False):
    if percent:
        return abs(token - reference) <= max(0.06, 0.005 * abs(reference))
    return abs(token - reference) <= max(0.005, 0.005 * abs(reference))


def _matches_number(token, values, *, percent=False):
    # A figure may be written with the unit folded into prose ("total debt fell
    # from 111.088 billion to 106.629, 98.657 and 80.111 billion"), so compare
    # against scaled versions of every evidence number as well.
    for value in values:
        for scaled in (value, -value, value * 100, value / 100,
                       value / 1e3, value / 1e6, value / 1e9, value / 1e12):
            if _close(token, scaled, percent=percent):
                return True
    return False


def _matches_money_difference(token, values):
    """Allow a money figure that is the rounded difference of two evidence values.

    The writer may say "debt fell by roughly 31 billion" when the evidence holds
    111.088 and 80.111 billion. Only a pairwise difference is accepted, so an
    arbitrary derived figure still fails.
    """
    magnitude = abs(token)
    if magnitude < 1e6:
        return False
    ordered = sorted({abs(value) for value in values if value})
    tolerance = max(0.005, 0.005 * magnitude)
    for base in ordered:
        for target in (base - magnitude, base + magnitude):
            index = bisect.bisect_left(ordered, target - tolerance)
            if index < len(ordered) and ordered[index] <= target + tolerance:
                return True
    return False


def _matches_pair_arithmetic(token, values, kind):
    """Percentage changes, ratios and money differences of two evidence numbers.

    Money claims get no percentage or ratio allowance, but a difference is
    accepted because the writer is allowed to subtract one cited figure from
    another and round the result in prose.
    """
    if kind == "money":
        return _matches_money_difference(token, values)
    for left in values:
        for right in values:
            if not right:
                continue
            # "1.10x" is a plain ratio of two reported figures, not a percentage.
            if abs(token) < 100 and _close(token, left / right):
                return True
            if _close(token, left / right * 100, percent=True):
                return True
            if _close(token, (left / right - 1) * 100, percent=True):
                return True
            if (abs(token) < 1000 and abs(left) < 1e4 and abs(right) < 1e4
                    and abs(token - abs(left - right)) <= 0.05):
                return True
    return False


def metric_key(metric):
    """Normalise a metric label so 'Total Revenue' and 'total_revenue' agree."""
    return re.sub(r"[\s\-]+", "_", str(metric).strip().lower())


def build_metric_index(evidence, derived):
    """Map (statement, period_end, metric) to the value the evidence reports."""
    index = {}
    for envelope in evidence:
        if envelope.get("status") == "error":
            continue
        blocks = (envelope.get("data") or {}).get("statements") or {}
        for block_name, block in blocks.items():
            for period in block.get("periods") or []:
                period_end = period.get("period_end")
                for metric, cell in (period.get("metrics") or {}).items():
                    if isinstance(cell, dict):
                        index[(block_name, period_end, metric_key(metric))] = cell.get("value")
    for period in derived.get("periods") or []:
        period_end = period.get("period_end")
        for metric, cell in (period.get("metrics") or {}).items():
            if isinstance(cell, dict):
                index[("derived", period_end, metric_key(metric))] = cell.get("value")
    return index


def values_agree(left, right):
    """Compare two figures that are already in the same unit and scale."""
    try:
        return _close(float(left), float(right))
    except (TypeError, ValueError):
        return False


_SCALES = (1e3, 1e6, 1e9, 1e12)


def _same_figure(reported, expected):
    """True when two figures differ only by a thousands/millions presentation.

    The statements report absolute dollars, while the summarizer often writes the
    same figure in billions (96221000000.0 becomes 96.221). Capex may also lose
    its negative sign when cited as a magnitude.
    """
    if expected is None:
        return False
    for scale in (1, *_SCALES):
        for left, right in ((expected * scale, reported), (expected / scale, reported),
                            (abs(expected) * scale, abs(reported)),
                            (abs(expected) / scale, abs(reported))):
            if values_agree(right, left):
                return True
    return False


def match_statement_finding(index, source, metric, period_end, value):
    """Resolve a finding against the statement index.

    Returns (canonical_metric, expected_value, problem). A value that belongs to
    another period, or to a different metric in the same period, is rejected so
    the summarizer cannot mislabel a true number.
    """
    key = metric_key(metric)
    expected = index.get((source, period_end, key))
    if expected is not None:
        if not _same_figure(value, expected):
            return key, expected, (
                f"'{metric}' is {value} but the {source} reports {expected} "
                f"for {period_end}"
            )
        return key, expected, None
    # The label may differ from the evidence's stable name; accept it only when
    # exactly one metric in that statement and period carries this value.
    matches = [
        (name, cell_value)
        for (block, period, name), cell_value in index.items()
        if block == source and period == period_end and cell_value is not None
        and _same_figure(value, cell_value)
    ]
    if len(matches) == 1:
        return matches[0][0], matches[0][1], None
    return key, None, f"'{metric}' is not reported by {source} for {period_end}"


_CITATION = re.compile(r"\[(F\d+)\]")
_SENTENCE_END = re.compile(r"[.!?](?=\s)|\n")


def _sentence_bounds(text, pos):
    start = 0
    for boundary in _SENTENCE_END.finditer(text, 0, pos):
        start = boundary.end()
    tail = _SENTENCE_END.search(text, pos)
    return start, (tail.start() if tail else len(text))


def _figure_matches(token, kind, value, unit):
    if value is None:
        return False
    percent = kind == "percent" or unit == "percent"
    if _matches_number(float(token), [float(value)], percent=percent):
        return True
    # Ratios are written at the display precision the derived block supplies
    # (0.7147 becomes 0.71), so accept the rounded forms as well.
    for digits in (0, 1, 2):
        if _close(float(token), round(float(value), digits), percent=percent):
            return True
    return False


def _figure_in_text(text, value, unit):
    for match in _TOKEN.finditer(text):
        candidate = _candidate(match)
        if candidate and _figure_matches(candidate[0], candidate[1], value, unit):
            return True
    return False


def _metric_variant_matches(finding, token, kind, index):
    """True when the figure is this same metric in another period.

    A year-on-year comparison legitimately quotes last year's value next to this
    year's finding, so the period may differ as long as the metric is unchanged.
    """
    if not index:
        return False
    source = str(finding.get("source") or "")
    metric = metric_key(str(finding.get("metric") or ""))
    variants = [
        abs(float(cell)) for (block, _, name), cell in index.items()
        if name == metric and cell is not None and block == source
    ]
    return _matches_number(float(token), variants, percent=(kind == "percent"))


def check_finding_citations(report, findings, values=None, index=None):
    """Each [F#] must sit beside the figure that the finding actually reports.

    ``values`` is the full evidence number list; when supplied, a figure that is
    untraceable in its own right is left to _check_numbers instead of being
    reported twice.
    """
    entries = [
        item for item in (findings or {}).get("findings") or []
        if isinstance(item, dict) and item.get("id")
    ]
    items = {item["id"]: item for item in entries}
    finding_values = [
        float(item["value"]) for item in entries
        if isinstance(item.get("value"), (int, float))
    ]
    problems = []
    for match in _CITATION.finditer(report):
        finding = items.get(match.group(1))
        if finding is None:
            continue  # already reported by _check_finding_refs

        line_start = report.rfind("\n", 0, match.start()) + 1
        line_end = report.find("\n", match.start())
        line = report[line_start:line_end if line_end != -1 else len(report)]
        if line.lstrip().startswith("|"):
            continue  # table rows are covered by the findings block

        start, end = _sentence_bounds(report, match.start())
        before = report[start:match.start()]
        numbers = []
        for token_match in _TOKEN.finditer(before):
            candidate = _candidate(token_match)
            if candidate is not None:
                numbers.append((candidate, token_match.group(0)))
        if not numbers and start > 0:
            # An abbreviation may have split the sentence; look a little further back.
            window = report[max(0, start - 200):start]
            for token_match in _TOKEN.finditer(window):
                candidate = _candidate(token_match)
                if candidate is not None:
                    numbers.append((candidate, token_match.group(0)))

        unit = str(finding.get("unit") or "number")
        value = finding.get("value")
        if numbers:
            (token, kind), written = numbers[-1]
            if _figure_matches(token, kind, value, unit):
                continue
            if _metric_variant_matches(finding, token, kind, index):
                continue
            # A percentage change, ratio or difference derived from cited figures.
            if _matches_pair_arithmetic(token, finding_values, kind):
                continue
            # A growth rate or ratio worked out from evidence figures.
            if values is not None and _matches_pair_arithmetic(token, values, kind):
                continue
            # A figure that is untraceable on its own is already reported above.
            if values is not None and not (
                _matches_number(token, values, percent=(kind == "percent"))
                or _matches_pair_arithmetic(token, values, kind)
            ):
                continue
        # A difference or percentage change legitimately follows a citation; accept
        # it when the finding's own value is quoted in the same sentence.
        if _figure_in_text(report[start:end], value, unit):
            continue

        if numbers:
            problems.append(
                f"finding [{finding['id']}] reports {finding.get('metric')} = {value} "
                f"({finding.get('period_end')}), but the figure beside it is "
                f"'{numbers[-1][1]}'."
            )
        else:
            problems.append(
                f"finding [{finding['id']}] has no figure beside it; the citation "
                "must follow the number it supports."
            )
    return problems


def _check_numbers(report, values):
    problems = []
    for match in _TOKEN.finditer(report):
        candidate = _candidate(match)
        if candidate is None:
            continue
        token, kind = candidate
        found = (_matches_number(token, values, percent=(kind == "percent"))
                 or _matches_pair_arithmetic(token, values, kind))
        if found:
            continue
        snippet = report[max(0, match.start() - 60):match.end() + 60]
        problems.append(
            f"figure `{match.group(0).strip()}` is not traceable to any tool result: "
            f"…{snippet.strip()}…"
        )
        if len(problems) >= 8:
            break
    return problems


def _check_structure(report):
    problems = []
    for name in cfg.REPORT_SECTIONS:
        if not re.search(rf"^##\s+{re.escape(name)}\s*$", report, re.MULTILINE):
            problems.append(f"missing required section heading: '## {name}'")
    # The writer may render this as a heading or as a bold sub-label.
    heading = re.search(
        r"^\s*(?:#+\s*)?(?:\*\*)?\s*Key uncertainties\s*(?:\*\*)?\s*$",
        report, re.MULTILINE | re.IGNORECASE,
    )
    if not heading:
        problems.append("missing the 'Key uncertainties' list.")
    else:
        bullets = re.findall(r"^\s*[-*]\s+\S", report[heading.end():], re.MULTILINE)
        if len(bullets) < 3:
            problems.append(f"'Key uncertainties' has {len(bullets)} item(s); at least 3 are required.")
    return problems


def _check_finding_refs(report, findings):
    """Every [F#] in the draft must exist, and findings should actually be cited."""
    items = (findings or {}).get("findings") or []
    ids = {item.get("id") for item in items if isinstance(item, dict) and item.get("id")}
    refs = set(re.findall(r"\[(F\d+)\]", report))
    unknown = sorted(refs - ids)
    problems = [f"finding reference `[{item}]` does not exist in the findings block"
                for item in unknown]
    warnings = []
    if ids and not refs:
        warnings.append("The draft cites no finding ids; every numeric sentence should cite one.")
    return problems, warnings


def verify_report(report, evidence, derived, findings=None, *, market_summary=None):
    """Return {'blocking': [...], 'warnings': [...]}; blocking items trigger one rewrite."""
    values = collect_evidence_numbers(evidence, derived)
    if market_summary is None:
        price = next((entry for entry in evidence if entry.get("tool") == "get_price_history"), None)
        market_summary = market_paragraph(price)
    market_sections = list(_MARKET_SECTION.finditer(report))
    market_ok = (len(market_sections) == 1 and
                 market_sections[0]["body"].split() == market_summary.split())
    # The canonical paragraph is checked in full, including dates, sign, units
    # and citation. Apply the looser numeric scan to the model-written text.
    numeric_text = _MARKET_SECTION.sub("", report) if market_ok else report
    blocking = _check_numbers(numeric_text, values)
    if not market_ok:
        blocking.append("The price and volume section must contain the verified market summary: "
                        + market_summary)
    advice = _ADVICE.search(report)
    if advice:
        blocking.append(f"investment-advice wording is not allowed: '{advice.group(0)}'")
    blocking.extend(_check_structure(report))
    ref_problems, ref_warnings = _check_finding_refs(report, findings)
    blocking.extend(ref_problems)
    blocking.extend(check_finding_citations(
        report, findings, values, build_metric_index(evidence, derived),
    ))
    warnings = list(ref_warnings)
    if len(report.split()) < 1200:
        warnings.append("The draft is shorter than 1200 words; check that every section is substantive.")
    return {"blocking": blocking, "warnings": warnings}
