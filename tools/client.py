"""Tools v0.2: provider-neutral callable tools, without any LLM request.

Workflow entry point:
    client = ToolClient()
    result = client.call_tool('get_company_profile', {'symbol': 'AAPL'})
"""

from dataclasses import dataclass
from datetime import date, datetime, timezone
from html import unescape
import hashlib
import json
import math
from pathlib import Path
import re
import uuid

from jsonschema import Draft202012Validator
import pandas as pd

from paths import ROOT
from tools.derived import (
    FINDING_SPECS,
    FindingSpec,
    assemble,
    derive_financial,
    derive_market,
    event_patch,
    finding_limit,
    lookup_metric,
    merge_derived,
    relative_patch,
    save_derived,
)
from tools.market_data import resolve_company, summarize_prices

SCHEMA_VERSION = "0.2"
TOOL_SPECS = json.loads((ROOT / "tool_specs.json").read_text(encoding="utf-8"))
SPECS = {spec["name"]: spec for spec in TOOL_SPECS}

# One registry for every tool. Each entry answers four independent questions:
# does it need a ticker, is its result kept for later tools, must the pipeline
# compute it, and does it take a validated date range. Every flag defaults to
# False, so a new tool opts into only what it actually needs.
@dataclass(frozen=True)
class ToolEntry:
    handler: str                 # method name on ToolClient
    provider: bool = False       # needs a ticker and a provider run folder
    evidence: bool = False       # keep the result in _evidence for later tools
    compute: bool = False        # the pipeline computes it after the prefetch
    date_range: bool = False     # validate start/end before any request


TOOL_ENTRIES = {
    "get_company_profile": ToolEntry("_profile", provider=True, evidence=True),
    "get_financial_statements": ToolEntry("_financials", provider=True, evidence=True),
    "get_price_history": ToolEntry("_price", provider=True, evidence=True, date_range=True),
    "get_sec_filings": ToolEntry("_sec_filings", provider=True, evidence=True),
    "get_filing_section": ToolEntry("_filing_section", provider=True),
    "compute_financial_metrics": ToolEntry("_compute_financial", compute=True),
    "compute_market_metrics": ToolEntry("_compute_market", compute=True),
    "compute_relative_performance": ToolEntry(
        "_compute_relative", provider=True, compute=True, date_range=True),
    "compute_event_windows": ToolEntry("_compute_events", provider=True, compute=True),
}

COMPUTE_TOOLS = tuple(name for name, entry in TOOL_ENTRIES.items() if entry.compute)

# One SPDR sector ETF per provider sector label. A single, transparent benchmark
# keeps the comparison reproducible; it is an arithmetic difference, not a model.
SECTOR_ETFS = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Healthcare": "XLV",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Industrials": "XLI",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Basic Materials": "XLB",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
}

# (stable metric name, provider row candidates, unit type)
STATEMENTS = {
    "income_statement": ("get_income_stmt", [
        ("revenue", ["Total Revenue"], "money"),
        ("gross_profit", ["Gross Profit"], "money"),
        ("operating_income", ["Operating Income"], "money"),
        ("net_income", ["Net Income"], "money"),
        ("diluted_eps", ["Diluted EPS"], "per_share"),
    ]),
    "balance_sheet": ("get_balance_sheet", [
        ("total_assets", ["Total Assets"], "money"),
        ("total_liabilities", ["Total Liabilities Net Minority Interest"], "money"),
        ("stockholders_equity", ["Stockholders Equity"], "money"),
        ("cash_and_short_term_investments", ["Cash Cash Equivalents And Short Term Investments"], "money"),
        ("total_debt", ["Total Debt"], "money"),
    ]),
    "cash_flow": ("get_cash_flow", [
        ("operating_cash_flow", ["Operating Cash Flow"], "money"),
        ("capital_expenditure", ["Capital Expenditure"], "money"),
        ("free_cash_flow", ["Free Cash Flow"], "money"),
    ]),
}

# Sections this pipeline can locate in a filing. The Item number is optional: it
# is a useful signal but not the locator, because wording changes between filers.
FILING_SECTIONS = {
    ("10-K", "mda"): r"(?:item\s*7\s*\.?\s*)?management['’]?s\s+discussion\s+and\s+analysis",
    ("10-Q", "mda"): r"(?:item\s*2\s*\.?\s*)?management['’]?s\s+discussion\s+and\s+analysis",
    ("10-K", "risk_factors"): r"(?:item\s*1a\s*\.?\s*)?risk\s+factors",
    ("10-Q", "risk_factors"): (
        r"(?:part\s+ii\s*[-–—:,]?\s*)?(?:item\s*1a\s*\.?\s*)?risk\s+factors"
    ),
    ("10-K", "liquidity"): r"liquidity\s+and\s+capital\s+resources",
    ("10-Q", "liquidity"): r"liquidity\s+and\s+capital\s+resources",
    ("10-K", "segments"): r"segment\s+(information|results|operating\s+performance|reporting)",
    ("10-Q", "segments"): r"segment\s+(information|results|operating\s+performance|reporting)",
}

# Where the selected section stops. The end marker must look like a heading, not
# like a cross-reference such as "read in conjunction with Item 8".
SECTION_ENDINGS = {
    ("10-K", "mda"): (
        r"item\s*7a\.?\s*(?:quantitative|qualitative)|item\s*8\.?\s*financial\s+statements"
    ),
    ("10-K", "risk_factors"): r"item\s*1b\.?\s*(?:unresolved|staff)|item\s*2\.?\s*properties",
    ("10-Q", "mda"): r"item\s*3\.?\s*quantitative|item\s*4\.?\s*controls",
    ("10-Q", "risk_factors"): r"item\s*2\.?\s*unregistered|item\s*3\.?\s*defaults",
    ("10-K", "liquidity"): (
        r"critical\s+accounting\s+(?:policies|estimates)"
        r"|item\s*7a\.?\s*(?:quantitative|qualitative)"
    ),
    ("10-Q", "liquidity"): (
        r"critical\s+accounting\s+(?:policies|estimates)"
        r"|item\s*3\.?\s*(?:quantitative|defaults)|item\s*4\.?\s*controls"
    ),
    ("10-K", "segments"): (
        r"liquidity\s+and\s+capital\s+resources"
        r"|item\s*7a\.?\s*(?:quantitative|qualitative)"
    ),
    ("10-Q", "segments"): (
        r"liquidity\s+and\s+capital\s+resources|item\s*3\.?\s*(?:quantitative|defaults)"
    ),
}

# Sub-headings that normally appear inside the real section rather than in the
# table of contents or a cross-reference.
SECTION_SIGNALS = {
    "mda": ("results of operations", "liquidity and capital resources", "critical accounting"),
    "risk_factors": ("risk factors", "we face", "could adversely", "our business"),
    "liquidity": ("cash and cash equivalents", "capital expenditures", "contractual obligations"),
    "segments": ("segment", "revenue", "gross margin"),
}

_NEXT_ITEM_HEADING = re.compile(r"\bitem\s+\d+[a-z]?\s*\.", re.IGNORECASE)
_HEADING_PREFIX = re.compile(
    r"(?:see|refer to|described in|included in|discussed in)\s*$", re.IGNORECASE,
)


def _clean_filing_html(raw_html):
    """Flatten a filing to text, removing the inline-XBRL block first."""
    text = re.sub(r"<script\b.*?</script>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<style\b.*?</style>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    # Inline XBRL keeps context ids and taxonomy URLs in a hidden header. Stripping
    # tags alone would leave that machine metadata as the first 6000 characters.
    text = re.sub(r"<ix:header\b.*?</ix:header>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<ix:hidden\b.*?</ix:hidden>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _is_heading_context(text, pos):
    """False when the match is a cross-reference such as 'see Item 7A'."""
    before = text[max(0, pos - 120):pos]
    return _HEADING_PREFIX.search(before) is None


def _score_candidate(text, match, end, form_type, section):
    heading = match.group(0)
    body = text[match.end():end]
    window = body[:3000].lower()
    score = 0

    # An Item number is a strong signal, but the heading text alone is enough.
    if re.search(r"item\s*\d+[a-z]?\s*\.", heading, re.IGNORECASE):
        score += 2

    # Table-of-contents entries are followed by the next Item almost immediately.
    if re.search(r"item\s+\d+[a-z]?\s*\.", body[:400], re.IGNORECASE):
        score -= 5

    # A heading quoted inside a sentence ("... found in 'Management's Discussion...'")
    # is a cross-reference, not the section itself.
    before = text[max(0, match.start() - 80):match.start()].rstrip()
    if before.endswith(('"', "“", "”", "'")):
        score -= 4

    if len(body) >= 2000:
        score += 2

    hits = sum(1 for signal in SECTION_SIGNALS[section] if signal in window)
    score += min(hits, 3) * 2

    # In a 10-Q, risk factors belong to Part II rather than Part I.
    if section == "risk_factors" and form_type == "10-Q":
        before = text[max(0, match.start() - 1500):match.start()].lower()
        if "part ii" in before:
            score += 3

    # The first 5% of a filing is usually the cover page and table of contents.
    if match.start() < len(text) * 0.05:
        score -= 2

    return score


def _extract_filing_section(text, form_type, section, max_chars):
    """Pick the best heading match and return its body; None when not found."""
    pattern = re.compile(FILING_SECTIONS[(form_type, section)], re.IGNORECASE)
    ending = SECTION_ENDINGS.get((form_type, section))
    candidates = []

    for match in pattern.finditer(text):
        if not _is_heading_context(text, match.start()):
            continue

        natural_end = len(text)
        found_end = False
        if ending:
            for end_match in re.finditer(ending, text[match.end():], re.IGNORECASE):
                pos = match.end() + end_match.start()
                if _is_heading_context(text, pos):
                    natural_end = pos
                    found_end = True
                    break
        if not found_end and not ending:
            next_heading = _NEXT_ITEM_HEADING.search(text, match.end())
            if next_heading:
                natural_end = next_heading.start()

        end = min(natural_end, match.start() + max_chars)
        if end - match.start() < 200:
            continue

        candidates.append({
            "section_title": match.group(0).strip(),
            "text": text[match.start():end].strip(),
            "char_range": [match.start(), end],
            "truncated": natural_end > end,
            "score": _score_candidate(text, match, end, form_type, section),
        })

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (item["score"], item["char_range"][1] - item["char_range"][0]),
        reverse=True,
    )
    best = candidates[0]
    best["confidence"] = "high" if best["score"] >= 6 else "medium" if best["score"] >= 3 else "low"
    best["candidates"] = [
        {"title": item["section_title"], "score": item["score"],
         "start": item["char_range"][0]}
        for item in candidates[:3]
    ]
    return best


class DataUnavailable(Exception):
    """The provider returned no usable data."""


class EvidenceStorageError(Exception):
    """Evidence could not be saved; this is not a provider/network failure."""


def number(value):
    """JSON has null, but not NaN or infinity. Preserve a genuine zero."""
    if value is None or isinstance(value, bool):
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, float):
        return number(value)
    if hasattr(value, "item"):
        return json_safe(value.item())
    return str(value)


class ToolClient:
    """One client per run. Output paths are relative to output_dir.

    ticker_factory/demo are application-controlled dependency injection,
    never arguments that an LLM can supply.
    """

    def __init__(self, output_dir=None, *, ticker_factory=None, demo=False):
        self.output_dir = Path(output_dir or ROOT / "data" / "tools_v02").resolve()
        self._factory = ticker_factory
        self.demo = bool(demo)
        self._info_cache = {}
        self._info_retrieved = {}
        self._symbol = None
        # First successful fetch of each evidence tool, kept for local tools.
        self._evidence = {}
        # The bars behind the first price fetch, used to attach filing events.
        self._price_table = None
        # Resolved once so a typo in TOOL_ENTRIES fails at construction time.
        self._handlers = {name: getattr(self, entry.handler)
                          for name, entry in TOOL_ENTRIES.items()}

    def _ticker(self, symbol):
        if self._factory is None:
            import yfinance as yf
            cache = ROOT / ".cache" / "yfinance"
            cache.mkdir(parents=True, exist_ok=True)
            yf.set_tz_cache_location(str(cache))
            return yf.Ticker(symbol)
        return self._factory(symbol)

    def _info(self, symbol, ticker):
        # Cache only within this client's run, not as a durable historical record.
        if symbol not in self._info_cache:
            info = ticker.get_info()
            if not isinstance(info, dict) or not info:
                raise DataUnavailable("Yahoo returned no company profile.")
            self._info_cache[symbol] = info
            self._info_retrieved[symbol] = datetime.now(timezone.utc).isoformat()
        return self._info_cache[symbol]

    def call_tool(self, name, arguments):
        """Validate, dispatch, save evidence and always return a JSON-safe envelope."""
        result = {
            "schema_version": SCHEMA_VERSION, "tool": name,
            "status": "error", "symbol": None,
            "data": None, "sources": [], "warnings": [], "error": None,
            "artifacts": [],
            "data_kind": "synthetic_demo" if self.demo else "provider_snapshot",
        }
        stage = "validation"
        context = None
        try:
            entry = TOOL_ENTRIES.get(name)
            if name not in SPECS or entry is None:
                return self._error(result, "UNKNOWN_TOOL", "The tool name is not on the allow list.")
            errors = list(Draft202012Validator(SPECS[name]["parameters"]).iter_errors(arguments))
            if errors:
                return self._error(result, "INVALID_ARGUMENTS", "Arguments do not match tool_specs.json; check required fields, types, ranges and extra parameters.")
            if not entry.provider:
                # Computed from this run's evidence: no ticker, no run folder.
                stage = "storage"
                data, sources, warnings, partial, error = self._handlers[name](
                    None, arguments, None)
                result.update(symbol=self._symbol, data=data, sources=sources,
                              warnings=warnings, error=error,
                              data_kind="computed_from_evidence",
                              status="error" if error else ("partial" if partial else "ok"))
                result["artifacts"].extend(source["raw_path"] for source in sources)
                return json_safe(result)
            company = resolve_company(arguments["symbol"])
            if company["course_symbol"] != self._symbol:
                # One client may serve several companies in a single process; the
                # ratios must never be computed from the previous company's data.
                self._evidence = {}
                self._price_table = None
            arguments = dict(arguments)
            if "periods" in arguments:
                # JSON Schema also accepts 2.0 as an integer; Python slicing needs int.
                arguments["periods"] = int(arguments["periods"])
            result["symbol"] = company["course_symbol"]
            # Validate dates before making any provider request or creating a run folder.
            if entry.date_range:
                start = date.fromisoformat(arguments["start"])
                end = date.fromisoformat(arguments["end"])
                if start >= end:
                    raise ValueError("start must be earlier than end; end is excluded from the result.")
                if (end - start).days > 3660:
                    raise ValueError("One price-history request covers at most 3660 days.")
            stage = "provider"
            ticker = self._ticker(company["yahoo_symbol"])
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:8]
            context = {
                "relative_dir": Path(company["course_symbol"]) / name / stamp,
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "company": company,
            }
            data, sources, warnings, partial, *extra = self._handlers[name](
                ticker, arguments, context)
            error = extra[0] if extra else None
            result.update(data=data, sources=sources, warnings=warnings, error=error,
                          status="error" if error else ("partial" if partial else "ok"))
            self._symbol = company["course_symbol"]
            if entry.evidence:
                # First fetch wins: the pipeline fetches with the planner's range
                # before the model runs, so a later model call cannot move it.
                self._evidence.setdefault(name, {
                    "tool": name, "status": result["status"],
                    "symbol": result["symbol"], "data": data,
                    "sources": sources, "warnings": warnings,
                })
            if self.demo:
                result["warnings"].insert(0, "Entirely synthetic teaching data; it must not be used for conclusions about any real company.")
            for source in sources:
                result["artifacts"].append(source["raw_path"])
            stage = "storage"
            result_path = context["relative_dir"] / "result.json"
            result["artifacts"].append(result_path.as_posix())
            self._write_json(result_path, result)
            return json_safe(result)
        except (ValueError, TypeError) as exc:
            if stage == "validation":
                return self._error(result, "INVALID_ARGUMENTS", str(exc))
            return self._error(result, "INVALID_PROVIDER_DATA", "The provider's response could not be parsed reliably.")
        except DataUnavailable as exc:
            return self._error(result, "NO_DATA", str(exc))
        except EvidenceStorageError:
            return self._error(result, "STORAGE_ERROR", "Could not save the evidence file; check the output directory.")
        except OSError:
            if stage == "storage":
                return self._error(result, "STORAGE_ERROR", "Could not save the evidence file; check the output directory.")
            return self._error(result, "UPSTREAM_ERROR", "The data-source request failed; check the network or retry later.", retryable=True)
        except Exception as exc:
            # Do not leak provider request URLs, cookies, credentials or arbitrary exception text.
            return self._error(result, "UPSTREAM_ERROR", f"The tool failed ({type(exc).__name__}); no research conclusion was produced.", retryable=True)

    def _compute_financial(self, ticker, arguments, context):
        """Statement periods and ratios, from the mandatory statement evidence.

        The range is not an argument: the statements were fetched by the pipeline
        with the planner's frequency and period count, and that envelope is what
        this handler reads. The result is a patch that the pipeline merges into
        the run's derived block.
        """
        requested = arguments.get("symbol")
        if requested and self._symbol and requested != self._symbol:
            return None, [], [], False, {
                "code": "INVALID_ARGUMENTS",
                "message": "This tool only serves the company of the current run; the pipeline fixes symbol, so no other company may be specified.",
                "retryable": False,
            }
        financial = derive_financial(list(self._evidence.values()))
        warnings = list(financial["warnings"])
        if financial["status"] == "unavailable":
            # Keep the block (it carries the warning) instead of nulling data.
            return financial, [], warnings, False, {
                "code": "NO_DATA",
                "message": "No usable financial statement evidence has been collected in this run, so financial metrics cannot be computed.",
                "retryable": False,
            }
        sources = []
        if self._symbol:
            sources.append(save_derived(financial, self.output_dir, self._symbol, "derived_financial"))
        return financial, sources, warnings, financial["status"] == "partial", None

    def _compute_market(self, ticker, arguments, context):
        """Price-derived aggregates from the mandatory price evidence.

        The block was already computed by the price tool from the same bars, so
        this handler only surfaces it; no second request is made and no other
        compute tool is consulted.
        """
        requested = arguments.get("symbol")
        if requested and self._symbol and requested != self._symbol:
            return None, [], [], False, {
                "code": "INVALID_ARGUMENTS",
                "message": "This tool only serves the company of the current run; the pipeline fixes symbol, so no other company may be specified.",
                "retryable": False,
            }
        market = ((self._evidence.get("get_price_history") or {}).get("data") or {}).get("market")
        if not isinstance(market, dict):
            market = {
                "status": "unavailable", "window": None, "currency": None,
                "metrics": {}, "events": [], "relative": None,
                "warnings": ["No price evidence in this run; market metrics were not computed."],
            }
        warnings = list(market.get("warnings") or [])
        price = self._evidence.get("get_price_history") or {}
        data = {
            "market": market,
            "inputs": [source["source_id"] for source in price.get("sources") or []
                       if source.get("source_id")],
        }
        sources = []
        if self._symbol:
            sources.append(save_derived(data, self.output_dir, self._symbol, "derived_market"))
        return data, sources, warnings, market.get("status") == "partial", None

    @staticmethod
    def _error(result, code, message, retryable=False):
        result.update(status="error", data=None,
                      error={"code": code, "message": message, "retryable": retryable})
        return json_safe(result)

    def _write_json(self, relative_path, value):
        path = self.output_dir / relative_path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        except OSError as exc:
            raise EvidenceStorageError() from exc
        return path

    def _source(self, context, label, url, raw, *, table=False, parameters=None):
        relative = context["relative_dir"] / (label + (".csv" if table else ".json"))
        path = self.output_dir / relative
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if table:
                dated = label in ("price_history", "sector_benchmark_history")
                raw.to_csv(path, index_label="Date" if dated else "provider_metric")
            else:
                self._write_json(relative, raw)
        except OSError as exc:
            raise EvidenceStorageError() from exc
        import yfinance as yf
        return {
            "source_id": f"{context['company']['course_symbol']}:{context['relative_dir'].name}:{label}",
            "provider": "SYNTHETIC_DEMO" if self.demo else "Yahoo Finance via yfinance",
            "source_url": None if self.demo else url,
            "retrieved_at_utc": context["retrieved_at_utc"],
            "raw_path": relative.as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "parameters": parameters or {},
            "library_version": yf.__version__,
        }

    def _price(self, ticker, args, context):
        table = ticker.history(start=args["start"], end=args["end"], interval="1d",
                               auto_adjust=False, actions=True, keepna=True,
                               timeout=20, raise_errors=True)
        if table is None or table.empty:
            raise DataUnavailable("The price history is empty; an empty result must not be read as a 0% move.")
        table = table.sort_index()
        summary = summarize_prices(table)
        dates = table.index.date
        if (dates < date.fromisoformat(args["start"])).any() or (dates >= date.fromisoformat(args["end"])).any():
            raise ValueError("Provider returned prices outside the requested interval")
        warnings = ["Close is split-adjusted and Adj Close also reflects dividend adjustments; volume is in shares.",
                    "Missing trading days are not filled; if the window includes a session that has not closed yet, the last daily bar may be incomplete."]
        try:
            metadata = ticker.get_history_metadata() or {}
        except Exception:
            metadata = {}
        currency = metadata.get("currency")
        if self._price_table is None:
            # Later model calls may request another window; the derived block and
            # the event windows stay anchored to the range the pipeline fetched.
            self._price_table = table
        if not currency:
            warnings.append("Yahoo did not provide a quote currency; currency is kept as null.")
        source = self._source(context, "price_history",
                              f"https://finance.yahoo.com/quote/{context['company']['yahoo_symbol']}/history/",
                              table.sort_index(), table=True,
                              parameters={**args, "interval": "1d", "auto_adjust": False})
        metadata_source = self._source(context, "history_metadata",
                                       source["source_url"], metadata)
        data = {"summary": {**summary, "currency": currency, "source_id": source["source_id"]},
                "market": derive_market(table, currency),
                "exchange_timezone": metadata.get("exchangeTimezoneName"),
                "requested_start_inclusive": args["start"], "requested_end_exclusive": args["end"]}
        return data, [source, metadata_source], warnings, not bool(currency)

    def _compute_relative(self, ticker, args, context):
        """Excess returns against the sector ETF, fetched here so the tool stands alone."""
        profile = (self._evidence.get("get_company_profile") or {}).get("data") or {}
        sector = profile.get("sector")
        relative = {
            "status": "unavailable",
            "benchmark_symbol": None,
            "benchmark_name": None,
            "basis": ("Excess return is the arithmetic difference between the stock and "
                      "ETF returns in percentage points; it is not beta-adjusted."),
            "windows": {},
        }
        if self.demo:
            warning = "Relative performance is unavailable in demo mode; no ETF request was made."
            return ({"market": {"relative": relative, "warnings": [warning]}},
                    [], [warning], False, None)
        market = ((self._evidence.get("get_price_history") or {}).get("data") or {}).get("market")
        etf = SECTOR_ETFS.get(sector or "")
        if not isinstance(market, dict) or not etf:
            warning = ("Relative performance is unavailable: "
                       + ("no price evidence was collected." if not isinstance(market, dict)
                          else f"no sector ETF is mapped for sector {sector!r}."))
            return ({"market": {"relative": relative, "warnings": [warning]}},
                    [], [warning], False, None)
        etf_ticker = self._ticker(etf)
        table = etf_ticker.history(start=args["start"], end=args["end"], interval="1d",
                                   auto_adjust=False, actions=True, keepna=True,
                                   timeout=20, raise_errors=True)
        if table is None or table.empty:
            raise DataUnavailable(f"{etf} returned no usable price history.")
        table = table.sort_index()
        dates = table.index.date
        if (dates < date.fromisoformat(args["start"])).any() or (dates >= date.fromisoformat(args["end"])).any():
            raise ValueError("Provider returned ETF prices outside the requested interval")
        try:
            metadata = etf_ticker.get_history_metadata() or {}
        except Exception:
            metadata = {}
        currency = metadata.get("currency")
        url = f"https://finance.yahoo.com/quote/{etf}/history/"
        source = self._source(context, "sector_benchmark_history", url,
                              table.sort_index(), table=True,
                              parameters={**args, "interval": "1d", "auto_adjust": False,
                                          "benchmark_symbol": etf})
        metadata_source = self._source(context, "sector_benchmark_metadata", url, metadata)
        benchmark_market = derive_market(table, currency)
        patch = relative_patch(market, benchmark_market, etf, f"{sector} sector ETF")
        warnings = [f"The benchmark is the single SPDR sector ETF {etf} for {sector}; "
                    "excess return is an arithmetic difference against the stock, not a beta-adjusted one."]
        warnings.extend(patch.get("warnings") or [])
        if not currency:
            warnings.append("Yahoo did not provide the ETF quote currency; it is kept as null.")
        data = {
            "market": patch,
            "inputs": [item["source_id"] for item in (source, metadata_source)
                       if item.get("source_id")],
        }
        sources = [source, metadata_source,
                   save_derived(data, self.output_dir, context["company"]["course_symbol"],
                                "derived_relative")]
        return data, sources, warnings, not bool(currency), None

    def _compute_events(self, ticker, args, context):
        """SEC filing windows from the mandatory price bars and a filing index fetched here."""
        symbol = context["company"]["course_symbol"]
        if self.demo:
            warning = "Event windows are unavailable in demo mode; no SEC request was made."
            return ({"market": {"events": [], "warnings": [warning]}},
                    [], [warning], False, None)
        table = self._price_table
        if table is None or table.empty or not {"Adj Close", "Volume"}.issubset(table.columns):
            warning = "Event windows are unavailable: no usable price history was collected."
            return ({"market": {"events": [], "warnings": [warning]}},
                    [], [warning], False, None)
        rows, filings = [], []
        for filing in getattr(ticker, "sec_filings", None) or []:
            if not isinstance(filing, dict):
                continue
            form = filing.get("type")
            day = str(filing.get("date") or "")[:10]
            if form not in ("10-K", "10-Q") or not day:
                continue
            rows.append({"form_type": form, "filing_date": day,
                         "accession_number": filing.get("accession_number"),
                         "exhibits": filing.get("exhibits")})
            filings.append({"date": day, "form_type": form})
        index_source = self._source(
            context, "sec_filings_index_events",
            f"https://finance.yahoo.com/quote/{context['company']['yahoo_symbol']}/sec-filings/",
            {"filings": rows})
        dates = [stamp.date() for stamp in table.index]
        adjusted = [float(value) for value in table["Adj Close"]]
        volume = [float(value) for value in table["Volume"]]
        patch = event_patch(dates, adjusted, volume, filings)
        warnings = list(patch.get("warnings") or [])
        data = {"market": patch}
        sources = [index_source, save_derived(data, self.output_dir, symbol, "derived_events")]
        return data, sources, warnings, False, None

    def _profile(self, ticker, args, context):
        symbol = context["company"]["yahoo_symbol"]
        info = self._info(symbol, ticker)
        source = self._source(context, "company_info", f"https://finance.yahoo.com/quote/{symbol}/", info)
        source["retrieved_at_utc"] = self._info_retrieved[symbol]
        text_fields = {
            "company_name": "longName", "sector": "sector", "industry": "industry",
            "country": "country", "website": "website", "exchange": "exchange",
            "quote_currency": "currency", "financial_currency": "financialCurrency",
        }
        data = {name: info.get(key) for name, key in text_fields.items()}
        data["business_summary"] = (info.get("longBusinessSummary") or "")[:6000] or None
        numeric_fields = {"market_cap": "marketCap", "current_price": "currentPrice",
                          "trailing_pe": "trailingPE", "forward_pe": "forwardPE",
                          "price_to_book": "priceToBook", "beta": "beta"}
        data["valuation_snapshot"] = {name: number(info.get(key)) for name, key in numeric_fields.items()}
        data["source_fields"] = {**text_fields, "business_summary": "longBusinessSummary", **numeric_fields}
        data.update(source_id=source["source_id"],
                    snapshot_at_utc=source["retrieved_at_utc"],
                    historical_as_of_supported=False)
        warnings = ["This is a current snapshot, not point-in-time history, and it says nothing about whether the valuation is reasonable.",
                    "trailing/forward PE keep the vendor's field definitions; missing metrics are kept as null."]
        missing = [key for key in ("company_name", "quote_currency") if not data[key]]
        if missing:
            warnings.append("Profile is missing key fields: " + ", ".join(missing))
        return data, [source], warnings, bool(missing)

    def _financials(self, ticker, args, context):
        symbol = context["company"]["yahoo_symbol"]
        freq = "yearly" if args["frequency"] == "annual" else "quarterly"
        warnings = [
            "Yahoo statements are the vendor's current version and may include restatements; historical as-of filtering is not supported.",
            "period_end comes from vendor column labels and still needs to be checked against the original filing for the exact fiscal period.",
            "Period start, filing date and fiscal-quarter names are not reliably provided by this interface, so they are kept as null; fill them from the SEC/IR original.",
            "Quarterly cash-flow figures still need to be verified against the original filing; accumulated values are not converted into single quarters automatically.",
            "Amounts stay in the vendor's base currency unit and are not divided by millions; EPS is in reporting currency per share. CapEx keeps its original sign.",
        ]
        sources = []
        try:
            info = self._info(symbol, ticker)
            currency = info.get("financialCurrency")
            # Save only the currency fields here. The full profile already has its
            # own evidence file; writing it again under this label duplicated the
            # artifact byte for byte and left the label describing the wrong thing.
            currency_evidence = {"symbol": symbol, "financialCurrency": currency,
                                 "currency": info.get("currency")}
            currency_source = self._source(context, "financial_currency_info",
                                           f"https://finance.yahoo.com/quote/{symbol}/financials/",
                                           currency_evidence)
            sources.append(currency_source)
            currency_source["retrieved_at_utc"] = self._info_retrieved[symbol]
        except EvidenceStorageError:
            raise
        except Exception:
            currency = None
        partial = not bool(currency)
        if not currency:
            warnings.append("No reporting currency was retrieved; it is kept as null, and the quote currency cannot stand in for it.")
        statements = {}
        available = 0
        for statement, (method, metrics) in STATEMENTS.items():
            statement_url = {"income_statement": "financials", "balance_sheet": "balance-sheet", "cash_flow": "cash-flow"}[statement]
            try:
                table = getattr(ticker, method)(freq=freq)
                if table is None or table.empty:
                    raise DataUnavailable("empty statement")
                if not isinstance(table, pd.DataFrame) or table.index.has_duplicates or table.columns.has_duplicates:
                    raise ValueError("Invalid or duplicate statement rows/columns")
                source = self._source(context, statement,
                                      f"https://finance.yahoo.com/quote/{symbol}/{statement_url}/",
                                      table, table=True, parameters={"frequency": args["frequency"]})
                sources.append(source)
                periods = []
                columns = sorted(table.columns, key=lambda col: pd.Timestamp(col), reverse=True)[:args["periods"]]
                missing = set()
                for column in columns:
                    row = {"period_end": pd.Timestamp(column).date().isoformat(),
                           "period_start": None, "filing_date": None, "fiscal_period_label": None,
                           "period_type": "fiscal_year" if freq == "yearly" else "provider_fiscal_quarter",
                           "currency": currency, "source_id": source["source_id"], "metrics": {}}
                    for metric, candidates, unit_type in metrics:
                        # pretty=False returns CamelCase; pretty=True uses spaced names.
                        labels = [label for candidate in candidates for label in (candidate, candidate.replace(" ", ""))]
                        source_row = next((candidate for candidate in labels if candidate in table.index), None)
                        value = number(table.at[source_row, column]) if source_row else None
                        if value is None:
                            missing.add(metric)
                        unit = currency if unit_type == "money" else (f"{currency}/share" if currency else None)
                        row["metrics"][metric] = {"value": value, "unit": unit,
                                                  "source_row": source_row,
                                                  "source_column": pd.Timestamp(column).date().isoformat()}
                    periods.append(row)
                if not any(metric["value"] is not None for row in periods for metric in row["metrics"].values()):
                    raise DataUnavailable("no usable selected metrics")
                statements[statement] = {"status": "ok", "periods": periods}
                available += 1
                if missing:
                    partial = True
                    warnings.append(f"{statement} is missing metrics in some periods: " + ", ".join(sorted(missing)))
                if len(periods) < args["periods"]:
                    partial = True
                    # Do not carry the pre-reconciliation request count into the
                    # model view; it contradicts the period count the graph uses.
                    warnings.append(
                        f"{statement} returned {len(periods)} periods with reported data; "
                        "columns without any reported value were dropped."
                    )
            except EvidenceStorageError:
                raise
            except Exception as exc:
                partial = True
                statements[statement] = {"status": "unavailable", "periods": [],
                                          "error_type": type(exc).__name__}
                warnings.append(f"{statement} returned no usable data; the other statements that were retrieved are kept.")
        if not available:
            raise DataUnavailable("None of the three statements returned usable target metrics.")
        return {"frequency": args["frequency"], "requested_periods": args["periods"],
                "financial_currency": currency, "historical_as_of_supported": False,
                "statements": statements}, sources, warnings, partial
    def _sec_filings(self, ticker, args, context):
        import re
        import urllib.request

        symbol = context["company"]["yahoo_symbol"]
        form_filter = args["form_type"]
        limit = int(args["limit"])
        include_text = bool(args.get("include_text", True))

        raw_filings = getattr(ticker, "sec_filings", None)
        if not raw_filings:
            raise DataUnavailable(f"{symbol} returned no SEC filing records.")

        target_forms = {"10-K", "10-Q"} if form_filter == "ALL" else {form_filter}
        matched = [
            f for f in raw_filings
            if isinstance(f, dict) and f.get("type") in target_forms
        ][:limit]

        if not matched:
            raise DataUnavailable(f"{symbol} has no SEC 10-K/10-Q filings matching {form_filter}.")

        index_source = self._source(
            context,
            "sec_filings_index",
            "https://www.sec.gov/edgar/searchedgar/companysearch",
            matched,
            parameters={"form_type": form_filter, "limit": limit},
        )
        sources = [index_source]
        warnings = []
        partial = False
        filings_out = []

        for idx, item in enumerate(matched):
            exhibits = item.get("exhibits") or {}
            doc_url = exhibits.get(item.get("type")) or item.get("edgarUrl")
            excerpt = None
            if idx == 0 and include_text and doc_url and doc_url.startswith("http"):
                try:
                    req = urllib.request.Request(
                        doc_url,
                        headers={"User-Agent": "HKU-ELEC7082-ResearchAgent student@connect.hku.hk"},
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        html_bytes = resp.read(300_000)
                    raw_html = html_bytes.decode("utf-8", errors="ignore")
                    excerpt = _clean_filing_html(raw_html)[:6000]

                    doc_source = self._source(
                        context,
                        f"sec_{item.get('type')}_excerpt",
                        doc_url,
                        {"url": doc_url, "filing_date": str(item.get("date")), "excerpt": excerpt},
                    )
                    sources.append(doc_source)
                except Exception:
                    partial = True
                    warnings.append(f"The full text of the latest {item.get('type')} could not be downloaded; only filing metadata and the link are kept.")

            filings_out.append({
                "form_type": item.get("type"),
                "filing_date": str(item.get("date")) if item.get("date") else None,
                "report_date": str(item.get("reportDate")) if item.get("reportDate") else None,
                "title": item.get("title"),
                "edgar_url": doc_url,
                "text_excerpt": excerpt,
                "source_id": index_source["source_id"],
            })

        data = {
            "symbol": context["company"]["course_symbol"],
            "form_filter": form_filter,
            "filings": filings_out,
        }
        return data, sources, warnings, partial

    def _filing_section(self, ticker, args, context):
        """Return one section of the latest filing, with its official URL."""
        import urllib.request

        symbol = context["company"]["yahoo_symbol"]
        form_type = args["form_type"]
        section = args["section"]
        max_chars = int(args.get("max_chars") or 12000)

        raw_filings = getattr(ticker, "sec_filings", None)
        if not raw_filings:
            raise DataUnavailable(f"{symbol} returned no SEC filing records.")
        matched = [item for item in raw_filings
                   if isinstance(item, dict)
                   and item.get("type") in (form_type, f"{form_type}/A")]
        if not matched:
            raise DataUnavailable(f"{symbol} has no {form_type} filings.")
        item = matched[0]
        actual_form = item.get("type") or form_type
        url = ((item.get("exhibits") or {}).get(actual_form)
               or (item.get("exhibits") or {}).get(form_type)
               or item.get("edgarUrl"))
        if not (url and url.startswith("http")):
            raise DataUnavailable(f"The {form_type} filing has no downloadable original document link.")

        request = urllib.request.Request(
            url,
            headers={"User-Agent": "HKU-ELEC7082-ResearchAgent student@connect.hku.hk",
                     "Accept-Encoding": "identity"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read(15_000_001)
        download_truncated = len(raw) > 15_000_000
        raw_html = raw[:15_000_000].decode("utf-8", errors="ignore")
        located = _extract_filing_section(
            _clean_filing_html(raw_html), form_type, section, max_chars,
        )
        if located is None:
            raise DataUnavailable(
                f"Could not locate the {section} section in the latest {form_type}; "
                "use get_sec_filings to inspect the filing index, or state in the analysis that this section is unavailable."
            )

        warnings = ["The section text is located by heading and cut from the filing original; it is not the whole document. "
                    "Keep filing_date and the section title when citing it."]
        if located["truncated"]:
            warnings.append(f"The section text was truncated to {max_chars} characters and covers only the start of the section.")
        if download_truncated:
            warnings.append("The filing original exceeded the download limit and was truncated; the section may be incomplete.")
        if located["confidence"] == "low":
            warnings.append(
                f"The location of section `{located['section_title']}` is low confidence; "
                "check the candidate headings and the source range before citing it."
            )

        filing_date = str(item.get("date")) if item.get("date") else None
        source = self._source(context, f"sec_{form_type}_{section}", url, {
            "url": url,
            "filing_date": filing_date,
            "section": section,
            "section_title": located["section_title"],
            "char_range": located["char_range"],
            "confidence": located["confidence"],
            "candidates": located["candidates"],
            "text": located["text"],
        })
        data = {
            "symbol": context["company"]["course_symbol"],
            "form_type": actual_form,
            "section": section,
            "section_title": located["section_title"],
            "filing_date": filing_date,
            "report_date": str(item.get("reportDate")) if item.get("reportDate") else None,
            "url": url,
            "text": located["text"],
            "char_range": located["char_range"],
            "truncated": located["truncated"] or download_truncated,
            "confidence": located["confidence"],
            "source_id": source["source_id"],
        }
        return data, [source], warnings, False


if __name__ == "__main__":
    print(json.dumps(TOOL_SPECS, ensure_ascii=False, indent=2))
