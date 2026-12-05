"""The LangGraph pipeline: plan -> analyst -> summarizer -> writer -> verify -> finalize.

Two levels of control are deliberately kept apart:

* the *graph* fixes the order of the steps, so the same request always follows the
  same pipeline;
* inside the analyst step the *model* decides which tools to call, with which
  arguments and how many times. More tools will be added later and only the
  required ones are fixed (``cfg.REQUIRED_TOOLS``), so the code guarantees that
  floor and leaves everything else to the model.

Two representations of evidence are kept apart as well:

* the *full tool envelope* (schema_version, sha256, artifacts, ...) is the audit
  record and stays in the state and on disk;
* the *model view* is a small projection of that envelope, with provider ids
  replaced by readable labels such as ``income_statement``.
"""

from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from typing import TypedDict

from jsonschema import Draft202012Validator
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from agent import config as cfg
from agent.prompts import (
    ANALYST_PROMPT,
    FINDINGS_SCHEMA,
    METRIC_WHITELIST,
    PLAN_SCHEMA,
    PLANNER_PROMPT,
    SUMMARIZER_FALLBACK_PROMPT,
    SUMMARIZER_PROMPT,
    WRITER_PROMPT,
)
from agent.verify import (
    build_metric_index,
    match_statement_finding,
    metric_key,
    traceable_value,
    verify_report,
)
from tools.client import TOOL_SPECS

DEFAULT_REQUEST = (
    "Assess this company's recent performance and the forward-looking signals "
    "visible in its financial statements and price history."
)
DEFAULT_FOCUS = ["revenue", "operating_income", "net_income", "free_cash_flow", "total_debt"]
DEFAULT_QUESTIONS = [
    "Is revenue growing, and is the growth converting into operating profit?",
    "Is the balance sheet getting stronger or weaker?",
    "Is cash generation consistent with reported earnings?",
]


class ResearchState(TypedDict, total=False):
    """Explicit state: every hand-off between steps is visible here."""

    symbol: str
    request: str
    plan: dict
    evidence: list  # full envelopes, audit record
    sources: list  # deduplicated provenance, rendered into the report appendix
    tool_log: list  # which tools the model chose, with which arguments and status
    warnings: list
    derived: dict  # ratios computed in code from the statement evidence
    analysis: str
    findings: dict  # structured, numbered, evidence-checked claims from the summarizer
    summary: str  # unstructured fallback, used only when findings are unavailable
    report: str
    report_path: str
    verify_attempts: int
    verify_feedback: str
    verify_retry: bool


def build_llm():
    """ChatOpenAI aimed at any OpenAI-compatible endpoint (see agent/config.py)."""
    key = os.environ.get(cfg.API_KEY_ENV)
    if not key:
        raise SystemExit(f"{cfg.API_KEY_ENV} is not set. Set it, or use --dry-run.")
    return ChatOpenAI(
        model=cfg.MODEL,
        api_key=key,
        base_url=cfg.BASE_URL,
        temperature=cfg.TEMPERATURE,
        max_tokens=cfg.MAX_TOKENS,
        timeout=cfg.REQUEST_TIMEOUT,
        max_retries=2,
        # The httpx2 build in this environment raises inside its zstd decoder, so
        # ask the provider for an uncompressed body. Harmless when it is not needed.
        default_headers={"Accept-Encoding": "identity"},
    )


def _message_text(message):
    content = message.content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return content


def _dedupe(items):
    seen, kept = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            kept.append(item)
    return kept


def _price_window(demo):
    if demo:
        return cfg.DEMO_PRICE_WINDOW
    end = date.today()
    return (end - timedelta(days=365 * cfg.LIVE_PRICE_YEARS)).isoformat(), end.isoformat()


def _tool_schemas():
    """tool_specs.json is JSON Schema already, so it maps 1:1 onto OpenAI tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            },
        }
        for spec in TOOL_SPECS
    ]


def _source_label(source_id):
    """'AAPL:20240101T...Z-abc:income_statement' -> 'income_statement'."""
    return source_id.rsplit(":", 1)[-1] if source_id else None


def _slim_profile(data):
    summary = data.get("business_summary")
    return {
        "source_ref": _source_label(data.get("source_id")),
        "company_name": data.get("company_name"),
        "sector": data.get("sector"),
        "industry": data.get("industry"),
        "country": data.get("country"),
        "quote_currency": data.get("quote_currency"),
        "financial_currency": data.get("financial_currency"),
        "business_summary": summary[:1200] if summary else None,
        "valuation_snapshot": data.get("valuation_snapshot"),
        "snapshot_at_utc": data.get("snapshot_at_utc"),
        "historical_as_of_supported": data.get("historical_as_of_supported"),
    }


def _slim_price(data):
    summary = dict(data.get("summary") or {})
    return {
        "source_ref": _source_label(summary.get("source_id")),
        "summary": {key: value for key, value in summary.items() if key != "source_id"},
        "exchange_timezone": data.get("exchange_timezone"),
        "requested_start_inclusive": data.get("requested_start_inclusive"),
        "requested_end_exclusive": data.get("requested_end_exclusive"),
    }


def _slim_financials(data):
    statements = {}
    for name, statement in (data.get("statements") or {}).items():
        periods = []
        for period in statement.get("periods") or []:
            periods.append({
                "period_end": period.get("period_end"),
                "period_type": period.get("period_type"),
                "currency": period.get("currency"),
                "metrics": {
                    metric: {"value": value.get("value"), "unit": value.get("unit")}
                    for metric, value in (period.get("metrics") or {}).items()
                },
                "source_ref": _source_label(period.get("source_id")),
            })
        # A column whose every metric is null carries no information. Hide it from
        # the model view so the analysis describes only the periods it can use; the
        # full envelope stays in the audit record.
        periods = [period for period in periods
                   if any(metric["value"] is not None for metric in period["metrics"].values())]
        statements[name] = {"status": statement.get("status"), "periods": periods}
    return {
        "frequency": data.get("frequency"),
        "financial_currency": data.get("financial_currency"),
        "historical_as_of_supported": data.get("historical_as_of_supported"),
        "statements": statements,
    }


def _usable_periods(envelope):
    """Periods that actually carry a value, income statement first, else any statement."""
    statements = ((envelope or {}).get("data") or {}).get("statements") or {}
    order = ["income_statement"] + [name for name in statements if name != "income_statement"]
    for name in order:
        periods = (statements.get(name) or {}).get("periods") or []
        usable = {
            period.get("period_end") for period in periods
            if period.get("period_end")
            and any((cell or {}).get("value") is not None
                    for cell in (period.get("metrics") or {}).values())
        }
        if usable:
            return len(usable)
    return 0


def _projection(envelope):
    """The model view of one tool result: no hashes, no run folders, readable labels."""
    name = envelope.get("tool")
    if envelope.get("status") == "error":
        return {
            "tool": name,
            "status": "error",
            "error": envelope.get("error"),
        }
    data = envelope.get("data") or {}
    if name == "get_company_profile":
        body = _slim_profile(data)
    elif name == "get_financial_statements":
        body = _slim_financials(data)
    elif name == "get_price_history":
        body = _slim_price(data)
    else:
        body = data
    return {
        "tool": name,
        "status": envelope.get("status"),
        "data_kind": envelope.get("data_kind"),
        "warnings": envelope.get("warnings") or [],
        "data": body,
    }


def _as_json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


_MATERIALITY = {"high": 0, "medium": 1, "low": 2}
_FINDING_KIND = {"percent": "percent", "money": "money", "per_share": "money",
                 "ratio": "number", "count": "number"}
_STATEMENT_SOURCES = ("income_statement", "balance_sheet", "cash_flow")


def _derived_value(derived, metric, period_end):
    """Return (metric cell, period block) from the computed block, or (None, None)."""
    key = metric_key(metric)
    for period in derived.get("periods") or []:
        if period.get("period_end") != period_end:
            continue
        for name, cell in (period.get("metrics") or {}).items():
            if cell and metric_key(name) == key:
                return cell, period
    return None, None


_MARKET_FINDING_ORDER = (
    "price_return_1m", "price_return_3m", "price_return_6m",
    "price_return_12m", "max_drawdown_pct", "mean_volume",
)
_MARKET_HORIZONS = {
    "price_return_1m": "one month",
    "price_return_3m": "three months",
    "price_return_6m": "six months",
    "price_return_12m": "twelve months",
}
_MARKET_HIGH_MATERIALITY = {"price_return_12m", "max_drawdown_pct"}


def _market_metrics(derived):
    return ((derived or {}).get("market") or {}).get("metrics") or {}


def _market_cell(derived, metric):
    """The computed market cell for a metric label, or None."""
    key = metric_key(metric)
    for name, cell in _market_metrics(derived).items():
        if cell and metric_key(name) == key:
            return cell
    return None


def _market_claim(name, cell, market):
    last = (market.get("window") or {}).get("last_session") or "the latest session"
    if name in _MARKET_HORIZONS:
        return (f"Adjusted close returned {cell['display']} over the trailing "
                f"{_MARKET_HORIZONS[name]} to {last}.")
    if name == "max_drawdown_pct":
        return (f"Maximum peak-to-trough drawdown was {cell['display']} between "
                f"{cell.get('peak_date')} and {cell.get('trough_date')}.")
    return f"Mean daily volume over the window was {cell['display']} shares to {last}."


def _market_direction(name, cell):
    value = cell.get("value")
    if value is None:
        return None
    if name == "max_drawdown_pct":
        return "down" if value > 0 else "flat"
    if name == "mean_volume":
        return "flat"
    if value > 0:
        return "up"
    return "down" if value < 0 else "flat"


def _deterministic_market_findings(kept, derived):
    """Add the market findings the report must carry, whatever the model chose.

    The summarizer is a model step, so it can silently omit price coverage. These
    six figures are already computed in the market block, so the code completes
    them here and keeps them ahead of the 12-finding cap.
    """
    market = (derived or {}).get("market") or {}
    metrics = market.get("metrics") or {}
    last = (market.get("window") or {}).get("last_session")
    if not last:
        return kept
    covered = {metric_key(item.get("metric")) for item in kept if item.get("source") == "price"}
    for name in _MARKET_FINDING_ORDER:
        cell = metrics.get(name)
        if cell is None or cell.get("value") is None or name in covered:
            continue
        kept.append({
            "claim": _market_claim(name, cell, market),
            "metric": name,
            "value": cell["value"],
            "unit": cell.get("unit") or "percent",
            "currency": market.get("currency") if cell.get("unit") == "money" else None,
            "period_end": last,
            "period_label": (f"{market['window']['first_session']} to {last}"
                             if market.get("window") else last),
            "source": "price",
            "direction": _market_direction(name, cell),
            "materiality": "high" if name in _MARKET_HIGH_MATERIALITY else "medium",
            "confidence": "high",
        })
    return kept


def _normalize_findings(raw, plan, derived, evidence):
    """Validate, align to the computed block, dedupe, order and number the findings.

    Anything that cannot be traced to the evidence is dropped and reported, so the
    writer never receives an invented figure. Ordering is the plan's focus order,
    then materiality, then the newest period first; ids follow that final order.
    """
    items = raw.get("findings") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return [], ["The summarizer did not return a findings list."]
    kept, dropped = [], []
    metric_index = build_metric_index(evidence, derived)
    for item in items:
        if not isinstance(item, dict):
            dropped.append("A finding was not an object and was dropped.")
            continue
        missing = [key for key in ("claim", "metric", "value", "period_end", "source")
                   if item.get(key) in (None, "")]
        try:
            value = float(item.get("value"))
        except (TypeError, ValueError):
            value = None
        if missing or value is None:
            dropped.append("A finding was dropped for missing field(s): "
                           + (", ".join(missing) or "value") + ".")
            continue
        metric = str(item["metric"])
        source = str(item.get("source") or "")
        period_end = str(item["period_end"])
        unit = str(item.get("unit") or "number")
        currency = item.get("currency")
        cell, period = _derived_value(derived, metric, period_end)
        if cell is not None:
            metric = metric_key(metric)
            value = cell.get("value")
            unit = cell.get("unit") or unit
            currency = (period or {}).get("currency") or currency
        elif source in _STATEMENT_SOURCES:
            metric, expected, problem = match_statement_finding(
                metric_index, source, metric, period_end, value,
            )
            if problem:
                dropped.append(f"The finding '{metric}' was dropped: {problem}.")
                continue
            value = expected
        elif source == "price" and (market_cell := _market_cell(derived, metric)) is not None:
            # Market figures are computed in code, so align the model's finding to
            # the computed cell instead of trusting its own number or date.
            metric = metric_key(metric)
            value = market_cell.get("value")
            unit = market_cell.get("unit") or unit
            currency = None
            period_end = ((derived.get("market") or {}).get("window") or {}).get(
                "last_session") or period_end
        elif source == "derived":
            dropped.append(
                f"The finding '{metric}' ({period_end}) is not in the computed block "
                "for that period and was dropped."
            )
            continue
        elif not traceable_value(value, _FINDING_KIND.get(unit, "number"),
                                 evidence, derived):
            dropped.append(f"The finding '{metric}' ({value}) is not traceable to the "
                           "evidence and was dropped.")
            continue
        kept.append({
            "claim": str(item["claim"]).strip(),
            "metric": metric,
            "value": value,
            "unit": unit,
            "currency": currency,
            "period_end": period_end,
            "period_label": item.get("period_label") or period_end,
            "source": str(item["source"]),
            "direction": item.get("direction"),
            "materiality": item.get("materiality") or "medium",
            "confidence": item.get("confidence") or "medium",
        })

    unique, seen = [], set()
    for item in kept:
        key = (item["metric"], item["period_end"], item["claim"])
        if key not in seen:
            seen.add(key)
            unique.append(item)

    unique = _deterministic_market_findings(unique, derived)

    focus = list((plan or {}).get("focus") or [])
    unique.sort(key=lambda item: item["period_end"], reverse=True)
    unique.sort(key=lambda item: _MATERIALITY.get(item["materiality"], 1))
    unique.sort(key=lambda item: focus.index(item["metric"]) if item["metric"] in focus
                else len(focus))
    # The market findings are the price/volume floor, so the cap trims financial
    # findings first and never removes a protected market item.
    if len(unique) > 12:
        overflow = len(unique) - 12
        for position in range(len(unique) - 1, -1, -1):
            if overflow == 0:
                break
            item = unique[position]
            if item.get("source") == "price" and metric_key(item["metric"]) in _MARKET_FINDING_ORDER:
                continue
            unique.pop(position)
            overflow -= 1
    for index, item in enumerate(unique, 1):
        item["id"] = f"F{index}"
    return unique, dropped


def _default_plan(symbol, demo):
    return {
        "frequency": "annual",
        "periods": cfg.DEMO_PERIODS if demo else cfg.REQUESTED_PERIODS,
        "focus": DEFAULT_FOCUS,
        "thesis_questions": DEFAULT_QUESTIONS,
    }


def _checked_plan(plan, demo):
    """Clamp what the model returned to what the tools can actually serve."""
    max_periods = min(cfg.MAX_PERIODS, cfg.DEMO_PERIODS if demo else cfg.MAX_PERIODS)
    frequency = plan.get("frequency")
    if frequency not in ("annual", "quarterly"):
        frequency = "annual"
    try:
        periods = int(plan.get("periods") or cfg.REQUESTED_PERIODS)
    except (TypeError, ValueError):
        periods = cfg.REQUESTED_PERIODS
    focus = [metric for metric in plan.get("focus") or [] if metric in METRIC_WHITELIST]
    questions = [question.strip() for question in plan.get("thesis_questions") or []
                 if isinstance(question, str) and question.strip()]
    return {
        "frequency": frequency,
        "periods": max(1, min(periods, max_periods)),
        "focus": focus[:6] or DEFAULT_FOCUS,
        "thesis_questions": questions[:5] or DEFAULT_QUESTIONS,
    }


def build_graph(client, llm=None, *, demo=False, output_dir=None):
    """Compile the graph. ``llm=None`` runs every tool step but skips the model."""
    out_dir = Path(output_dir or cfg.REPORT_DIR)
    mode = "synthetic demo data (invented, not a real company)" if demo else "live provider data"

    def plan_node(state: ResearchState) -> dict:
        symbol = state["symbol"]
        # Enforced here, not only in the CLI, so any entry point is bound by ASSIGNED.
        if symbol not in cfg.ASSIGNED:
            raise ValueError(f"{symbol} is not an assigned company; choose from {cfg.ASSIGNED}.")
        company = cfg.CATALOG[symbol]
        request = state.get("request") or DEFAULT_REQUEST
        max_periods = min(cfg.MAX_PERIODS, cfg.DEMO_PERIODS if demo else cfg.MAX_PERIODS)
        if llm is None:
            return {"plan": _default_plan(symbol, demo)}
        # Some providers reject response_format=json_schema, so the plan is
        # obtained through a forced tool call instead of strict structured output.
        planner = llm.with_structured_output(PLAN_SCHEMA, method="function_calling")
        raw = planner.invoke(PLANNER_PROMPT.format(
            company=company["name"], symbol=symbol, mode=mode,
            request=request, max_periods=max_periods, metrics=", ".join(METRIC_WHITELIST),
        ))
        return {"plan": _checked_plan(raw or {}, demo)}

    def analyst_node(state: ResearchState) -> dict:
        """ReAct loop: the model picks the tools, the code enforces the floor."""
        symbol = state["symbol"]
        plan = state["plan"]
        start, end = _price_window(demo)
        evidence, sources, tool_log, warnings = [], [], [], []
        seen_sources, cache = set(), {}
        executed = 0

        def run_tool(name, arguments):
            nonlocal executed
            key = (name, json.dumps(arguments, sort_keys=True, ensure_ascii=False))
            if key in cache:
                return cache[key]
            executed += 1
            envelope = client.call_tool(name, arguments)
            cache[key] = envelope
            evidence.append(envelope)
            tool_log.append({
                "tool": name,
                "arguments": arguments,
                "status": envelope["status"],
                "error": (envelope.get("error") or {}).get("code"),
            })
            for source in envelope["sources"]:
                if source["source_id"] not in seen_sources:
                    seen_sources.add(source["source_id"])
                    sources.append(source)
            warnings.extend(envelope["warnings"])
            return envelope

        # The arguments the pipeline uses when it has to fill in a mandatory tool.
        required_arguments = {
            "get_company_profile": {"symbol": symbol},
            "get_financial_statements": {
                "symbol": symbol, "frequency": plan["frequency"], "periods": plan["periods"],
            },
            "get_price_history": {"symbol": symbol, "start": start, "end": end},
        }

        def bundle(analysis, derived):
            return {
                "plan": plan,
                "evidence": evidence,
                "sources": sources,
                "tool_log": tool_log,
                "warnings": _dedupe(warnings),
                "analysis": analysis,
                "derived": derived,
            }

        # The mandatory tools run before any prose exists: the ratios have to be
        # computed in code first, and the model must quote them rather than do the
        # arithmetic itself. Their projections are handed to the model below.
        prefetched = [_projection(run_tool(name, required_arguments[name]))
                      for name in cfg.REQUIRED_TOOLS]
        # The ratios come from a registered tool that reads the statements fetched
        # just above, so the planner's frequency and period count are the only
        # range it can possibly use.
        derived = run_tool("compute_derived_metrics", {}).get("data") or {}

        # Reconcile the plan with what the provider actually returned before any
        # prompt sees it, so the model is never asked to deliver periods that carry
        # no data. The requested count stays in the tool envelope for the audit record.
        financials = next((item for item in evidence
                           if item.get("tool") == "get_financial_statements"), None)
        available = _usable_periods(financials)
        if available and available < int(plan.get("periods") or 0):
            plan = {**plan, "periods": available}

        if llm is None:
            return bundle("[DRY RUN] analyst model skipped: only the mandatory tools were called.", derived)

        company = cfg.CATALOG[symbol]
        messages = [
            SystemMessage(content=ANALYST_PROMPT.format(
                company=company["name"], symbol=symbol, mode=mode,
                today=date.today().isoformat(), price_window=f"{start} to {end}",
                plan=_as_json(plan), derived=_as_json(derived),
                required=", ".join(cfg.REQUIRED_TOOLS),
            )),
            HumanMessage(content=(
                "The mandatory tools have already run; their results are below.\n\n"
                + "\n\n".join(_as_json(item) for item in prefetched)
                + "\n\nCall any tool the rules require, then write the analysis."
            )),
        ]
        runner = llm.bind_tools(_tool_schemas())
        response, rounds = None, 0
        while True:
            response = runner.invoke(messages)
            messages.append(response)
            pending = getattr(response, "tool_calls", None) or []
            if not pending:
                break
            rounds += 1
            allowed = rounds <= cfg.MAX_TOOL_ROUNDS
            for call in pending:
                if not allowed or executed >= cfg.MAX_TOOL_CALLS:
                    content = _as_json({
                        "status": "refused",
                        "reason": "Tool budget exhausted. Write the analysis from the evidence "
                                  "already collected.",
                    })
                else:
                    content = _as_json(_projection(run_tool(call["name"], call.get("args") or {})))
                messages.append(ToolMessage(content=content, tool_call_id=call["id"]))
            if not allowed:
                break

        text = "" if (response is None or response.tool_calls) else _message_text(response).strip()
        if not text:
            messages.append(HumanMessage(content=(
                "Write the analysis now, using only the tool results and the computed "
                "metrics above."
            )))
            text = _message_text(llm.invoke(messages)).strip()
        return bundle(text, derived)

    def _context(state: ResearchState) -> dict:
        company = cfg.CATALOG[state["symbol"]]
        return {
            "company": company["name"],
            "symbol": state["symbol"],
            "mode": mode,
            "plan": _as_json(state["plan"]),
        }

    def summarizer_node(state: ResearchState) -> dict:
        if llm is None:
            return {
                "findings": {"findings": [], "unanswered_questions": [], "caveats": []},
                "summary": "[DRY RUN] summarizer step skipped: no model configured.",
            }
        context = _context(state)
        prompt = SUMMARIZER_PROMPT.format(
            **context,
            analysis=state.get("analysis") or "",
            derived=_as_json(state.get("derived") or {}),
        )
        # Function calling for the same provider reason as the planner.
        extractor = llm.with_structured_output(FINDINGS_SCHEMA, method="function_calling")
        validator = Draft202012Validator(FINDINGS_SCHEMA)
        error = ""
        for _ in range(2):
            attempt = prompt if not error else (
                prompt + "\n\nYour previous output was rejected: " + error
                + "\nReturn the structured findings again, fixing exactly these problems."
            )
            try:
                candidate = extractor.invoke(attempt)
                problems = [issue.message for issue in validator.iter_errors(candidate)][:3]
                kept, dropped = _normalize_findings(
                    candidate or {}, state.get("plan") or {},
                    state.get("derived") or {}, state.get("evidence") or [],
                )
                if kept and not problems:
                    findings = dict(candidate) if isinstance(candidate, dict) else {}
                    findings["findings"] = kept
                    return {"findings": findings,
                            "warnings": _dedupe(state.get("warnings") or []) + _dedupe(dropped)}
                error = "; ".join(problems) or (
                    "no finding survived validation: " + " ".join(dropped[:3]))
            except Exception as exc:  # provider or parsing failure
                error = f"{type(exc).__name__}: {exc}"
        summary = _message_text(llm.invoke(SUMMARIZER_FALLBACK_PROMPT.format(
            **context, analysis=state.get("analysis") or "",
        )))
        return {
            "findings": {"findings": [], "unanswered_questions": [], "caveats": []},
            "summary": summary,
            "warnings": _dedupe(state.get("warnings") or []) + [
                "Structured findings unavailable; the writer used the unstructured summary."
            ],
        }

    def writer_node(state: ResearchState) -> dict:
        if llm is None:
            return {"report": "[DRY RUN] writer step skipped: no model configured."}
        feedback = (state.get("verify_feedback") or "").strip() or "None."
        structured = (state.get("findings") or {}).get("findings") or []
        if structured:
            findings_block = _as_json(state["findings"])
        else:
            findings_block = (
                "STRUCTURED FINDINGS UNAVAILABLE. Use the analyst text below; do not add "
                "numbers that are not in it or in the computed block.\n\n"
                + (state.get("summary") or "")
            )
        prompt = WRITER_PROMPT.format(
            findings=findings_block,
            analysis=state.get("analysis") or "",
            derived=_as_json(state.get("derived") or {}),
            market=_as_json((state.get("derived") or {}).get("market") or {}),
            feedback=feedback,
            sections="\n".join(f"## {name}" for name in cfg.REPORT_SECTIONS),
            **_context(state),
        )
        return {"report": _message_text(llm.invoke(prompt)), "verify_feedback": ""}

    def verify_node(state: ResearchState) -> dict:
        """Deterministic gate between the draft and the audit appendix."""
        if llm is None:
            return {"verify_retry": False}
        result = verify_report(
            state.get("report") or "",
            state.get("evidence") or [],
            state.get("derived") or {},
            findings=state.get("findings") or {},
        )
        attempts = state.get("verify_attempts", 0)
        if result["blocking"] and attempts < 1:
            return {
                "verify_attempts": attempts + 1,
                "verify_feedback": "\n".join(f"- {item}" for item in result["blocking"]),
                "verify_retry": True,
            }
        injected = [f"Automated check: {item}" for item in result["blocking"]]
        injected.extend(result["warnings"])
        return {"verify_retry": False, "warnings": _dedupe(state.get("warnings") or []) + injected}

    def after_verify(state: ResearchState) -> str:
        return "writer" if state.get("verify_retry") else "finalize"

    def finalize_node(state: ResearchState) -> dict:
        """Deterministic tail: the model never formats provenance."""
        symbol = state["symbol"]
        # Finding ids are an intermediate aid; the reader never sees them.
        body = re.sub(r"[ \t]*\[F\d+\]", "", state["report"]).rstrip()
        if demo:
            body = ("> **Synthetic demo data.** Every figure below comes from an invented "
                    "teaching provider, not from a real filing.\n\n" + body)
        lines = [body, "", "## Data and provenance", ""]
        lines.append(f"- Data mode: {'synthetic demo' if demo else 'live provider'}")
        if state["warnings"]:
            lines.extend(f"- Warning: {warning}" for warning in state["warnings"])
        lines.extend(["", "## Tool calls", ""])
        for entry in state["tool_log"]:
            status = entry["status"] + (f" ({entry['error']})" if entry["error"] else "")
            arguments = json.dumps(entry["arguments"], ensure_ascii=False, sort_keys=True)
            lines.append(f"- `{entry['tool']}` — `{arguments}` — {status}")
        lines.extend(["", "## Sources", ""])
        for source in state["sources"]:
            if source.get("source_url"):
                url = source["source_url"]
            else:
                url = "no URL (synthetic demo)" if demo else "no URL (computed locally)"
            lines.append(
                f"- `{source['source_id']}` — {source['provider']} — {url} — "
                f"file `{source['raw_path']}` — sha256 `{source['sha256']}`"
            )
        report = "\n".join(lines) + "\n"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = out_dir / f"{symbol}_{'demo' if demo else 'live'}_{stamp}.md"
        path.write_text(report, encoding="utf-8")
        return {"report": report, "report_path": str(path.resolve())}

    graph = StateGraph(ResearchState)
    graph.add_node("plan", plan_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("summarizer", summarizer_node)
    graph.add_node("writer", writer_node)
    graph.add_node("verify", verify_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "analyst")
    graph.add_edge("analyst", "summarizer")
    graph.add_edge("summarizer", "writer")
    graph.add_edge("writer", "verify")
    graph.add_conditional_edges("verify", after_verify, {"writer": "writer", "finalize": "finalize"})
    graph.add_edge("finalize", END)
    return graph.compile()
