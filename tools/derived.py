"""Derived metrics computed in code, never by the model.

The input is the raw envelope of ``get_financial_statements`` (and the profile
snapshot); the output is a small, self-describing block that is written to disk
with a sha256, so every ratio quoted in a report can be traced back to the
periods it came from. A model may quote these values; it must not recompute them.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

# (output name, numerator metric, denominator metric, kind)
_RATIOS = (
    ("gross_margin", "gross_profit", "revenue", "percent"),
    ("operating_margin", "operating_income", "revenue", "percent"),
    ("net_margin", "net_income", "revenue", "percent"),
    ("fcf_margin", "free_cash_flow", "revenue", "percent"),
    ("roe", "net_income", "stockholders_equity", "percent"),
    ("debt_to_equity", "total_debt", "stockholders_equity", "ratio"),
)

_BASIS = (
    "Ratios use period-end reported values; ROE uses period-end equity, not the "
    "two-period average. Quarterly cash-flow figures may be cumulative, so fcf_margin "
    "follows the provider's own period definition."
)


def _period_table(envelope):
    """period_end -> {period_type, values, currencies} across all three statements."""
    table = {}
    for statement in ((envelope.get("data") or {}).get("statements") or {}).values():
        for period in statement.get("periods") or []:
            end = period.get("period_end")
            if not end:
                continue
            slot = table.setdefault(end, {
                "period_type": period.get("period_type"),
                "values": {},
                "currencies": set(),
            })
            slot["currencies"].add(period.get("currency"))
            for metric, cell in (period.get("metrics") or {}).items():
                slot["values"][metric] = (cell or {}).get("value")
    return table


def _divide(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def _pretty(value):
    """One display string the writer must copy verbatim, so the verifier can match it."""
    absolute = abs(value)
    if absolute >= 1e12:
        return f"{value / 1e12:.2f} trillion"
    if absolute >= 1e9:
        return f"{value / 1e9:.3f} billion"
    if absolute >= 1e6:
        return f"{value / 1e6:.2f} million"
    if absolute >= 1000:
        return f"{value:,.0f}"
    return f"{value:.2f}"


def derive_metrics(envelopes):
    """Compute the ratio block from evidence envelopes already in the audit record."""
    financials = next((item for item in envelopes
                       if item.get("tool") == "get_financial_statements"
                       and (item.get("data") or {}).get("statements")), None)
    profile = next((item for item in envelopes
                    if item.get("tool") == "get_company_profile" and item.get("data")), None)
    derived = {
        "status": "unavailable",
        "frequency": None,
        "financial_currency": None,
        "basis": _BASIS,
        "periods": [],
        "valuation": None,
        "warnings": [],
        "inputs": [],
    }
    if financials is None:
        derived["warnings"].append("No usable financial statement evidence; derived metrics were not computed.")
        return derived

    data = financials["data"]
    derived["frequency"] = data.get("frequency")
    derived["financial_currency"] = data.get("financial_currency")
    derived["inputs"].extend(source["source_id"] for source in financials.get("sources") or []
                             if source.get("source_id"))
    table = _period_table(financials)
    income = ((data.get("statements") or {}).get("income_statement") or {})
    order = [period.get("period_end") for period in income.get("periods") or []
             if period.get("period_end")]

    for end in order:
        slot = table.get(end) or {}
        values = slot.get("values") or {}
        currencies = {currency for currency in slot.get("currencies") or set() if currency}
        if len(currencies) > 1:
            derived["warnings"].append(f"Derived metrics skipped {end}: the three statements do not share one currency.")
            continue
        metrics, not_computable = {}, []
        for name, numerator_key, denominator_key, kind in _RATIOS:
            value = _divide(values.get(numerator_key), values.get(denominator_key))
            if value is None:
                not_computable.append(name)
                continue
            if kind == "percent":
                points = value * 100
                metrics[name] = {
                    "value": round(points, 2),
                    "unit": "percent",
                    "display": f"{points:.1f}%",
                    "formula": f"{numerator_key} / {denominator_key} * 100",
                }
            else:
                metrics[name] = {
                    "value": round(value, 4),
                    "unit": "ratio",
                    "display": f"{value:.2f}",
                    "formula": f"{numerator_key} / {denominator_key}",
                }
        debt = values.get("total_debt")
        cash = values.get("cash_and_short_term_investments")
        if debt is not None and cash is not None:
            net = debt - cash
            metrics["net_debt"] = {
                "value": round(net, 2),
                "unit": "money",
                "display": _pretty(net),
                "formula": "total_debt - cash_and_short_term_investments",
            }
        else:
            not_computable.append("net_debt")
        if not metrics:
            continue
        derived["periods"].append({
            "period_end": end,
            "period_type": slot.get("period_type"),
            "currency": next(iter(currencies), None) or data.get("financial_currency"),
            "metrics": metrics,
            "not_computable": not_computable,
        })

    if profile is not None:
        profile_data = profile["data"]
        snapshot = profile_data.get("valuation_snapshot") or {}
        derived["valuation"] = {
            "snapshot_at_utc": profile_data.get("snapshot_at_utc"),
            "quote_currency": profile_data.get("quote_currency"),
            "financial_currency": profile_data.get("financial_currency"),
            "metrics": {
                name: {"value": value, "display": _pretty(value)}
                for name, value in snapshot.items() if value is not None
            },
            "note": ("Provider snapshot at retrieval time; not a historical as-of value, "
                     "so it must not be presented as belonging to a fiscal period."),
        }
        derived["inputs"].extend(source["source_id"] for source in profile.get("sources") or []
                                 if source.get("source_id"))

    derived["status"] = "ok" if derived["periods"] else "partial"
    if not derived["periods"]:
        derived["warnings"].append("Statement periods did not align; no derived metrics could be computed.")
    return derived


def save_derived(derived, output_dir, symbol):
    """Persist the block next to the tool evidence and return its source record."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    relative = Path(symbol) / "derived_metrics" / f"{stamp}.json"
    path = Path(output_dir) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(derived, ensure_ascii=False, indent=2, default=str)
    path.write_text(text, encoding="utf-8")
    return {
        "source_id": f"{symbol}:derived_metrics:{stamp}",
        "provider": "computed in code from the statement evidence",
        "source_url": None,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_path": relative.as_posix(),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "parameters": {"inputs": derived.get("inputs") or []},
        "library_version": None,
    }
