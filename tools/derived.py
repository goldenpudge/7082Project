"""Derived metrics computed in code, never by the model.

The input is the raw envelope of ``get_financial_statements`` (and the profile
snapshot); the output is a small, self-describing block that is written to disk
with a sha256, so every ratio quoted in a report can be traced back to the
periods it came from. A model may quote these values; it must not recompute them.
"""

from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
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


_RETURN_WINDOWS = (
    ("price_return_1m", 30),
    ("price_return_3m", 91),
    ("price_return_6m", 182),
    ("price_return_12m", 365),
)

_MARKET_BASIS = (
    "Returns use Adj Close and a calendar lookback (30/91/182/365 days), taking the "
    "last session at or before the target date; YTD uses the last session of the "
    "previous calendar year. Drawdown is the deepest peak-to-trough decline inside "
    "the window. Volatility is the sample standard deviation of daily log returns "
    "times the square root of 252. Missing windows are skipped, never filled with zero."
)


def _market_cell(value, unit):
    if unit == "percent":
        return {"value": round(value, 2), "unit": "percent", "display": f"{value:.1f}%"}
    if unit == "ratio":
        return {"value": round(value, 4), "unit": "ratio", "display": f"{value:.2f}"}
    if unit == "count":
        return {"value": float(round(value)), "unit": "count", "display": _pretty(value)}
    return {"value": round(value, 2), "unit": "money", "display": _pretty(value)}


def _at_or_before(dates, target):
    """Index of the last session on or before ``target``, or None."""
    index = bisect_right(dates, target) - 1
    return index if index >= 0 else None


def derive_market(table, currency=None):
    """Market aggregates computed in code from the daily bars already fetched.

    The block is attached to the price evidence by the price tool and surfaced
    through ``compute_derived_metrics``; no additional network request is made.
    """
    block = {
        "status": "unavailable",
        "window": None,
        "currency": currency,
        "basis": _MARKET_BASIS,
        "metrics": {},
        "warnings": [],
    }
    if table is None or len(table) < 2:
        block["warnings"].append("Too few price sessions; market metrics were not computed.")
        return block
    required = ["Close", "Adj Close", "Volume"]
    if not set(required).issubset(table.columns):
        block["warnings"].append("Price data lacks Close, Adj Close or Volume; market metrics were not computed.")
        return block

    dates = [stamp.date() for stamp in table.index]
    adjusted = [float(value) for value in table["Adj Close"]]
    close = [float(value) for value in table["Close"]]
    volume = [float(value) for value in table["Volume"]]
    first, last = dates[0], dates[-1]
    block["window"] = {
        "first_session": first.isoformat(),
        "last_session": last.isoformat(),
        "sessions": len(dates),
    }
    metrics, warnings = block["metrics"], block["warnings"]
    metrics["last_close"] = _market_cell(close[-1], "money")

    for name, days in _RETURN_WINDOWS:
        target = last - timedelta(days=days)
        index = _at_or_before(dates, target)
        if target < first or index is None:
            warnings.append(f"{name} needs {days} calendar days of history; the window starts at {first}.")
            continue
        base = adjusted[index]
        if base <= 0:
            warnings.append(f"{name} skipped: the base adjusted close is not positive.")
            continue
        metrics[name] = _market_cell((adjusted[-1] / base - 1) * 100, "percent")

    previous_year_end = date(last.year - 1, 12, 31)
    index = _at_or_before(dates, previous_year_end)
    if previous_year_end < first or index is None:
        warnings.append("price_return_ytd needs the previous calendar year's last session; the window starts later.")
    elif adjusted[index] > 0:
        metrics["price_return_ytd"] = _market_cell((adjusted[-1] / adjusted[index] - 1) * 100, "percent")

    start_52w = last - timedelta(days=365)
    start_index = bisect_left(dates, start_52w)
    if start_index < len(dates):
        window_dates = dates[start_index:]
        window_values = adjusted[start_index:]
        high = max(window_values)
        low = min(window_values)
        high_cell = _market_cell(high, "money")
        high_cell["date"] = window_dates[window_values.index(high)].isoformat()
        low_cell = _market_cell(low, "money")
        low_cell["date"] = window_dates[window_values.index(low)].isoformat()
        metrics["high_52w"] = high_cell
        metrics["low_52w"] = low_cell
        if high > 0:
            metrics["pct_from_52w_high"] = _market_cell((adjusted[-1] / high - 1) * 100, "percent")
    else:
        warnings.append("52-week high/low skipped: the window is shorter than one year.")

    peak = adjusted[0]
    peak_date = dates[0]
    peak_at = trough_at = dates[0]
    drawdown = 0.0
    for day, value in zip(dates, adjusted):
        if value > peak:
            peak, peak_date = value, day
        change = (value / peak - 1) * 100
        if change < drawdown:
            drawdown, peak_at, trough_at = change, peak_date, day
    drawdown_cell = _market_cell(abs(drawdown), "percent")
    drawdown_cell.update(peak_date=peak_at.isoformat(), trough_date=trough_at.isoformat())
    metrics["max_drawdown_pct"] = drawdown_cell

    returns = [math.log(current / previous)
               for previous, current in zip(adjusted, adjusted[1:]) if previous > 0]
    if len(returns) >= 2:
        mean = sum(returns) / len(returns)
        variance = sum((value - mean) ** 2 for value in returns) / (len(returns) - 1)
        metrics["volatility_annualized_pct"] = _market_cell(math.sqrt(variance) * math.sqrt(252) * 100, "percent")
    else:
        warnings.append("Annualised volatility skipped: fewer than two daily returns.")

    metrics["mean_volume"] = _market_cell(sum(volume) / len(volume), "count")
    if len(volume) >= 252:
        recent = sum(volume[-20:]) / 20
        baseline = sum(volume[-252:]) / 252
        if baseline:
            metrics["volume_20d_vs_252d"] = _market_cell(recent / baseline, "ratio")
    else:
        warnings.append("20-day versus 252-day volume ratio skipped: fewer than 252 sessions.")

    block["status"] = "ok" if not warnings else "partial"
    return block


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
    """Compute the ratio and market blocks from evidence already in the audit record."""
    financials = next((item for item in envelopes
                       if item.get("tool") == "get_financial_statements"
                       and (item.get("data") or {}).get("statements")), None)
    profile = next((item for item in envelopes
                    if item.get("tool") == "get_company_profile" and item.get("data")), None)
    price = next((item for item in envelopes
                  if item.get("tool") == "get_price_history" and item.get("data")), None)
    derived = {
        "status": "unavailable",
        "frequency": None,
        "financial_currency": None,
        "basis": _BASIS,
        "periods": [],
        "valuation": None,
        "market": None,
        "warnings": [],
        "inputs": [],
    }
    if price is not None:
        derived["inputs"].extend(source["source_id"] for source in price.get("sources") or []
                                 if source.get("source_id"))
        market = price["data"].get("market")
        if isinstance(market, dict):
            derived["market"] = market
        else:
            derived["market"] = {
                "status": "unavailable", "window": None, "currency": None,
                "metrics": {}, "basis": _MARKET_BASIS,
                "warnings": ["The price evidence carried no market block; market metrics were not computed."],
            }
    else:
        derived["market"] = {
            "status": "unavailable", "window": None, "currency": None,
            "metrics": {}, "basis": _MARKET_BASIS,
            "warnings": ["No price evidence in this run; market metrics were not computed."],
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
