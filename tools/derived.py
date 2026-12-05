"""Derived metrics computed in code, never by the model.

The input is the raw envelope of ``get_financial_statements`` (and the profile
snapshot); the output is a small, self-describing block that is written to disk
with a sha256, so every ratio quoted in a report can be traced back to the
periods it came from. A model may quote these values; it must not recompute them.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re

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
    "times the square root of 252. Moving averages use Adj Close. Relative "
    "performance is the arithmetic difference between the stock return and the "
    "sector ETF return in percentage points, not a beta-adjusted or risk-adjusted "
    "excess return. Event windows use the SEC filing date as the event date and "
    "measure from the prior session's close. Missing windows are skipped, never "
    "filled with zero."
)

_RELATIVE_WINDOWS = (
    ("1m", "price_return_1m"),
    ("3m", "price_return_3m"),
    ("6m", "price_return_6m"),
    ("12m", "price_return_12m"),
    ("ytd", "price_return_ytd"),
)

_EVENT_LIMIT = 4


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


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


# Every market figure the report must carry, with the wording and weight used to
# turn a computed cell into a finding. One entry per metric keeps graph.py free of
# market-specific literals: adding a market metric only touches this table and the
# code that computes its cell.
@dataclass(frozen=True)
class FindingSpec:
    metric: str
    family: str                 # selects the claim wording and the direction rule
    detail: str = None          # horizon phrase, SMA length or window label
    materiality: str = "medium"
    base: bool = False          # one of the six original figures (cap floor)
    protected: bool = True      # never trimmed by the findings cap


FINDING_SPECS = {
    spec.metric: spec for spec in (
        FindingSpec("price_return_1m", "trailing_return", "one month", base=True),
        FindingSpec("price_return_3m", "trailing_return", "three months", base=True),
        FindingSpec("price_return_6m", "trailing_return", "six months", base=True),
        FindingSpec("price_return_12m", "trailing_return", "twelve months",
                    materiality="high", base=True),
        FindingSpec("max_drawdown_pct", "drawdown", materiality="high", base=True),
        FindingSpec("mean_volume", "mean_volume", base=True),
        FindingSpec("pct_vs_sma_50", "sma_distance", "50"),
        FindingSpec("pct_vs_sma_200", "sma_distance", "200"),
        FindingSpec("sma_50_vs_200", "sma_cross"),
        FindingSpec("excess_return_1m", "excess_return", "1M"),
        FindingSpec("excess_return_3m", "excess_return", "3M"),
        FindingSpec("excess_return_6m", "excess_return", "6M"),
        FindingSpec("excess_return_12m", "excess_return", "12M", materiality="high"),
        FindingSpec("excess_return_ytd", "excess_return", "YTD"),
        FindingSpec("latest_event_return_1d", "event_return", "1d", materiality="high"),
        FindingSpec("latest_event_return_5d", "event_return", "5d", materiality="high"),
        FindingSpec("latest_event_volume_ratio", "event_volume"),
    )
}


def _metric_key(metric):
    """Normalise a metric label so 'Price Return 1M' and 'price_return_1m' agree."""
    return re.sub(r"[\s\-]+", "_", str(metric).strip().lower())


def lookup_metric(metric):
    """The registry entry for a market metric label, or None when it is not one."""
    return FINDING_SPECS.get(_metric_key(metric)) if metric else None


def _window_end(market):
    return (market.get("window") or {}).get("last_session") or "the latest session"


def _claim(spec, cell, market):
    last = _window_end(market)
    display = cell["display"]
    if spec.family == "trailing_return":
        return (f"Adjusted close returned {display} over the trailing "
                f"{spec.detail} to {last}.")
    if spec.family == "drawdown":
        return (f"Maximum peak-to-trough drawdown was {display} between "
                f"{cell.get('peak_date')} and {cell.get('trough_date')}.")
    if spec.family == "mean_volume":
        return f"Mean daily volume over the window was {display} shares to {last}."
    if spec.family == "sma_distance":
        value = cell.get("value") or 0
        relation = "above" if value > 0 else "below" if value < 0 else "in line with"
        return (f"Adjusted close was {abs(value):.1f}% {relation} its {spec.detail}-session "
                f"moving average at {last}.")
    if spec.family == "sma_cross":
        return (f"The 50-session moving average was {display} times the "
                f"200-session moving average at {last}.")
    if spec.family == "excess_return":
        etf = cell.get("benchmark_symbol") or "the sector ETF"
        value = cell.get("value") or 0
        relation = ("ahead of" if value > 0
                    else "behind" if value < 0 else "in line with")
        return (f"The stock's {spec.detail} return was {abs(value):.1f} percentage points "
                f"{relation} the {etf} sector ETF to {last}.")
    if spec.family == "event_return":
        form = cell.get("form_type") or "SEC"
        horizon = ("the prior close to the first session" if spec.detail == "1d"
                   else "over five sessions from the prior close")
        return (f"Across {horizon} after the {form} filing on {cell.get('event_date')}, "
                f"adjusted close moved {display}.")
    if spec.family == "event_volume":
        form = cell.get("form_type") or "SEC"
        return (f"Volume on the {form} filing date {cell.get('event_date')} was "
                f"{display} times the prior 60-session median.")
    return f"{spec.metric} was {display} to {last}."


def _direction(spec, cell):
    value = cell.get("value")
    if value is None:
        return None
    if spec.family == "drawdown":
        return "down" if value > 0 else "flat"
    if spec.family == "mean_volume":
        return "flat"
    if spec.family in ("sma_cross", "event_volume"):
        return "up" if value > 1 else "down" if value < 1 else "flat"
    return "up" if value > 0 else "down" if value < 0 else "flat"


def assemble(kept, derived):
    """Add the market findings the report must carry, whatever the model chose.

    The summarizer is a model step, so it can silently omit price coverage. Every
    registered figure is already computed in the market block, so the code
    completes them here and keeps them ahead of the findings cap.
    """
    market = (derived or {}).get("market") or {}
    metrics = market.get("metrics") or {}
    last = (market.get("window") or {}).get("last_session")
    if not last:
        return kept
    covered = {_metric_key(item.get("metric"))
               for item in kept if item.get("source") == "price"}
    for spec in FINDING_SPECS.values():
        cell = metrics.get(spec.metric)
        if cell is None or cell.get("value") is None or spec.metric in covered:
            continue
        event_date = cell.get("event_date")
        if event_date:
            period_label = f"{cell.get('form_type') or 'SEC filing'} filed {event_date}"
        elif market.get("window"):
            period_label = f"{market['window']['first_session']} to {last}"
        else:
            period_label = last
        kept.append({
            "claim": _claim(spec, cell, market),
            "metric": spec.metric,
            "value": cell["value"],
            "unit": cell.get("unit") or "percent",
            "currency": market.get("currency") if cell.get("unit") == "money" else None,
            "period_end": event_date or last,
            "period_label": period_label,
            "source": "price",
            "direction": _direction(spec, cell),
            "materiality": spec.materiality,
            "confidence": "high",
        })
    return kept


def finding_limit(derived, floor=12):
    """The findings cap: ``floor`` plus one per optional market field present."""
    metrics = (derived or {}).get("market", {}).get("metrics") or {}
    extra = sum(
        1 for spec in FINDING_SPECS.values()
        if not spec.base and (metrics.get(spec.metric) or {}).get("value") is not None
    )
    return floor + extra


def _event_rows(dates, adjusted, volume, filings):
    """One compact row per SEC filing date that falls inside the price window."""
    rows, seen = [], set()
    for filing in filings or []:
        raw = filing.get("date") if isinstance(filing, dict) else filing
        try:
            event_day = date.fromisoformat(str(raw)[:10])
        except (TypeError, ValueError):
            continue
        if event_day in seen:
            continue
        seen.add(event_day)
        index = bisect_left(dates, event_day)
        if index < 1 or index >= len(dates):
            continue
        base = adjusted[index - 1]
        if base <= 0:
            continue
        one_day = (adjusted[index] / base - 1) * 100
        five_day = None
        if index + 4 < len(dates):
            five_day = (adjusted[index + 4] / base - 1) * 100
        prior = volume[max(0, index - 60):index]
        volume_ratio = None
        if len(prior) >= 20:
            baseline = _median(prior)
            if baseline > 0:
                volume_ratio = volume[index] / baseline
        rows.append({
            "event_date": event_day.isoformat(),
            "form_type": filing.get("form_type") if isinstance(filing, dict) else None,
            "session_date": dates[index].isoformat(),
            "return_1d_pct": round(one_day, 2),
            "return_5d_pct": None if five_day is None else round(five_day, 2),
            "volume_ratio": None if volume_ratio is None else round(volume_ratio, 2),
        })
    rows.sort(key=lambda row: row["event_date"], reverse=True)
    return rows[:_EVENT_LIMIT]


def derive_events(block, dates, adjusted, volume, filings):
    """Attach SEC filing windows to a market block already built from the bars."""
    metrics, warnings = block["metrics"], block["warnings"]
    events = _event_rows(dates, adjusted, volume, filings)
    block["events"] = events
    if not events:
        warnings.append(
            "Event windows skipped: no SEC 10-K/10-Q filing date falls inside the "
            "price window with enough surrounding sessions."
        )
        return block
    latest = events[0]
    cell = _market_cell(latest["return_1d_pct"], "percent")
    cell.update(event_date=latest["event_date"], form_type=latest["form_type"])
    metrics["latest_event_return_1d"] = cell
    if latest["return_5d_pct"] is not None:
        cell = _market_cell(latest["return_5d_pct"], "percent")
        cell.update(event_date=latest["event_date"], form_type=latest["form_type"])
        metrics["latest_event_return_5d"] = cell
    if latest["volume_ratio"] is not None:
        cell = _market_cell(latest["volume_ratio"], "ratio")
        cell.update(event_date=latest["event_date"], form_type=latest["form_type"])
        metrics["latest_event_volume_ratio"] = cell
    return block


def derive_market(table, currency=None, filings=None):
    """Market aggregates computed in code from the daily bars already fetched.

    The block is attached to the price evidence by the price tool and surfaced
    through ``compute_market_metrics``; no additional network request is made.
    """
    block = {
        "status": "unavailable",
        "window": None,
        "currency": currency,
        "basis": _MARKET_BASIS,
        "metrics": {},
        "events": [],
        "relative": None,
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

    averages = {}
    for periods in (20, 50, 200):
        if len(adjusted) < periods:
            warnings.append(f"sma_{periods} needs {periods} sessions; the window has {len(adjusted)}.")
            continue
        average = sum(adjusted[-periods:]) / periods
        averages[periods] = average
        metrics[f"sma_{periods}"] = _market_cell(average, "money")
        if average > 0:
            metrics[f"pct_vs_sma_{periods}"] = _market_cell(
                (adjusted[-1] / average - 1) * 100, "percent")
    if 50 in averages and averages.get(200):
        metrics["sma_50_vs_200"] = _market_cell(averages[50] / averages[200], "ratio")

    if filings is not None:
        derive_events(block, dates, adjusted, volume, filings)

    block["status"] = "ok" if not warnings else "partial"
    return block


def relative_patch(market, benchmark_market, benchmark_symbol, benchmark_name=None):
    """Market patch holding the excess-return metrics, relative block and warnings.

    ``compute_relative_performance`` returns this alone, so it depends on the
    benchmark it fetched and the price block from a mandatory tool, never on the
    other compute tools.
    """
    if not isinstance(market, dict) or not isinstance(benchmark_market, dict):
        return {}
    stock_currency = market.get("currency")
    benchmark_currency = benchmark_market.get("currency")
    relative = {
        "status": "unavailable",
        "benchmark_symbol": benchmark_symbol,
        "benchmark_name": benchmark_name,
        "basis": ("Excess return is the arithmetic difference between the stock and "
                  "ETF returns in percentage points; it is not beta-adjusted."),
        "windows": {},
    }
    if stock_currency and benchmark_currency and stock_currency != benchmark_currency:
        return {
            "metrics": {},
            "relative": relative,
            "warnings": [
                f"Relative performance skipped: the stock is quoted in {stock_currency} "
                f"and the sector ETF in {benchmark_currency}."
            ],
        }
    metrics, warnings = {}, []
    windows = relative["windows"]
    for label, key in _RELATIVE_WINDOWS:
        stock_cell = (market.get("metrics") or {}).get(key)
        benchmark_cell = (benchmark_market.get("metrics") or {}).get(key)
        if not stock_cell or not benchmark_cell:
            continue
        stock_value = stock_cell["value"]
        benchmark_value = benchmark_cell["value"]
        excess = stock_value - benchmark_value
        cell = _market_cell(excess, "percent")
        cell.update(
            benchmark_symbol=benchmark_symbol,
            stock_value=stock_value,
            benchmark_value=benchmark_value,
        )
        metrics[f"excess_return_{label}"] = cell
        windows[label] = {
            "stock_pct": stock_value,
            "benchmark_pct": benchmark_value,
            "excess_pct": round(excess, 2),
        }
    if windows:
        relative["status"] = "ok"
    else:
        warnings.append(
            "Relative performance skipped: no return window was available for both "
            "the stock and the sector ETF."
        )
    return {"metrics": metrics, "relative": relative, "warnings": warnings}


def derive_relative(market, benchmark_market, benchmark_symbol, benchmark_name=None):
    """Add excess-return metrics against a benchmark market block already computed."""
    patch = relative_patch(market, benchmark_market, benchmark_symbol, benchmark_name)
    if not patch:
        return market
    market.setdefault("metrics", {}).update(patch["metrics"])
    market.setdefault("warnings", []).extend(patch["warnings"])
    market["relative"] = patch["relative"]
    return market


def event_patch(dates, adjusted, volume, filings):
    """Market patch for the SEC filing windows, independent of the market block."""
    block = {"metrics": {}, "warnings": [], "events": []}
    derive_events(block, dates, adjusted, volume, filings)
    return {"metrics": block["metrics"], "events": block["events"],
            "warnings": block["warnings"]}


def _merge_into(target, patch):
    for key, value in patch.items():
        if value is None:
            continue
        if isinstance(value, dict):
            slot = target.get(key)
            if not isinstance(slot, dict):
                slot = {}
                target[key] = slot
            _merge_into(slot, value)
        elif isinstance(value, list):
            slot = target.get(key)
            if isinstance(slot, list):
                slot.extend(value)
            else:
                target[key] = list(value)
        else:
            target[key] = value


def merge_derived(*blocks):
    """Merge compute-tool patches into one derived block.

    Dicts recurse, lists concatenate (warnings, inputs, events) and scalars
    override, so the pipeline can call each compute tool on its own and still
    assemble the shape verify.py and the prompts expect. A ``None`` never
    overwrites an existing value.
    """
    merged = {}
    for block in blocks:
        if isinstance(block, dict):
            _merge_into(merged, block)
    return merged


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


def derive_financial(envelopes):
    """Statement periods, ratios and the provider valuation snapshot."""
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


def save_derived(derived, output_dir, symbol, label="derived_metrics"):
    """Persist the block next to the tool evidence and return its source record."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    relative = Path(symbol) / label / f"{stamp}.json"
    path = Path(output_dir) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(derived, ensure_ascii=False, indent=2, default=str)
    path.write_text(text, encoding="utf-8")
    return {
        "source_id": f"{symbol}:{label}:{stamp}",
        "provider": "computed in code from the statement evidence",
        "source_url": None,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_path": relative.as_posix(),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "parameters": {"inputs": derived.get("inputs") or []},
        "library_version": None,
    }
