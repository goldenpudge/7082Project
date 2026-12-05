"""Render the assigned company's price-history evidence in the research note."""

from datetime import date
from math import isfinite


def _session_date(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def market_source_id(envelope, symbol=None, window=None):
    """Return the history source for this company and request, or None."""
    if not isinstance(envelope, dict) or envelope.get("tool") != "get_price_history":
        return None
    company = envelope.get("symbol")
    if not company or (symbol is not None and symbol != company):
        return None
    if envelope.get("status") not in ("ok", "partial"):
        return None
    data = envelope.get("data") or {}
    summary = data.get("summary") or {}
    requested = (data.get("requested_start_inclusive"), data.get("requested_end_exclusive"))
    if window is not None and tuple(window) != requested:
        return None
    start, end = map(_session_date, requested)
    first = _session_date(summary.get("first_session"))
    last = _session_date(summary.get("last_session"))
    if None in (start, end, first, last) or not start <= first <= last < end:
        return None
    count = summary.get("trading_rows")
    if count is not None and (type(count) is not int or count < 1
                              or count > (last - first).days + 1
                              or (count == 1) != (first == last)):
        return None

    source_id = summary.get("source_id")
    if not isinstance(source_id, str):
        return None
    parts = source_id.split(":")
    if len(parts) != 3 or parts[0] != company or not parts[1] or parts[2] != "price_history":
        return None
    sources = [s for s in envelope.get("sources") or []
               if isinstance(s, dict) and s.get("source_id") == source_id]
    if len(sources) != 1:
        return None
    # Some earlier evidence has no parameters. When recorded, the parameters
    # on the cited file must agree with the enclosing tool result.
    params = sources[0].get("parameters") or {}
    expected = {"symbol": company, "start": requested[0], "end": requested[1]}
    if any(key in params and params[key] != value for key, value in expected.items()):
        return None
    return source_id


def _finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def market_paragraph(envelope, symbol=None, window=None):
    """Build a citable paragraph using only the verified tool summary."""
    if not market_source_id(envelope, symbol, window):
        if isinstance(envelope, dict) and envelope.get("status") == "error":
            return ("The price-history request failed. The adjusted-close change and "
                    "average daily trading volume are unavailable for the requested window.")
        return ("A matching price-history source could not be verified for the requested "
                "company and dates. The window return and average daily volume are unavailable.")

    summary = envelope["data"]["summary"]
    first, last = summary["first_session"], summary["last_session"]
    sessions = summary.get("trading_rows")
    change = summary.get("adjusted_close_change_pct")
    volume = summary.get("mean_daily_volume_shares")
    if first == last:
        sentences = [f"The price history covers a single session on {first}.",
                     "A change between trading sessions cannot be calculated."]
    else:
        period = f"The observed price history ran from {first} to {last}"
        if sessions is not None:
            period += f" across {sessions:,} trading sessions"
        sentences = [period + "."]
        if _finite_number(change):
            if change == 0:
                sentences.append("The adjusted close was unchanged (0.00%).")
            else:
                direction = "rose" if change > 0 else "fell"
                amount = f"{abs(change):.2f}%" if abs(change) >= 0.005 else "less than 0.01%"
                sentences.append(f"The adjusted close {direction} {amount}.")
        else:
            sentences.append("The adjusted-close change is unavailable.")

    if _finite_number(volume) and volume >= 0:
        sentences.append(f"Average daily volume was {volume:,.0f} shares.")
    else:
        sentences.append("Average daily trading volume is unavailable.")
    return " ".join(sentences) + " [M1]"
