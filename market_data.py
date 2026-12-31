"""Fetching and normalising fundamentals from Yahoo via yfinance.

Kept separate from valuation.py so the maths can be tested without a network, and so
provider quirks are fixed in exactly one place. yfinance's field names and units drift
between releases, and the normalisation here exists to stop that drift reaching the
models.

Caching is two-tier because the two halves of a fetch have completely different
lifetimes. Quote data moves every minute; annual statements move four times a year and
cost three extra HTTP round trips each. One TTL for both would either serve stale prices
or refetch five years of financials to learn that a stock moved twelve cents.
"""

import dataclasses
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path
from statistics import median

import pandas as pd
import yfinance as yf

from paths import DATA_DIR
from valuation import Forward, Fundamentals

CACHE_DIR = DATA_DIR / "cache"

QUOTE_TTL_SECONDS = 3600            # 1 hour
# Under a day on purpose: a daily job reaches each ticker a few seconds earlier or later
# than yesterday, so a 24h TTL is often not quite expired and serves two-day-old data.
FORWARD_TTL_SECONDS = 20 * 3600     # 20 hours
STATEMENT_TTL_SECONDS = 7 * 86400   # 7 days

# Yahoo returns fiscal period ends; a market close on the exact date may not exist
# (weekends, holidays), so the nearest close within this window is used instead.
FISCAL_PRICE_TOLERANCE_DAYS = 7

# A year-on-year share count change beyond this is a split or a data error, not an
# issuance policy: Apple's 2019 count reads 4.4bn against 17bn in 2020 purely because of
# the 4:1 split, and treating that as 280% dilution would gut every DCF that spans it.
MAX_PLAUSIBLE_SHARE_CHANGE = 0.35

# How far back insider trades count towards the net-buying figure.
INSIDER_WINDOW_DAYS = 183

# Listings quoted in a hundredth of a currency. Yahoo mixes units within one quote for
# these (Shell: price in pence, EPS in dollars), so per-share figures cannot be trusted.
MINOR_UNIT_CURRENCIES = frozenset({"GBp", "GBX", "ZAc", "ILA"})

# Dividend payments kept per ticker: three years of quarterlies, enough to read the
# cadence even across a skipped or rescheduled payment.
DIVIDEND_HISTORY_POINTS = 12
# Payment cadences a listed company actually uses: annual, semiannual, quarterly, monthly.
PAYMENTS_PER_YEAR = (1, 2, 4, 12)
# A dividend whose next payment is this many cadences overdue has been suspended.
SUSPENDED_AFTER_GAPS = 1.5


def offline() -> bool:
    """True when VALUE_SCREENER_OFFLINE=1: serve recorded cache files, never Yahoo.

    Read per call rather than at import so a harness (or a test) can flip it without
    reloading the module. The recorded cache files *are* the fake Yahoo: same format the
    live path writes, so a recording is just a cache directory someone kept.
    """
    return os.environ.get("VALUE_SCREENER_OFFLINE") == "1"


def _cache_path(ticker: str, kind: str) -> Path:
    return CACHE_DIR / f"{ticker.upper().replace('/', '_')}.{kind}.json"


def _read_cache(path: Path, ttl: float) -> dict | None:
    if ttl <= 0 or not path.exists():
        return None
    if time.time() - path.stat().st_mtime > ttl:
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        # A truncated cache file is a nuisance, not an error worth aborting a run for:
        # drop it and refetch.
        return None


def _write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, default=str))
    os.replace(tmp, path)


def _read_recorded(path: Path, symbol: str) -> dict:
    """A cache file in offline mode: any age is fine, absence is an error.

    TTLs are ignored because a recording is meant to be replayed long after it was
    made. A missing or unreadable file raises instead of falling back to the network --
    the whole point of offline mode is that nothing reaches Yahoo, and a silent live
    fetch would make a scenario test depend on today's prices.
    """
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{symbol}: no recorded data at {path} (offline mode)") from exc



def _number(value) -> float | None:
    """Coerce a provider value to a float, rejecting NaN and non-numerics.

    NaN matters specifically: pandas hands back float('nan') for missing statement rows,
    and NaN propagates silently through arithmetic to produce a fair value of nan that
    compares False against every threshold and lands in whichever branch is last.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if result != result else result


def annual_dividend(payments: list, as_of: date) -> float | None:
    """The current annual dividend per share, read off the actual payment history.

    Replaces Yahoo's `dividendRate`, which vanished from the feed in October 2026. Its
    `trailingAnnualDividendRate` is not a substitute: it read 1.30 for JNJ against a real
    5.36, and 0.28 for NVDA after the payout went to 0.25 a quarter.

    Quarterly and monthly payers are annualised from the latest payment, so a raise or a
    cut counts the day it is paid -- matching what `dividendRate` reported. Semiannual
    and annual payers are summed over the last year instead, because European interim
    and final dividends differ: Novo Nordisk pays 3.75 then 7.95, and doubling the latest
    payment would understate it by a third. None when there are too few payments to read
    a cadence, or the next one is overdue (Intel suspended in 2024).
    """
    dated = [(date.fromisoformat(day), amount) for day, amount in payments if amount > 0]
    if len(dated) < 2:
        return None
    recent = dated[-5:]
    gap = median((later[0] - earlier[0]).days for earlier, later in zip(recent, recent[1:]))
    if gap <= 0:
        return None
    per_year = min(PAYMENTS_PER_YEAR, key=lambda n: abs((365.25 / n) / gap - 1))
    if (as_of - dated[-1][0]).days > SUSPENDED_AFTER_GAPS * 365.25 / per_year:
        return None
    if per_year >= 4:
        return dated[-1][1] * per_year
    return sum(amount for _, amount in dated[-per_year:])


def _dividend_payments(handle) -> list[list]:
    """Recent dividend payments as [ISO ex-date, amount], oldest first."""
    try:
        series = handle.dividends
    except Exception:
        return []
    if series is None or series.empty:
        return []
    return [[day.date().isoformat(), float(amount)]
            for day, amount in series.tail(DIVIDEND_HISTORY_POINTS).items()
            if _number(amount)]


def _series(frame, row: str) -> list[float]:
    """One statement row as an oldest-first list, dropping years with no data.

    yfinance returns columns newest-first, and the five-year frames routinely carry a
    trailing all-NaN column for a year that was never filed.
    """
    if frame is None or getattr(frame, "empty", True) or row not in frame.index:
        return []
    values = [_number(v) for v in frame.loc[row].tolist()]
    return [v for v in reversed(values) if v is not None]


def _fx_history(base: str, target: str, period: str):
    """Daily closes of one `base` in `target`; empty when Yahoo has no such pair."""
    try:
        return yf.Ticker(f"{base}{target}=X").history(period=period)["Close"].dropna()
    except Exception:
        return pd.Series(dtype=float)


def _reporting_rate(quote: dict) -> float | None:
    """What one unit of the statements' currency is worth in the price's currency.

    ASML trades in dollars in New York and reports in euros. None means the figures
    cannot be put in one currency, and the models must abstain rather than mix them.
    """
    currency, reporting = quote.get("currency"), quote.get("financialCurrency")
    if currency in MINOR_UNIT_CURRENCIES:
        return None
    if not reporting or reporting == currency:
        return 1.0
    closes = _fx_history(reporting, currency, "5d")
    return None if closes.empty else float(closes.iloc[-1])


def _historical_pe(ticker: yf.Ticker, income_statement, fx=None) -> list[float]:
    """The multiple this stock actually traded at, at each fiscal year end.

    Computed from the close nearest each fiscal period end divided by that year's diluted
    EPS, rather than from any provider-supplied historical ratio: the ratio fields report
    a single point in time and there is no field for 'what it was five years ago'.

    Closes are split-adjusted but not dividend-adjusted. Subtracting later dividends from
    an old price gives a multiple nobody paid, and understates high yielders the most.

    `fx` converts EPS into the price's currency at each year end's own rate; None means
    both already share a currency.
    """
    if income_statement is None or getattr(income_statement, "empty", True):
        return []
    if "Diluted EPS" not in income_statement.index:
        return []
    try:
        prices = ticker.history(period="6y", auto_adjust=False)
    except Exception:
        return []
    if prices.empty:
        return []

    closes = prices["Close"]
    tolerance = f"{FISCAL_PRICE_TOLERANCE_DAYS}D"
    multiples = []
    for period_end in income_statement.columns:
        eps = _number(income_statement.loc["Diluted EPS", period_end])
        if not eps or eps <= 0:
            continue
        try:
            stamp = period_end.tz_localize(closes.index.tz) if period_end.tzinfo is None \
                else period_end.tz_convert(closes.index.tz)
            nearest = closes.index.get_indexer([stamp], method="nearest",
                                               tolerance=tolerance)[0]
        except (TypeError, ValueError, KeyError):
            continue
        if nearest == -1:
            continue
        if fx is not None:
            known = fx[fx.index.date <= period_end.date()]
            if known.empty:
                continue
            eps *= float(known.iloc[-1])
        multiples.append(float(closes.iloc[nearest]) / eps)
    return multiples


def _statements_payload(handle, quote: dict) -> tuple[dict, bool]:
    """Annual statement series, and whether they are complete enough to cache.

    Yahoo and yfinance drop rows without raising: in December 2026 `Diluted EPS` vanished
    and both P/E anchors went blank. Caching a gap like that keeps it for a week after the
    feed recovers. Funds have no statements at all, so for them empty is the real answer.
    """
    try:
        cashflow, income = handle.cashflow, handle.income_stmt
    except Exception:
        cashflow = income = None
    eps_history = _series(income, "Diluted EPS")
    currency, reporting = quote.get("currency"), quote.get("financialCurrency")
    fx = (_fx_history(reporting, currency, "6y")
          if reporting and reporting != currency else None)
    historical_pe = _historical_pe(handle, income, fx)
    quote_type = quote.get("quoteType")
    payload = {
        "fcf_history": _series(cashflow, "Free Cash Flow"),
        "eps_history": eps_history,
        "historical_pe": historical_pe,
    }
    if quote_type and quote_type != "EQUITY":
        return payload, True
    has_cashflow = cashflow is not None and not cashflow.empty
    # A company that never earned a profit legitimately has no multiples.
    has_multiples = bool(historical_pe) or all(eps <= 0 for eps in eps_history)
    return payload, has_cashflow and bool(eps_history) and has_multiples


def _insider_net_shares(transactions, as_of: date) -> float | None:
    """Net shares insiders bought on the open market over the last six months.

    Read off the transaction text. The `Ownership` column is D for direct and I for
    indirect holdings, not disposals, and Yahoo's own purchase summary counts stock
    grants. Grants, gifts and option exercises are not decisions to buy or sell.
    """
    if transactions is None or transactions.empty:
        return None
    cutoff = pd.Timestamp(as_of - timedelta(days=INSIDER_WINDOW_DAYS))
    recent = transactions[transactions["Start Date"] >= cutoff]
    text = recent["Text"].fillna("")
    bought = recent.loc[text.str.startswith("Purchase"), "Shares"].sum()
    sold = recent.loc[text.str.startswith("Sale"), "Shares"].sum()
    return float(bought - sold) or None


def _cell(frame, row: str, column: str) -> float | None:
    """One cell of an estimates table, or None if either axis is missing."""
    if frame is None or getattr(frame, "empty", True):
        return None
    if row not in frame.index or column not in frame.columns:
        return None
    return _number(frame.loc[row, column])


def _share_growth(ticker: yf.Ticker) -> float | None:
    """Annualised change in share count: dilution positive, buybacks negative.

    Splits are filtered rather than adjusted. yfinance's raw share series is not
    split-adjusted, so a 4:1 split appears as a 300% one-year issuance; any year-on-year
    step beyond a plausible issuance rate is dropped and the remaining span is used.
    """
    try:
        series = ticker.get_shares_full(start="2019-01-01")
    except Exception:
        return None
    if series is None or len(series) < 2:
        return None
    try:
        yearly = series.resample("YE").last().dropna()
    except Exception:
        return None
    counts = [float(v) for v in yearly.tolist() if v and v > 0]
    if len(counts) < 2:
        return None

    # Walk backwards from the latest, stopping at the first implausible step.
    usable = [counts[-1]]
    for earlier, later in zip(reversed(counts[:-1]), reversed(counts[1:])):
        if earlier <= 0 or abs(later / earlier - 1.0) > MAX_PLAUSIBLE_SHARE_CHANGE:
            break
        usable.insert(0, earlier)
    if len(usable) < 2:
        return None
    years = len(usable) - 1
    return (usable[-1] / usable[0]) ** (1.0 / years) - 1.0


def _forward_payload(ticker: yf.Ticker, info: dict) -> dict:
    """Analyst estimates, revision momentum, earnings date and insider flow.

    Every lookup is individually guarded: Yahoo serves these from separate endpoints and
    a small or foreign listing routinely has some and not others, which must degrade to
    a missing field rather than losing the whole forward payload.
    """
    payload: dict = {}

    try:
        estimates = ticker.earnings_estimate
        payload["eps_next_year"] = _cell(estimates, "+1y", "avg")
        # Estimates carry their own currency: euros for ASML, dollars for SAP.
        if "currency" in estimates.columns and "+1y" in estimates.index:
            payload["eps_currency"] = estimates.loc["+1y", "currency"]
        count = _cell(estimates, "+1y", "numberOfAnalysts")
        payload["analyst_count"] = int(count) if count else None
    except Exception:
        pass

    try:
        payload["revenue_growth_next_year"] = _cell(ticker.revenue_estimate, "+1y", "growth")
    except Exception:
        pass

    try:
        growth = ticker.growth_estimates
        # 'LTG' is the multi-year forecast and is frequently absent; +1y is the fallback.
        payload["long_term_growth"] = (_cell(growth, "LTG", "stockTrend")
                                       or _cell(growth, "+1y", "stockTrend"))
    except Exception:
        pass

    try:
        revisions = ticker.eps_revisions
        up = _cell(revisions, "+1y", "upLast30days")
        down = _cell(revisions, "+1y", "downLast30days")
        payload["revisions_up"] = int(up) if up is not None else None
        payload["revisions_down"] = int(down) if down is not None else None
    except Exception:
        pass

    try:
        trend = ticker.eps_trend
        current = _cell(trend, "+1y", "current")
        ago = _cell(trend, "+1y", "90daysAgo")
        if current and ago and ago > 0:
            payload["eps_drift_90d"] = current / ago - 1.0
    except Exception:
        pass

    payload["target_high"] = _number(info.get("targetHighPrice"))
    payload["target_low"] = _number(info.get("targetLowPrice"))

    try:
        calendar = ticker.calendar or {}
        dates = calendar.get("Earnings Date") or []
        if dates:
            # The date, not a countdown: a cached countdown is wrong by the next day.
            payload["earnings_date"] = dates[0].isoformat()
    except Exception:
        pass

    try:
        payload["insider_net_shares_6m"] = _insider_net_shares(
            ticker.insider_transactions, date.today())
    except Exception:
        pass

    return payload


def fetch(ticker: str, *, quote_ttl: float = QUOTE_TTL_SECONDS,
          statement_ttl: float = STATEMENT_TTL_SECONDS,
          forward_ttl: float = FORWARD_TTL_SECONDS,
          with_forward: bool = True) -> Fundamentals:
    """Everything the models need for one ticker, cached in three tiers.

    Quotes move every minute, analyst estimates a few times a month, annual statements
    four times a year -- one TTL for all three would either serve stale prices or
    refetch five years of financials to learn a stock moved twelve cents.

    Raises ValueError when the ticker has no price at all, which is how a typo or a
    delisting shows up; every other missing field is left as None for the anchors to
    abstain on.

    With VALUE_SCREENER_OFFLINE=1 the three cache files are the only source: TTLs are
    ignored, yfinance is never touched, and a missing file raises ValueError.
    """
    symbol = ticker.upper().strip()
    quote_file = _cache_path(symbol, "quote")
    statement_file = _cache_path(symbol, "statements")
    forward_file = _cache_path(symbol, "forward")

    if offline():
        quote = _read_recorded(quote_file, symbol)
        statements = _read_recorded(statement_file, symbol)
        forward_payload = _read_recorded(forward_file, symbol) if with_forward else None
        return _fundamentals(symbol, quote, statements, forward_payload)

    handle = None
    quote = _read_cache(quote_file, quote_ttl)
    if quote is None:
        handle = yf.Ticker(symbol)
        info = handle.info or {}
        quote = {k: info.get(k) for k in (
            "currentPrice", "regularMarketPrice", "previousClose", "shortName", "longName",
            "currency", "financialCurrency", "quoteType", "sector", "longBusinessSummary",
            "trailingEps", "bookValue",
            "freeCashflow", "sharesOutstanding", "totalCash", "totalDebt", "beta",
            "dividendRate", "payoutRatio", "returnOnEquity", "debtToEquity",
            "earningsGrowth", "targetMeanPrice", "targetHighPrice", "targetLowPrice")}
        quote["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        quote["dividends"] = _dividend_payments(handle)
        quote["reporting_rate"] = _reporting_rate(quote)
        _write_cache(quote_file, quote)

    statements = _read_cache(statement_file, statement_ttl)
    if statements is None:
        handle = handle or yf.Ticker(symbol)
        statements, complete = _statements_payload(handle, quote)
        if complete:
            _write_cache(statement_file, statements)

    forward_payload = None
    if with_forward:
        forward_payload = _read_cache(forward_file, forward_ttl)
        if forward_payload is None:
            handle = handle or yf.Ticker(symbol)
            forward_payload = _forward_payload(handle, quote)
            forward_payload["share_growth"] = _share_growth(handle)
            _write_cache(forward_file, forward_payload)

    return _fundamentals(symbol, quote, statements, forward_payload)


def _fundamentals(symbol: str, quote: dict, statements: dict,
                  forward_payload: dict | None) -> Fundamentals:
    """Normalise the three cached payloads into the model's input, however obtained."""
    price = (_number(quote.get("currentPrice")) or _number(quote.get("regularMarketPrice"))
             or _number(quote.get("previousClose")))
    if price is None or price <= 0:
        raise ValueError(f"{symbol}: no price available (delisted or unknown ticker?)")

    # Yahoo's `freeCashflow` summary field disagrees badly with the company's own cash
    # flow statement -- for MSFT it reported 16.5bn against a filed 67bn, which fed a
    # DCF that valued the share at a sixth of its price. The annual statement is the
    # audited number, so it wins; the summary field is only a fallback for companies
    # whose statements did not parse.
    fcf_history = [v for v in statements.get("fcf_history", []) if v is not None]
    free_cash_flow = fcf_history[-1] if fcf_history else _number(quote.get("freeCashflow"))

    # Everything below is put in the price's currency. Recordings made before the rate
    # was stored have no key and are taken as already matching.
    currency = quote.get("currency") or "USD"
    reporting = quote.get("financialCurrency") or currency
    rate = _number(quote.get("reporting_rate", 1.0))

    def converted(value: float | None) -> float | None:
        return value * rate if value is not None and rate is not None else None

    minor_unit = currency in MINOR_UNIT_CURRENCIES
    # Yahoo's book value is garbage when the currencies differ: 1.16 for ASML against
    # about 51 euros on its balance sheet.
    book_value = _number(quote.get("bookValue")) if reporting == currency else None

    # Yahoo's own `dividendRate` still wins if it ever returns; otherwise the rate is
    # read off the payment history as of the fetch date, so a replayed recording values
    # the same as on the day it was made.
    fetched_on = quote.get("fetched_at", "")[:10]
    as_of = date.fromisoformat(fetched_on) if fetched_on else date.today()
    dividend_rate = (_number(quote.get("dividendRate"))
                     or annual_dividend(quote.get("dividends") or [], as_of))
    if minor_unit:
        dividend_rate = None
    return Fundamentals(
        ticker=symbol,
        price=price,
        currency=currency,
        quote_type=quote.get("quoteType") or "EQUITY",
        name=quote.get("shortName") or quote.get("longName") or symbol,
        sector=quote.get("sector") or "",
        business_summary=quote.get("longBusinessSummary") or "",
        eps_trailing=None if minor_unit else _number(quote.get("trailingEps")),
        book_value_per_share=None if minor_unit else book_value,
        free_cash_flow=converted(free_cash_flow),
        shares_outstanding=_number(quote.get("sharesOutstanding")),
        total_cash=converted(_number(quote.get("totalCash"))),
        total_debt=converted(_number(quote.get("totalDebt"))),
        beta=_number(quote.get("beta")),
        dividend_rate=dividend_rate,
        # Derived from the rate rather than read from `dividendYield`, whose units have
        # changed between yfinance releases (0.32 meaning 0.32% in some, 32% in others).
        # A 100x error here would silently swing the dividend anchor by two orders.
        dividend_yield=(dividend_rate / price) if dividend_rate else None,
        payout_ratio=_number(quote.get("payoutRatio")),
        return_on_equity=_number(quote.get("returnOnEquity")),
        debt_to_equity=_number(quote.get("debtToEquity")),
        earnings_growth=_number(quote.get("earningsGrowth")),
        analyst_target=_number(quote.get("targetMeanPrice")),
        fcf_history=[] if rate is None else [v * rate for v in fcf_history],
        eps_history=[v for v in statements.get("eps_history", []) if v is not None],
        historical_pe=[v for v in statements.get("historical_pe", []) if v is not None],
        fetched_at=quote.get("fetched_at", ""),
        forward=_build_forward(forward_payload, as_of,
                               {reporting: rate, currency: None if minor_unit else 1.0}),
    )


def _build_forward(payload: dict | None, as_of: date,
                   rates: dict[str, float | None] | None = None) -> Forward | None:
    """Turn a cached forward payload into a Forward, ignoring keys it does not define.

    Tolerant of unknown keys so a cache written by a newer version does not crash an
    older one -- the cache outlives a single run by a day.

    `rates` maps a currency to its value in the price's currency. An estimate in a
    currency with no known rate is dropped.
    """
    if not payload:
        return None
    known = {f.name for f in dataclasses.fields(Forward)}
    forward = Forward(**{k: v for k, v in payload.items() if k in known})
    if rates and forward.eps_next_year is not None and payload.get("eps_currency"):
        rate = rates.get(payload["eps_currency"])
        forward.eps_next_year = None if rate is None else forward.eps_next_year * rate
    if payload.get("earnings_date"):
        forward.days_to_earnings = (date.fromisoformat(payload["earnings_date"]) - as_of).days
    return forward
