#!/usr/bin/env python3
"""Screen a watchlist of stocks for a margin of safety against an estimated fair value.

This is a screener, not an oracle. It does not know the correct price of anything. What
it does is apply four independent valuation models to each stock, refuse to act when
they disagree, veto on business quality before considering price at all, and show its
working so the output can be argued with. A BUY here means "this passed a mechanical
filter and is worth reading the filings for", nothing more.

  ./value_screener.py                     # screen watchlist.json
  ./value_screener.py AAPL MSFT KO        # screen specific tickers
  ./value_screener.py --explain AAPL      # show every anchor and why it abstained
  ./value_screener.py --only BUY,WATCH    # just the actionable rows
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import history
import portfolio
import valuation
from market_data import (FORWARD_TTL_SECONDS, QUOTE_TTL_SECONDS,
                         STATEMENT_TTL_SECONDS, fetch)
from paths import DATA_DIR, REPO_DIR
from valuation import assess

# The real watchlist is gitignored: this repo is public and a tracked watchlist would
# publish which stocks its owner follows. A fresh clone falls back to the example so the
# screener runs out of the box. The example is code, so it stays with the code; the real
# list is data, so it follows VALUE_SCREENER_DATA_DIR.
WATCHLIST_PATH = DATA_DIR / "watchlist.json"
EXAMPLE_WATCHLIST_PATH = REPO_DIR / "watchlist.example.json"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "fare-monitor" / "config.json"  # shared with the other monitors


def resolve_config_path(environ=os.environ) -> Path:
    """The webhook config: MONITOR_CONFIG if set, else the file shared with the other
    monitors.

    The override exists so a test harness can point the post at a local fake webhook
    without editing the shared file every hourly job on this machine reads. An empty
    value counts as unset rather than as a path to the current directory.
    """
    override = environ.get("MONITOR_CONFIG")
    return Path(override).expanduser() if override else DEFAULT_CONFIG_PATH


CONFIG_PATH = resolve_config_path()

# Ordered worst-to-best so a sort by index puts the actionable rows last, where the eye
# lands after reading a long table.
VERDICT_ORDER = [valuation.AVOID, valuation.NO_DATA, valuation.EXPENSIVE,
                 valuation.FAIR, valuation.WATCH, valuation.BUY]

VERDICT_MARK = {
    valuation.BUY: "++",
    valuation.WATCH: " +",
    valuation.FAIR: "  ",
    valuation.EXPENSIVE: " -",
    valuation.AVOID: " x",
    valuation.NO_DATA: " ?",
}


def load_watchlist(path: Path) -> list[str]:
    """Tickers from watchlist.json, accepting either a bare list or a {"tickers": [...]}
    object so the file can grow metadata later without breaking older runs."""
    if not path.exists():
        if not EXAMPLE_WATCHLIST_PATH.exists():
            sys.exit(f"No watchlist at {path}. Create one, or pass tickers as arguments.")
        print(f"# No {path.name} yet -- screening {EXAMPLE_WATCHLIST_PATH.name}. "
              f"Copy it to {path.name} and edit; yours stays out of git.",
              file=sys.stderr)
        path = EXAMPLE_WATCHLIST_PATH
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        sys.exit(f"Malformed JSON in {path}: {exc}")
    tickers = payload.get("tickers", []) if isinstance(payload, dict) else payload
    if not tickers:
        sys.exit(f"{path} lists no tickers.")
    return [str(t).upper().strip() for t in tickers]


def format_row(a: valuation.Assessment) -> str:
    fair = f"{a.fair_value:>10,.2f}" if a.fair_value else f"{'--':>10}"
    margin = f"{a.margin_of_safety:>7.0%}" if a.margin_of_safety is not None else f"{'--':>7}"
    # Priority: a broken business first, then why the estimate is weak, then what is
    # coming. A row has space for one reason and these are in decreasing order of how
    # much they should change what you do next.
    reason = ""
    if a.gate_failures:
        reason = "; ".join(a.gate_failures)
    elif a.notes:
        reason = a.notes[0]
    elif a.flags:
        reason = "; ".join(a.flags)
    return (f"{VERDICT_MARK[a.verdict]} {a.ticker:<6} {a.price:>10,.2f} {fair} {margin}  "
            f"{a.verdict:<9} {reason[:44]}")


def format_explanation(a: valuation.Assessment) -> str:
    """Per-anchor breakdown, including the abstentions.

    The refusals are printed alongside the numbers on purpose: knowing that three of
    four models declined to value a company is the most useful thing the screener can
    say about it, and hiding abstentions would make a one-anchor guess look like a
    consensus.
    """
    lines = [f"\n{a.ticker} - {a.name}", f"  price {a.price:,.2f} {a.currency}"]
    for anchor in a.anchors:
        if anchor.value is None:
            lines.append(f"  {anchor.name:<9} {'abstained':>12}  ({anchor.detail})")
        else:
            implied = (anchor.value - a.price) / anchor.value
            lines.append(f"  {anchor.name:<9} {anchor.value:>12,.2f}  "
                         f"{implied:>6.0%} vs price  ({anchor.detail})")
    if a.fair_value:
        lines.append(f"  {'median':<9} {a.fair_value:>12,.2f}  "
                     f"{a.margin_of_safety:>6.0%} margin of safety")
    if a.analyst_target:
        lines.append(f"  {'analysts':<9} {a.analyst_target:>12,.2f}  (consensus target, for contrast)")
    for failure in a.gate_failures:
        lines.append(f"  GATE      {failure}")
    for note in a.notes:
        lines.append(f"  NOTE      {note}")
    for flag in a.flags:
        lines.append(f"  FLAG      {flag}")
    lines.append(f"  -> {a.verdict}")
    return "\n".join(lines)


def build_summary(results: list[valuation.Assessment], buy_margin: float) -> str:
    """The Discord message: only what changes a decision, plus the caveat."""
    actionable = [r for r in results if r.verdict in (valuation.BUY, valuation.WATCH)]
    if not actionable:
        return (f"Screened {len(results)} stocks: nothing at a "
                f"{buy_margin:.0%} margin of safety.")
    lines = [f"**Value screen** -- {len(actionable)} of {len(results)} stocks below "
             f"estimated fair value:"]
    for r in sorted(actionable, key=lambda x: -(x.margin_of_safety or 0)):
        lines.append(f"- **{r.ticker}** {r.price:,.2f} vs {r.fair_value:,.2f} est. "
                     f"({r.margin_of_safety:.0%} margin) - {r.verdict}")
    lines.append("_Estimates from four disagreeing models. Not advice; read the filings._")
    return "\n".join(lines)


def load_holdings(args) -> list[portfolio.Holding]:
    """Holdings from whichever source the flags name. Empty list means watchlist mode."""
    if args.portfolio:
        try:
            return portfolio.load_csv(Path(args.portfolio))
        except (OSError, ValueError) as exc:
            sys.exit(f"Could not read {args.portfolio}: {exc}")
    if args.from_yahoo:
        try:
            return portfolio.fetch_from_yahoo()
        except PermissionError as exc:
            sys.exit(f"No Yahoo session: {exc}")
        except Exception as exc:
            sys.exit(f"Yahoo portfolio fetch failed: {exc}")
    return []


def format_positions(results: list[valuation.Assessment],
                     holdings: list[portfolio.Holding]) -> str:
    """The holder's view: what to do with what is already owned.

    Printed as a second table rather than extra columns on the first, because the buy
    question and the hold question have different answers for the same stock -- a
    position can be simultaneously EXPENSIVE (do not buy more) and worth holding.

    `results` must be the whole screen, not the rows that survived --only: the verdict
    filter is a question about what to buy, and every position held still needs an
    answer and still counts towards the weights.
    """
    by_ticker = {r.ticker: r for r in results}
    owned = [h for h in holdings if h.is_position and h.ticker in by_ticker]
    if not owned:
        return ""

    total = sum(by_ticker[h.ticker].price * h.quantity
                for h in holdings if h.is_position and h.ticker in by_ticker)
    reviews = [portfolio.review(by_ticker[h.ticker], h, total) for h in owned]
    order = {portfolio.EXIT: 0, portfolio.TRIM: 1, portfolio.HOLD: 2, portfolio.ADD: 3}
    reviews.sort(key=lambda r: (order[r.action], -(r.market_value or 0)))

    lines = ["", f"{'HOLDINGS':<8} {'VALUE':>12} {'WEIGHT':>7} {'P/L':>8}  "
                 f"{'ACTION':<6} WHY"]
    for r in reviews:
        weight = f"{r.weight:>6.1%}" if r.weight is not None else f"{'--':>6}"
        pnl = f"{r.unrealised_pct:>7.0%}" if r.unrealised_pct is not None else f"{'--':>7}"
        lines.append(f"{r.ticker:<8} {r.market_value:>12,.0f} {weight} {pnl}  "
                     f"{r.action:<6} {r.rationale[:42]}")
    lines.append(f"{'TOTAL':<8} {total:>12,.0f}")

    flagged = [r for r in reviews if r.action in (portfolio.EXIT, portfolio.TRIM)]
    if flagged:
        at_risk = sum(r.market_value for r in flagged)
        lines.append(f"\n{len(flagged)} position(s) flagged, {at_risk / total:.0%} of "
                     f"portfolio value. Cost basis and tax are not considered here.")
    return "\n".join(lines)


def format_changes(results: list[valuation.Assessment], record_run: bool) -> str:
    """What moved since each ticker's last recorded run.

    Verdict crossings are listed first and unconditionally; they are the reason to run
    a screen on a schedule at all. Margin drift is reported only when it is large enough
    to be a change rather than a quote wobble.
    """
    connection = history.connect()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    moved = history.changes(connection, results, before=now)
    runs = history.run_count(connection)

    if record_run:
        history.record(connection, results, run_at=now)

    if not moved:
        connection.close()
        if runs == 0:
            return ("\nNo history yet. Re-run with --record to store this screen; "
                    "the next run will report what moved.")
        return "\nNothing recorded previously for these tickers."

    crossings = [c for c in moved if c.verdict_changed]
    drifted = [c for c in moved if not c.verdict_changed
               and c.margin_move is not None and abs(c.margin_move) >= 0.05]
    connection.close()

    if not crossings and not drifted:
        return f"\nNo material change against {len(moved)} previously recorded."

    lines = ["", "SINCE LAST RUN"]
    for c in sorted(crossings, key=lambda x: -(x.margin_to or -9)):
        lines.append(f"  {c.ticker:<10} {c.verdict_from} -> {c.verdict_to}"
                     f"   {c.describe()}")
    for c in sorted(drifted, key=lambda x: -abs(x.margin_move)):
        lines.append(f"  {c.ticker:<10} margin {c.margin_from:+.0%} -> {c.margin_to:+.0%}"
                     f"   {c.describe()}")
    return "\n".join(lines)


def format_trend(ticker: str) -> str:
    """One ticker's recorded timeline."""
    connection = history.connect()
    rows = history.trend(connection, ticker)
    connection.close()
    if not rows:
        return f"No recorded history for {ticker.upper()}. Run with --record first."

    lines = [f"{ticker.upper()} - {len(rows)} recorded run(s)",
             f"  {'WHEN':<20} {'PRICE':>10} {'FAIR EST':>10} {'MARGIN':>7}  VERDICT"]
    for row in rows:
        fair = f"{row['fair_value']:>10,.2f}" if row["fair_value"] else f"{'--':>10}"
        margin = f"{row['margin']:>7.0%}" if row["margin"] is not None else f"{'--':>7}"
        lines.append(f"  {row['run_at'][:19]:<20} {row['price']:>10,.2f} {fair} {margin}"
                     f"  {row['verdict']}" + (f"  UNRELIABLE: {row['note']}" if row["note"] else ""))
    return "\n".join(lines)


def index_results(results: list[valuation.Assessment]) -> str:
    """Store screened companies in the semantic index.

    Funds are excluded: an ETF's description is about a strategy rather than a business,
    so embedding it would return a tracker whenever someone searched for the industry it
    tracks.
    """
    import vector_index

    indexable = [r for r in results
                 if r.business_summary and r.verdict != valuation.NO_DATA]
    try:
        stored = vector_index.upsert(
            indexable, {r.ticker: r.business_summary for r in indexable})
    except vector_index.VectorIndexUnavailable as exc:
        return f"\nSemantic index unavailable: {exc}"
    skipped = len(results) - stored
    return (f"\nIndexed {stored} companies"
            + (f" ({skipped} skipped: no business description or not a company)"
               if skipped else "") + ".")


def format_neighbours(found, heading: str, show_similarity: bool = True) -> str:
    """Neighbour rows, showing each one's last verdict beside the similarity.

    The verdict is the point: knowing what resembles a company is trivia unless it comes
    with whether those companies screen well.

    The similarity column is dropped for a plain listing, where every row would read
    0.00 -- a column of zeroes invites the reader to interpret it.
    """
    if not found:
        return f"{heading}\n  nothing indexed yet -- run a screen with --index first."
    similarity_header = f"{'SIM':>5}  " if show_similarity else ""
    lines = [heading,
             f"  {'TICKER':<10} {similarity_header}{'PRICE':>10} {'MARGIN':>7}  "
             f"{'VERDICT':<10} NAME"]
    for n in found:
        margin = f"{n.margin:>7.0%}" if n.margin > -90 else f"{'--':>7}"
        similarity = f"{n.similarity:>5.2f}  " if show_similarity else ""
        lines.append(f"  {n.ticker:<10} {similarity}{n.price:>10,.2f} {margin}"
                     f"  {n.verdict:<10} {n.name[:32]}")
    return "\n".join(lines)


def run_vector_query(args) -> str:
    """Handle --similar / --find / --indexed."""
    import vector_index

    try:
        if args.similar:
            found = vector_index.similar(args.similar)
            return format_neighbours(found, f"Businesses most like {args.similar.upper()}:")
        if args.find:
            found = vector_index.search(args.find)
            return format_neighbours(found, f'Indexed companies matching "{args.find}":')
        return format_neighbours(vector_index.stored(), "Indexed companies:",
                                 show_similarity=False)
    except vector_index.VectorIndexUnavailable as exc:
        return f"Semantic index unavailable: {exc}"
    except LookupError as exc:
        return str(exc)




DISCORD_LIMIT = 2000


def split_message(text: str, limit: int = DISCORD_LIMIT) -> list[str]:
    """Break an over-long body on line boundaries.

    Discord rejects a body over the limit with an HTTP 400 rather than truncating it,
    so a watchlist that grew past thirty-odd rows would silently stop posting entirely.
    Splitting on newlines keeps a stock's row intact; a single line longer than the
    limit is hard-cut, which cannot happen with the rows built here but would otherwise
    loop forever.
    """
    chunks, current = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            chunks.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) + 1 > limit:
            # Only flush real content. When a hard-cut line lands exactly on the
            # boundary `current` is still empty, and posting an empty body is an HTTP
            # 400 from Discord -- the same failure this function exists to prevent.
            if current.strip():
                chunks.append(current.rstrip("\n"))
            current = ""
        current += line + "\n"
    if current.strip():
        chunks.append(current.rstrip("\n"))
    return chunks or [""]


def notify(message: str) -> None:
    """Post to Discord, splitting if the body exceeds the limit."""
    import requests

    if not CONFIG_PATH.exists():
        sys.exit(f"Missing config file: {CONFIG_PATH}")
    url = json.loads(CONFIG_PATH.read_text()).get("webhook_url")
    if not url:
        sys.exit(f"No 'webhook_url' key in {CONFIG_PATH}")
    for chunk in split_message(message):
        response = requests.post(url, json={"content": chunk}, timeout=30)
        response.raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tickers", nargs="*", help="Tickers to screen (default: watchlist.json)")
    parser.add_argument("--explain", action="store_true",
                        help="Show every anchor per stock, including abstentions")
    parser.add_argument("--only", default="",
                        help="Comma-separated verdicts to show, e.g. BUY,WATCH")
    parser.add_argument("--json", dest="as_json", action="store_true",
                        help="Emit machine-readable results instead of a table")
    parser.add_argument("--notify", action="store_true", help="Post a summary to Discord")
    parser.add_argument("--buy-margin", type=float, default=valuation.BUY_MARGIN,
                        help=f"Margin of safety required for BUY (default "
                             f"{valuation.BUY_MARGIN:.0%})")
    parser.add_argument("--risk-free", type=float, default=valuation.DEFAULT_RISK_FREE,
                        help="Risk-free rate used in the discount rate")
    parser.add_argument("--equity-premium", type=float, default=valuation.DEFAULT_EQUITY_PREMIUM,
                        help="Equity risk premium used in the discount rate")
    parser.add_argument("--terminal-growth", type=float, default=valuation.DEFAULT_TERMINAL_GROWTH,
                        help="Perpetual growth rate after year 10")
    parser.add_argument("--max-debt-to-equity", type=float, default=valuation.MAX_DEBT_TO_EQUITY,
                        help="Leverage gate, in percent (200 = 2.0x equity)")
    parser.add_argument("--no-cache", action="store_true", help="Refetch everything")
    parser.add_argument("--no-forward", action="store_true",
                        help="Ignore analyst estimates, revisions and share-count trend; "
                             "value on reported history alone")
    parser.add_argument("--record", action="store_true",
                        help="Store this run in history.db for later comparison")
    parser.add_argument("--changes", action="store_true",
                        help="Show what moved since each ticker's last recorded run")
    parser.add_argument("--trend", metavar="TICKER",
                        help="Print one ticker's recorded history and exit")
    parser.add_argument("--index", action="store_true",
                        help="Store each screened company and its verdict in the "
                             "semantic index (screen_index.db)")
    parser.add_argument("--similar", metavar="TICKER",
                        help="Find indexed companies whose business resembles this one")
    parser.add_argument("--find", metavar="TEXT",
                        help="Find indexed companies matching a plain-language "
                             'description, e.g. --find "power semiconductors"')
    parser.add_argument("--indexed", action="store_true",
                        help="List everything currently in the semantic index")
    parser.add_argument("--portfolio", metavar="CSV",
                        help="Screen a Yahoo Finance portfolio/watchlist export instead "
                             "of watchlist.json")
    parser.add_argument("--from-yahoo", action="store_true",
                        help="Screen the portfolio from your signed-in Yahoo session "
                             "(reuses a local Firefox login; no password needed)")
    parser.add_argument("--yahoo-status", action="store_true",
                        help="Report whether a reusable Yahoo login was found, and exit")
    args = parser.parse_args()

    if args.yahoo_status:
        ok, message = portfolio.session_status()
        print(("OK   " if ok else "NONE ") + message)
        sys.exit(0 if ok else 1)

    if args.trend:
        print(format_trend(args.trend))
        sys.exit(0)

    if args.similar or args.find or args.indexed:
        print(run_vector_query(args))
        sys.exit(0)

    holdings = load_holdings(args)
    tickers = ([t.upper() for t in args.tickers]
               or [h.ticker for h in holdings]
               or load_watchlist(WATCHLIST_PATH))
    quote_ttl = 0 if args.no_cache else QUOTE_TTL_SECONDS
    statement_ttl = 0 if args.no_cache else STATEMENT_TTL_SECONDS
    forward_ttl = 0 if args.no_cache else FORWARD_TTL_SECONDS

    results, failures = [], []
    for ticker in tickers:
        try:
            fundamentals = fetch(ticker, quote_ttl=quote_ttl, statement_ttl=statement_ttl,
                                 forward_ttl=forward_ttl,
                                 with_forward=not args.no_forward)
        except Exception as exc:
            # One unknown ticker must not abort a 30-stock run; collect and report.
            failures.append(f"{ticker}: {exc}")
            continue
        results.append(assess(
            fundamentals,
            risk_free=args.risk_free,
            equity_premium=args.equity_premium,
            terminal_growth=args.terminal_growth,
            max_debt_to_equity=args.max_debt_to_equity,
            buy_margin=args.buy_margin,
        ))

    # --only answers "what should I look at buying", so it filters the screening table
    # alone. The holdings table, change report, index and footer keep the full screen:
    # a held position does not stop needing an answer because its verdict was filtered.
    screened = results
    wanted = {v.strip().upper() for v in args.only.split(",") if v.strip()}
    if wanted:
        results = [r for r in results if r.verdict in wanted]
    results.sort(key=lambda r: (VERDICT_ORDER.index(r.verdict), r.margin_of_safety or -9))

    if args.as_json:
        print(json.dumps([{
            "ticker": r.ticker, "name": r.name, "price": r.price, "currency": r.currency,
            "verdict": r.verdict, "fair_value": r.fair_value,
            "margin_of_safety": r.margin_of_safety,
            "anchors": {a.name: a.value for a in r.anchors},
            "gate_failures": r.gate_failures, "notes": r.notes, "flags": r.flags,
        } for r in results], indent=2))
    elif args.explain:
        for r in results:
            print(format_explanation(r))
    else:
        print(f"   {'TICKER':<6} {'PRICE':>10} {'FAIR EST':>10} {'MARGIN':>7}  "
              f"{'VERDICT':<9} NOTE")
        for r in results:
            print(format_row(r))
        if any(h.is_position for h in holdings):
            print(format_positions(screened, holdings))

    # Under --json these go to stderr, so stdout stays parseable.
    report_stream = sys.stderr if args.as_json else sys.stdout
    if args.changes or args.record:
        print(format_changes(screened, record_run=args.record), file=report_stream)
    if args.index:
        print(index_results(screened), file=report_stream)

    for failure in failures:
        print(f" ! {failure}", file=sys.stderr)

    if not args.as_json:
        counts = {v: sum(1 for r in screened if r.verdict == v) for v in VERDICT_ORDER}
        shown = f" ({len(results)} shown)" if wanted else ""
        print(f"\n{len(screened)} screened{shown}: "
              + ", ".join(f"{n} {v.lower()}" for v, n in counts.items() if n))
        print("Fair values are estimates from disagreeing models, not price targets.")

    if args.notify:
        notify(build_summary(results, args.buy_margin))


if __name__ == "__main__":
    main()
