#!/usr/bin/env python3
"""Post the day's screen to Discord at the opening bell, on days the market opens.

Scheduled by cron across a window rather than at a fixed hour, because this machine
runs on Europe/Dublin and the exchange on America/New_York, and the two switch daylight
saving on different dates -- a line pinned to 14:30 local is an hour wrong for about
four weeks a year. Cron polls; market_clock decides. See the footer of this file for the
crontab line.

Two guards keep a polling schedule from becoming a spamming one: the run aborts unless
the moment really is just after the bell on a trading day, and a state file records the
exchange date already posted so a second tick in the same window is a no-op.

The message leads with what *changed*. A list of verdicts is the same most mornings and
gets skimmed into invisibility; a crossing into BUY, or a holding that just failed a
quality gate, is the reason to have opened the notification at all.
"""

import argparse
import fcntl
import json
import os
import sys
from datetime import datetime, timezone

import requests

import history
import market_clock
import valuation
from market_data import fetch
from paths import DATA_DIR
from valuation import assess
from value_screener import WATCHLIST_PATH, load_watchlist, notify

STATE_DIR = DATA_DIR / "state"
STATE_PATH = STATE_DIR / "market_open_posted.json"
LOCK_PATH = STATE_DIR / "market_open.lock"

# Discord rejects a body over 2000 characters outright rather than truncating it, so the
# message is built to a budget instead of hoping it fits.
DISCORD_LIMIT = 2000

# How long after the bell a run still counts as "at the open". Generous enough to
# absorb cron granularity, a slow fetch or a missed tick; short enough that a machine
# woken at lunchtime does not post a stale "market open" note.
DEFAULT_TOLERANCE_MINUTES = 45


def log(message: str) -> None:
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {message}")


def load_state() -> dict:
    if not STATE_PATH.exists():
        return {}
    try:
        return json.loads(STATE_PATH.read_text())
    except json.JSONDecodeError:
        # A truncated state file would otherwise block every future run. Losing the
        # record costs one duplicate post; refusing to run costs every post after it.
        log(f"State file {STATE_PATH} is unreadable; treating as empty.")
        return {}


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, STATE_PATH)


def already_posted(state: dict, session: str) -> bool:
    return state.get("last_session") == session


def screen(tickers: list[str]) -> tuple[list, list[str]]:
    results, failures = [], []
    for ticker in tickers:
        try:
            # Never a cached price: one stored by a manual run before the bell would be
            # posted as the opening price.
            results.append(assess(fetch(ticker, quote_ttl=0)))
        except Exception as exc:
            # One dead ticker must not cost the whole morning's message.
            failures.append(f"{ticker}: {exc}")
    return results, failures


def build_message(results: list, changes: list, session: str,
                  failures: list[str]) -> str:
    """The morning post: what changed, then a call on every stock on the list.

    Grouped by recommendation rather than listed alphabetically, because the grouping
    is the answer -- a flat table of thirty-three rows makes the reader do the sorting
    that the screener exists to do for them.

    Length is not managed here. Discord rejects an over-long body outright, so the
    caller splits on line boundaries; truncating instead would drop whichever stocks
    happened to sort last.
    """
    crossings = [c for c in changes if c.verdict_changed]
    graded = [(r, *valuation.recommendation(r)) for r in results]

    lines = [f"**Market open** - {session} - {len(results)} screened"]

    dead = valuation.dead_anchors(results)
    if dead:
        lines.append(f"**WARNING: no data for {', '.join(dead)} on any stock.** The feed "
                     f"has probably changed; treat today's calls as unreliable.")

    if crossings:
        lines.append("")
        lines.append("__Changed since last run__")
        for change in crossings:
            lines.append(f"- **{change.ticker}** {change.verdict_from} -> "
                         f"{change.verdict_to} ({change.describe()})")

    for action, label in ((valuation.RECOMMEND_BUY, "BUY"),
                          (valuation.RECOMMEND_WATCH, "WATCH / potential buy"),
                          (valuation.RECOMMEND_HOLD, "HOLD"),
                          (valuation.RECOMMEND_SELL, "SELL / would not own"),
                          (valuation.RECOMMEND_NONE, "No call")):
        group = [(r, reason) for r, act, reason in graded if act == action]
        if not group:
            continue
        # Best margin first inside each group, so the strongest case leads.
        group.sort(key=lambda pair: -(pair[0].margin_of_safety or -9))
        lines.append("")
        lines.append(f"__{label} ({len(group)})__")
        for result, reason in group:
            lines.append(f"`{result.ticker:<9}` {result.price:>9,.2f} - {reason}")
    dividend_candidates = [
        (result, action, reason)
        for result, action, reason in graded
        if action in (valuation.RECOMMEND_BUY, valuation.RECOMMEND_WATCH)
        and result.dividend_yield is not None and result.dividend_yield > 0
    ]
    dividend_candidates.sort(
        key=lambda item: (-item[0].dividend_yield,
                          -(item[0].margin_of_safety or -9)))
    if dividend_candidates:
        top_dividend_candidates = dividend_candidates[:10]
        lines.append("")
        lines.append(f"__Top dividend-yield buy opportunities "
                     f"({len(top_dividend_candidates)})__")
        for result, action, reason in top_dividend_candidates:
            annual = (f"; {result.currency} {result.dividend_rate:,.2f}/share annually"
                      if result.dividend_rate is not None else "")
            lines.append(f"`{result.ticker:<9}` {action} - "
                         f"{result.dividend_yield:.1%} yield{annual} - {reason}")
        lines.append("_Ranked by dividend yield; BUY/WATCH criteria still apply._")


    if failures:
        lines.append("")
        lines.append(f"_{len(failures)} could not be fetched: "
                     + ", ".join(f.split(":")[0] for f in failures) + "_")

    lines.append("")
    lines.append("_SELL means 'not worth owning at this price' -- no cost basis or tax "
                 "is modelled. Estimates come from disagreeing models. Not advice._")
    return "\n".join(lines)


def report_total_failure(failures: list[str], state: dict, session: str,
                         dry_run: bool) -> None:
    """Log why nothing could be screened, and say so on Discord once per session.

    Later ticks in the window still retry, so the alert must not mark the session posted.
    """
    for failure in failures:
        log(f"  fetch failed: {failure}")
    message = (f"**Market open** - {session} - screen failed: none of {len(failures)} "
               f"tickers could be fetched. First error: {failures[0][:300]}")
    if dry_run:
        print(message)
        return
    if state.get("alerted_session") == session:
        return
    try:
        notify(message)
    except requests.RequestException as exc:
        # Usually the same outage that stopped the fetches. Only the type is logged: the
        # exception text contains the webhook URL, which is a credential.
        log(f"Could not send the failure alert: {type(exc).__name__}")
        return
    save_state({**state, "alerted_session": session})


def parse_when(text: str) -> datetime:
    """An ISO timestamp for --now, rejected unless it carries a zone.

    A naive value would be read as UTC and put the simulated bell an hour out, which is
    exactly the class of bug this flag exists to catch.
    """
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        sys.exit(f"--now: not an ISO 8601 timestamp: {text!r}")
    if moment.tzinfo is None:
        sys.exit("--now: include a timezone offset, e.g. 2026-09-21T13:30:00+00:00")
    return moment


def run(args) -> int:
    # A time-gated job that can only be exercised at 14:30 on a weekday is a job whose
    # scheduling is never tested until it silently fails. --now makes the gate reachable.
    now = parse_when(args.now) if args.now else datetime.now(timezone.utc)
    elapsed = market_clock.minutes_since_open(now)
    local = market_clock.exchange_now(now)
    session = local.date().isoformat()

    if not args.force:
        if elapsed is None:
            log(f"{session} is not a trading day (weekend or NYSE holiday). "
                f"Next open {market_clock.next_open(now):%Y-%m-%d %H:%M %Z}.")
            return 0
        if not market_clock.is_opening_window(now, args.tolerance):
            log(f"Not the opening window: {elapsed:+.0f} min from the bell "
                f"(tolerance {args.tolerance}). Nothing to do.")
            return 0

    state = load_state()
    if already_posted(state, session) and not args.force:
        log(f"Already posted for {session}.")
        return 0

    tickers = load_watchlist(WATCHLIST_PATH)
    log(f"Screening {len(tickers)} tickers for {session}.")
    results, failures = screen(tickers)
    if not results:
        log("No results; not posting.")
        report_total_failure(failures, state, session, args.dry_run)
        return 1

    connection = history.connect()
    stamp = now.isoformat(timespec="seconds")
    changes = history.changes(connection, results, before=stamp)
    message = build_message(results, changes, session, failures)

    if args.dry_run:
        connection.close()
        print(message)
        return 0

    # Recorded only once delivered. Recording first would make the retry after a failed
    # post compare against itself and drop the day's verdict changes.
    notify(message)
    save_state({"last_session": session, "posted_at": stamp})
    history.record(connection, results, run_at=stamp)
    connection.close()
    log(f"Posted {len(results)} results for {session}.")
    for failure in failures:
        log(f"  fetch failed: {failure}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true",
                        help="Ignore the market-hours and once-a-day guards")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the message instead of posting it; records nothing")
    parser.add_argument("--tolerance", type=int, default=DEFAULT_TOLERANCE_MINUTES,
                        help=f"Minutes after the bell still counted as the open "
                             f"(default {DEFAULT_TOLERANCE_MINUTES})")
    parser.add_argument("--now", metavar="ISO8601",
                        help="Pretend it is this moment, to exercise the market-hours "
                             "gate without waiting for the bell (e.g. "
                             "2026-09-21T13:30:00+00:00)")
    args = parser.parse_args()

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lock:
        try:
            # A slow run must be skipped, not queued: two overlapping runs would post
            # the same morning twice.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("Another run holds the lock; skipping this tick.")
            sys.exit(0)
        sys.exit(run(args))


if __name__ == "__main__":
    main()

# Crontab: poll every 15 minutes across both possible local hours for the bell, and let
# market_clock decide which tick is the real one. 13:xx and 14:xx Dublin cover 09:30 New
# York on either side of the daylight-saving mismatch.
#
#   */15 13,14 * * 1-5 /usr/bin/python3 \
#     /home/rogerio/Documents/repos/value-screener/market_open_monitor.py \
#     >> /home/rogerio/Documents/repos/value-screener/market_open.log 2>&1
