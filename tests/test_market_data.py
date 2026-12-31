"""Tests for provider normalisation in market_data.

Run with: python3 -m unittest discover -s tests

The payment series are real Yahoo data. Yahoo dropped `dividendRate` from the quote in
October 2026 and every dividend anchor went blank while the morning post kept going
out, so the annual rate is now derived from the payments themselves.
"""

import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import market_data  # noqa: E402
from market_data import annual_dividend  # noqa: E402

AS_OF = date(2026, 10, 16)

KO = [["2025-06-13", 0.51], ["2025-09-15", 0.51], ["2025-12-01", 0.51],
      ["2026-03-13", 0.53], ["2026-06-15", 0.53], ["2026-09-15", 0.53]]
NOVO = [["2024-08-15", 3.5], ["2025-03-28", 7.9], ["2025-08-15", 3.75],
        ["2026-03-27", 7.95], ["2026-08-14", 3.75]]
INTC = [["2023-11-06", 0.125], ["2024-02-06", 0.125], ["2024-05-06", 0.125],
        ["2024-08-07", 0.125]]
O = [["2026-05-29", 0.271], ["2026-06-30", 0.271], ["2026-07-31", 0.271],
     ["2026-08-31", 0.271], ["2026-09-30", 0.272]]


class AnnualDividend(unittest.TestCase):
    def test_a_quarterly_raise_counts_from_the_first_raised_payment(self):
        """KO raised to 0.53: Yahoo's old rate read 2.12, the trailing sum only 2.08."""
        self.assertAlmostEqual(annual_dividend(KO, AS_OF), 2.12)

    def test_monthly_payers_annualise_twelve_times(self):
        self.assertAlmostEqual(annual_dividend(O, AS_OF), 0.272 * 12)

    def test_uneven_interim_and_final_payments_are_summed(self):
        """Doubling Novo's 3.75 interim would understate its 11.70 by a third."""
        self.assertAlmostEqual(annual_dividend(NOVO, AS_OF), 3.75 + 7.95)

    def test_a_suspended_dividend_is_no_dividend(self):
        """Intel's last payment was August 2024; annualising it would invent a yield."""
        self.assertIsNone(annual_dividend(INTC, AS_OF))

    def test_one_payment_has_no_readable_cadence(self):
        self.assertIsNone(annual_dividend([["2026-09-15", 0.53]], AS_OF))


class Normalisation(unittest.TestCase):
    QUOTE = {"currentPrice": 92.0, "fetched_at": "2026-10-16T13:30:00Z", "dividends": KO}

    def test_the_rate_comes_from_payments_when_yahoo_omits_it(self):
        f = market_data._fundamentals("KO", self.QUOTE, {}, None)
        self.assertAlmostEqual(f.dividend_rate, 2.12)
        self.assertAlmostEqual(f.dividend_yield, 2.12 / 92.0)

    def test_yahoos_rate_wins_when_present(self):
        f = market_data._fundamentals("KO", dict(self.QUOTE, dividendRate=2.04), {}, None)
        self.assertEqual(f.dividend_rate, 2.04)

    def test_staleness_is_judged_at_fetch_time_not_replay_time(self):
        """A recording replayed a year later must value as it did the day it was made."""
        f = market_data._fundamentals("INTC", {"currentPrice": 30.0, "dividends": INTC,
                                               "fetched_at": "2024-09-01T13:30:00Z"},
                                      {}, None)
        self.assertAlmostEqual(f.dividend_rate, 0.5)


class FakeTicker:
    """The slice of yf.Ticker the statement path reads, in yfinance's own frame shapes."""

    YEARS = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31"])

    def __init__(self, eps=(3.0, 2.5, 2.0)):
        self.info = {"currentPrice": 70.0, "quoteType": "EQUITY"}
        self.dividends = pd.Series(dtype=float)
        self.cashflow = pd.DataFrame([[5e9, 4e9, 3e9]], index=["Free Cash Flow"],
                                     columns=self.YEARS)
        rows = {"Net Income": [9e9, 8e9, 7e9]}
        if eps:
            rows["Diluted EPS"] = list(eps)
        self.income_stmt = pd.DataFrame.from_dict(rows, orient="index", columns=self.YEARS)

    def history(self, period, auto_adjust):
        index = pd.date_range("2023-01-01", "2026-01-31", tz="America/New_York")
        # Dividend adjustment lowers old closes; a real multiple uses what was paid.
        return pd.DataFrame({"Close": 50.0 if auto_adjust else 60.0}, index=index)


class Statements(unittest.TestCase):
    def setUp(self):
        self.cache = Path(tempfile.mkdtemp())
        for patcher in (mock.patch.object(market_data, "CACHE_DIR", self.cache),
                        mock.patch.dict(os.environ, {"VALUE_SCREENER_OFFLINE": ""})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def fetch(self, handle):
        with mock.patch.object(market_data.yf, "Ticker", return_value=handle):
            return market_data.fetch("KO", with_forward=False)

    def test_multiples_use_the_price_actually_paid(self):
        self.assertEqual(self.fetch(FakeTicker()).historical_pe, [20.0, 24.0, 30.0])

    def test_missing_eps_is_not_cached_and_recovers_on_the_next_run(self):
        self.assertEqual(self.fetch(FakeTicker(eps=None)).historical_pe, [])
        self.assertEqual(len(self.fetch(FakeTicker()).historical_pe), 3)

    def test_a_company_that_never_earned_is_complete(self):
        self.fetch(FakeTicker(eps=(-1.0, -2.0, -3.0)))
        self.assertTrue((self.cache / "KO.statements.json").exists())

    def test_a_fund_without_statements_is_complete(self):
        fund = FakeTicker()
        fund.info["quoteType"] = "ETF"
        fund.cashflow = fund.income_stmt = pd.DataFrame()
        self.fetch(fund)
        self.assertTrue((self.cache / "KO.statements.json").exists())


class Currencies(unittest.TestCase):
    """ASML's New York line: dollar price, euro statements and estimates."""

    QUOTE = {"currentPrice": 1000.0, "currency": "USD", "financialCurrency": "EUR",
             "reporting_rate": 1.1, "trailingEps": 40.0, "bookValue": 1.16,
             "totalCash": 100.0, "totalDebt": 50.0, "dividendRate": 9.0}
    STATEMENTS = {"fcf_history": [10.0, 20.0], "historical_pe": [30.0, 40.0]}

    def build(self, eps_currency="EUR", **quote):
        return market_data._fundamentals("ASML", dict(self.QUOTE, **quote), self.STATEMENTS,
                                         {"eps_next_year": 50.0, "eps_currency": eps_currency})

    def test_reported_figures_are_converted_and_price_figures_are_not(self):
        f = self.build()
        self.assertAlmostEqual(f.free_cash_flow, 22.0)
        self.assertAlmostEqual(f.total_cash, 110.0)
        self.assertAlmostEqual(f.total_debt, 55.0)
        self.assertAlmostEqual(f.forward.eps_next_year, 55.0)
        self.assertEqual((f.eps_trailing, f.dividend_rate), (40.0, 9.0))
        self.assertIsNone(f.book_value_per_share)

    def test_an_estimate_already_in_the_price_currency_is_left_alone(self):
        """SAP reports in euros but its New York estimates are in dollars."""
        self.assertEqual(self.build(eps_currency="USD").forward.eps_next_year, 50.0)

    def test_an_unknown_rate_drops_figures_instead_of_mixing_currencies(self):
        f = self.build(reporting_rate=None)
        self.assertEqual((f.free_cash_flow, f.fcf_history, f.total_debt), (None, [], None))
        self.assertIsNone(f.forward.eps_next_year)

    def test_a_pence_listing_has_nothing_to_value(self):
        for reporting in ("GBP", "USD", "GBp"):
            f = self.build(eps_currency=reporting, currency="GBp",
                           financialCurrency=reporting, reporting_rate=None)
            self.assertEqual((f.eps_trailing, f.book_value_per_share, f.free_cash_flow,
                              f.dividend_rate, f.forward.eps_next_year), (None,) * 5)

    def test_historical_multiples_use_each_years_own_rate(self):
        company = FakeTicker()
        rates = pd.Series([2.0, 1.0, 0.5], index=pd.to_datetime(
            ["2023-12-29", "2024-12-31", "2025-12-31"]).tz_localize("Europe/London"))
        multiples = market_data._historical_pe(company, company.income_stmt, rates)
        self.assertEqual(multiples, [40.0, 24.0, 15.0])


class Insiders(unittest.TestCase):
    def net(self, *rows):
        frame = pd.DataFrame(rows, columns=["Shares", "Text", "Ownership", "Start Date"])
        frame["Start Date"] = pd.to_datetime(frame["Start Date"])
        return market_data._insider_net_shares(frame, date(2026, 12, 31))

    def test_direct_purchases_are_buying(self):
        """RSG: 7m shares bought directly were reported as heavy insider selling."""
        self.assertEqual(self.net(
            (1000, "Purchase at price 210.00 per share.", "D", "2026-11-02"),
            (300, "Sale at price 215.00 per share.", "I", "2026-10-02")), 700)

    def test_grants_gifts_and_exercises_are_ignored(self):
        self.assertIsNone(self.net(
            (500, "Stock Award(Grant) at price 0.00 per share.", "D", "2026-12-01"),
            (900, "Stock Gift at price 0.00 per share.", "I", "2026-12-01"),
            (700, "Conversion of Exercise of derivative security at price 9 per share.",
             "D", "2026-12-01"),
            (100, None, "D", "2026-12-01")))

    def test_trades_older_than_six_months_are_ignored(self):
        self.assertIsNone(self.net((100, "Sale at price 5.00 per share.", "D", "2026-06-01")))


class EarningsCountdown(unittest.TestCase):
    def test_a_cached_date_counts_down_from_the_quote_not_the_cache(self):
        for day, expected in (("2026-10-16", 4), ("2026-10-17", 3)):
            quote = {"currentPrice": 92.0, "fetched_at": f"{day}T13:30:00Z"}
            f = market_data._fundamentals("KO", quote, {}, {"earnings_date": "2026-10-20"})
            self.assertEqual(f.forward.days_to_earnings, expected)

    def test_a_daily_run_finds_yesterdays_estimates_expired(self):
        """Yesterday's run may have reached this ticker seconds later than today's."""
        self.assertLess(market_data.FORWARD_TTL_SECONDS, 86400 - 3600)


if __name__ == "__main__":
    unittest.main()
