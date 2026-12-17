import csv
from http.client import IncompleteRead
from pathlib import Path
import sqlite3
import unittest

from airline_reviews.evaluate import clean, evaluate, themes
from booking_sql.report import build, report, validate
from tiny_gpt.model import Decoder
from trip_planner.plan import plan

ROOT = Path(__file__).parent


class BookingTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        build(self.db)

    def test_monthly(self):
        rows = self.db.execute("SELECT * FROM monthly ORDER BY month").fetchall()
        self.assertEqual(rows, [("2026-01", 3, 3, 11000, None),
                                ("2026-02", 3, 2, 13200, 20.0),
                                ("2026-03", 4, 4, 15700, 18.94)])

    def test_cohort_distinct_buyers(self):
        query = "SELECT active FROM retention WHERE cohort='2026-01' ORDER BY month"
        self.assertEqual(self.db.execute(query).fetchall(), [(3,), (1,), (1,)])

    def test_refunds(self):
        ledger = dict(self.db.execute("SELECT id, net_inr FROM ledger"))
        self.assertEqual(ledger[1], 3000)
        self.assertEqual(ledger[8], 0)
        self.assertNotIn(4, ledger)
        self.db.execute("INSERT INTO refunds VALUES (5, 8, 1)")
        with self.assertRaises(ValueError):
            validate(self.db)

    def test_empty_month(self):
        self.db.execute("UPDATE bookings SET status='cancelled' WHERE booked LIKE '2026-02%'")
        rows = self.db.execute("SELECT net_inr, growth_pct FROM monthly ORDER BY month").fetchall()
        self.assertEqual(rows[1:], [(0, -100.0), (15700, None)])

    def test_snapshot(self):
        self.assertEqual(report(self.db), (ROOT / "booking_sql/results.md").read_text().strip())


class EdgeTests(unittest.TestCase):
    def test_token_validation(self):
        for invalid in ([-1], [3], [0.1], [[1]], []):
            with self.assertRaises(ValueError):
                Decoder(3).forward(invalid)

    def test_target_validation(self):
        with self.assertRaises(ValueError):
            Decoder(3).forward([1, 2], [0])

    def test_model_dimensions(self):
        for heads in (0, -1, 3):
            with self.assertRaises(ValueError):
                Decoder(5, heads=heads)

    def test_network_interruption(self):
        def interrupted(*args):
            raise IncompleteRead(b"")
        self.assertEqual(plan(" Goa ", 1, 500, ranker=interrupted)["ranking"], "rules")

    def test_planner_invariants(self):
        for city in ("Goa", "Hyderabad"):
            for days in range(1, 5):
                for budget in range(0, 4001, 50):
                    result = plan(city, days, budget)
                    items = result["itinerary"]
                    self.assertLessEqual(result["total_inr"], budget)
                    self.assertEqual(sum(x["cost_inr"] for x in items), result["total_inr"])
                    self.assertEqual(len({x["activity"] for x in items}), len(items))
                    self.assertEqual(days, len(items) + result["unfilled_days"])

    def test_theme_boundaries(self):
        counts = themes({"crew crew late bag plate": "mixed", "plate": "negative"})
        self.assertEqual(counts["crew"]["mixed"], 1)
        self.assertEqual(counts["delays"]["negative"], 0)
        self.assertEqual(counts["baggage"]["mixed"], 1)

    def test_dedup(self):
        rows = [dict(reviews=r, sentiment="positive") for r in ["Good  Meal", "good meal"]]
        self.assertEqual(clean(rows), {"good meal": "positive"})

    def test_insufficient_data(self):
        with self.assertRaisesRegex(ValueError, "five unique"):
            evaluate([dict(reviews="good", sentiment="yes"), dict(reviews="bad", sentiment="no")])

    def test_nlp_snapshot(self):
        with (ROOT / "airline_reviews/sample.csv").open() as f:
            output = evaluate(csv.DictReader(f))
        self.assertEqual(output, (ROOT / "airline_reviews/results.txt").read_text().rstrip())
