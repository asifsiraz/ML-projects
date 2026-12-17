import sqlite3
import unittest
from pathlib import Path

from triage.run import fit, load, normalize, prepare, replay


def post(i, text, label="negative", day=23, hour=10):
    return dict(tweet_id=str(i), text=text, airline_sentiment=label,
                negativereason="Late Flight" if label == "negative" else "",
                tweet_created=f"2015-02-{day} {hour:02d}:00:00 -0800")


class ReplayTests(unittest.TestCase):
    def test_checksum_rejects_wrong_input(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            load(Path(__file__))

    def test_normalize(self):
        self.assertEqual(normalize("@air  LATE https://example.com  again"), "late again")

    def test_chronological_deduplication(self):
        rows = [post(1, "@x delayed"), post(2, "@y delayed", day=22),
                post(3, "new"), post(3, "new"), post(4, "@air")]
        train, test, audit = prepare(rows)
        self.assertEqual([r[0] for r in train], ["delayed"])
        self.assertEqual([r[0] for r in test], ["new"])
        self.assertEqual(audit["repeated_ids"], 1)
        self.assertEqual(audit["empty_or_repeat"], 2)

    def test_conflicting_reason(self):
        r = post(1, "waiting")
        train, test, audit = prepare([r, dict(r, negativereason="longlines")])
        self.assertEqual(audit["conflicts"], 1)
        self.assertFalse(train or test)

    def test_scores_ignore_holdout_annotations(self):
        train = [(word, word == "late", {}) for word in ("late", "early") * 3]
        test = [("late", True, {"negativereason": "Late Flight"}), ("late", False, {})]
        a, b = fit(train, test)
        self.assertEqual(a, b)

    def test_hourly_capacity_and_ties(self):
        rows = [post(i, f"post {i}", "negative" if i in (4, 5) else "neutral",
                     hour=10 if i < 5 else 11) for i in range(9)]
        _, test, _ = prepare(rows)
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        replay(db, test, [0, 0, 0, 0, 1, 100, 0, 0, 0])
        # Four messages in hour two earn zero slots even for a high score.
        self.assertEqual(db.execute("SELECT * FROM performance WHERE pct=20").fetchone(),
                         (20, 1, 1, 2, 0, 1, 1))
        self.assertEqual(db.execute("SELECT * FROM performance WHERE pct=100").fetchone(),
                         (100, 9, 9, 2, 2, 2, 0))
        self.assertEqual(db.execute("SELECT priority FROM ranked WHERE id='0'").fetchone()[0], 2)
