import unittest
from unittest.mock import patch
from io import BytesIO
import numpy as np

from airline_reviews.evaluate import evaluate
from tiny_gpt.model import Decoder
from trip_planner.plan import plan, rank_local


class ModelTests(unittest.TestCase):
    def test_future_tokens_cannot_change_prefix(self):
        model = Decoder(5)
        a = model.forward(np.array([1, 2, 3, 4]))
        b = model.forward(np.array([1, 2, 4, 0]))
        np.testing.assert_allclose(a[:2], b[:2], atol=1e-12)

    def test_all_parameter_gradients(self):
        model = Decoder(5, context=4, width=4, heads=2)
        ids, targets = np.array([1, 2, 1, 3]), np.array([2, 1, 3, 4])
        _, grads = model.forward(ids, targets)
        eps = 1e-6
        for key, param in model.p.items():
            for index, value in np.ndenumerate(param):
                param[index] = value + eps
                plus = model.forward(ids, targets)[0]
                param[index] = value - eps
                minus = model.forward(ids, targets)[0]
                param[index] = value
                self.assertAlmostEqual((plus-minus)/(2*eps), grads[key][index],
                                       places=5, msg=f"{key} {index}")


class PlannerTests(unittest.TestCase):
    def test_maximize_days_before_preference(self):
        result = plan("Goa", 2, 1100, "rain", lambda *_: [3, 1, 0, 2])
        self.assertEqual(result["total_inr"], 1100)
        self.assertEqual(result["unfilled_days"], 0)

    def test_incomplete_trip(self):
        result = plan("Goa", 3, 500)
        self.assertEqual(result["unfilled_days"], 2)
        self.assertEqual(len(result["warnings"]), 2)

    def test_reject_bad_requests(self):
        for args in [("Goa", 0, 1), ("Goa", 1, -1), ("Delhi", 1, 500)]:
            with self.assertRaises(ValueError):
                plan(*args)

    def test_fallback(self):
        def timeout(*_):
            raise TimeoutError
        for ranker in [timeout, lambda *_: [0, 0, 2, 3], lambda *_: [False, 1, 2, 3]]:
            result = plan("Hyderabad", 1, 1500, "rain", ranker)
            self.assertEqual(result["ranking"], "rules")
            self.assertEqual(result["total_inr"], 800)
            self.assertTrue(result["warnings"])

    @patch("trip_planner.plan.urlopen")
    def test_model_response(self, mock):
        mock.return_value = BytesIO(b'{"response":"{\\"ids\\":[3,2,1,0]}"}')
        result = plan("Goa", 1, 1500, ranker=lambda *a: rank_local("test", "cooking", *a))
        self.assertEqual(result["ranking"], "local model")
        self.assertEqual(result["total_inr"], 1200)


class ReviewTests(unittest.TestCase):
    def test_conflict(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            evaluate([dict(reviews="Good", sentiment="positive"),
                      dict(reviews=" good ", sentiment="negative")])

    def test_report(self):
        data = [dict(reviews=f"{label} flight {i}", sentiment=label)
                for label in ("positive", "negative") for i in range(15)]
        self.assertIn("macro avg", evaluate(data + data))


if __name__ == "__main__":
    unittest.main()
