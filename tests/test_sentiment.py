import unittest

from trading_agents_lab.sentiment import (
    aggregate_headlines, classifier_accuracy, score_headline)


class TestSentiment(unittest.TestCase):
    def test_positive_headline(self):
        s = score_headline("Acme beats expectations as demand grows")
        self.assertEqual(s["label"], "positive")
        self.assertGreater(s["score"], 0.9)

    def test_negative_headline(self):
        s = score_headline("Acme misses forecasts and cuts jobs amid losses")
        self.assertEqual(s["label"], "negative")
        self.assertLess(s["score"], -0.9)

    def test_neutral_headline(self):
        s = score_headline("Acme holds its annual meeting this week")
        self.assertEqual(s["label"], "neutral")
        self.assertEqual(s["score"], 0.0)

    def test_aggregate(self):
        headlines = [
            {"headline": "Acme beats expectations as demand grows"},
            {"headline": "Acme misses forecasts and cuts jobs amid losses"},
            {"headline": "Acme holds its annual meeting this week"},
        ]
        agg = aggregate_headlines(headlines)
        self.assertEqual(agg["count"], 3)
        self.assertEqual(agg["positive"], 1)
        self.assertEqual(agg["negative"], 1)
        self.assertEqual(agg["neutral"], 1)
        self.assertAlmostEqual(agg["mean_score"], 0.0)

    def test_aggregate_empty(self):
        agg = aggregate_headlines([])
        self.assertEqual(agg["count"], 0)
        self.assertEqual(agg["mean_score"], 0.0)

    def test_accuracy_counts(self):
        headlines = [
            {"headline": "Acme beats expectations as demand grows",
             "label": "positive"},
            {"headline": "Acme holds its annual meeting this week",
             "label": "neutral"},
            # A mixed headline the lexicon reads as neutral-positive;
            # the ground truth says negative, so this one is a miss by
            # design of the fixture.
            {"headline": "Acme cuts jobs even as a new product wins approval",
             "label": "negative"},
        ]
        acc = classifier_accuracy(headlines)
        self.assertEqual(acc["n"], 3)
        self.assertEqual(acc["correct"], 2)
        self.assertAlmostEqual(acc["accuracy"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
