"""Independent checks of the comparison and its boundary cases."""

import unittest

from . import review


class ReviewTests(unittest.TestCase):
    def test_error_partition(self):
        queued, other = review.calculate()
        self.assertEqual((queued.value, other.value), (8, 9))
        self.assertEqual((queued.detail, other.detail), ("20 reviews", "52 reviews"))

    def test_two_different_wrong_answers(self):
        row = {"id": "A", "bert": "neutral", "tfidf": "negative", "label": "positive"}
        self.assertEqual(review.triage([row])[0].value, 1)
        with self.assertRaises(ValueError):
            review.triage([row, row])
