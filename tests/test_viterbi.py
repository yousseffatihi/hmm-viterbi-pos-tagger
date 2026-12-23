"""Check the decoder against brute force. Run: python -m unittest tests.test_viterbi"""
import itertools
import math
import random
import unittest

from utils.viterbi import FLOOR, Viterbi


def path_log_prob(model, words, path):
    """Score one tag sequence directly from the model's definition."""
    def p(dist, key):
        return dist.prob(key) if key in dist.samples() else FLOOR

    total = math.log(model.pi.get(path[0], FLOOR))
    total += sum(math.log(p(model.B[tag], word)) for tag, word in zip(path, words))
    return total + sum(math.log(p(model.A[a], b)) for a, b in zip(path, path[1:]))


class DecoderTest(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = random.Random(0)
        for _ in range(50):
            sents = [[(rng.choice("abcdef"), rng.choice("XYZ")) for _ in range(5)]
                     for _ in range(6)]
            model = Viterbi(sents)
            model.initialize()
            states = sorted({t for s in sents for _, t in s})
            words = [rng.choice("abcdefg") for _ in range(5)]  # "g" is never seen
            path, log_prob, _ = model.viterbi_verbose(words, states)
            best = max(path_log_prob(model, words, q)
                       for q in itertools.product(states, repeat=len(words)))
            self.assertAlmostEqual(log_prob, best)
            self.assertAlmostEqual(path_log_prob(model, words, path), best)

    def test_long_sentence_does_not_underflow(self):
        model = Viterbi([[("a", "X"), ("b", "Y")]])
        model.initialize()
        path, log_prob, _ = model.viterbi_verbose(["unseen"] * 2000, ["X", "Y"])
        self.assertEqual(len(path), 2000)
        self.assertTrue(math.isfinite(log_prob))

    def test_parameters_are_not_stale_after_reestimation(self):
        model = Viterbi([[("a", "X")]])
        model.initialize()
        self.assertEqual(model.viterbi_verbose(["a"], ["X", "Y"])[0], ["X"])
        model.tagged_sents = [[("a", "Y")]]
        model.initialize()
        self.assertEqual(model.viterbi_verbose(["a"], ["X", "Y"])[0], ["Y"])


if __name__ == "__main__":
    unittest.main()
