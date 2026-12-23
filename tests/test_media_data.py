"""Check the Brown-to-GUM conversion. Run: python -m unittest tests.test_media_data"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from media_data import brown_shared, convert_brown, split_brown


class ConversionTest(unittest.TestCase):
    def test_splits_like_gum(self):
        for word, tag, expected in (
                ("don't", "DO*", [("do", "DO"), ("n't", "*")]),
                ("can't", "MD*", [("ca", "MD"), ("n't", "*")]),
                ("cannot", "MD*", [("can", "MD"), ("not", "*")]),
                ("I'm", "PPSS+BEM", [("I", "PPSS"), ("'m", "BEM")]),
                ("gonna", "VBG+TO", [("gon", "VBG"), ("na", "TO")]),
                ("Anna's", "NP$", [("Anna", "NP"), ("'s", "POS")]),
                ("City's", "NN$-TL", [("City", "NN-TL"), ("'s", "POS-TL")]),
                ("dogs'", "NNS$", [("dogs", "NNS"), ("'", "POS")]),
                ("his", "PP$", [("his", "PP$")]),
                ("o'clock", "RB", [("o'clock", "RB")])):
            self.assertEqual(split_brown(word, tag), expected)

    def test_punctuation(self):
        self.assertEqual([w for w, _ in convert_brown([("Go", "VB"), ("''", "''"), ("!", "."), ("!", ".")])],
                         ["Go", "!", "''"])

    def test_shared_classes(self):
        self.assertEqual(brown_shared("what", "WDT"), "PRON")
        self.assertEqual(brown_shared("City", "NN-TL"), "NOUN")
        self.assertEqual(brown_shared("--", "--"), ".")


if __name__ == "__main__":
    unittest.main()
