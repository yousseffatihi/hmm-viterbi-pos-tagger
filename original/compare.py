"""Compare the original coursework decoder with the current one.

Usage, from the project root: python original/compare.py

Both models learn from the same 500 Brown sentences and tag the next 100.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from corpus_manager import load_brown_corpus
from original.viterbi import Viterbi as Original
from utils.viterbi import Viterbi as Current


def main():
    sents = load_brown_corpus()
    train, test = sents[:500], sents[500:600]
    states = sorted({tag for sent in train for _, tag in sent})
    paths, seconds = {}, {}
    for name, version in (("original", Original), ("current", Current)):
        model = version(train)
        model.initialize()
        start = time.perf_counter()
        paths[name] = [model.viterbi_verbose([w for w, _ in s], states)[0] for s in test]
        seconds[name] = time.perf_counter() - start
        print(f"{name:<9}{seconds[name]:8.2f} s for {len(test)} sentences")
    same = sum(a == b for a, b in zip(paths["original"], paths["current"], strict=True))
    print(f"identical tag sequences: {same} of {len(test)}")
    print(f"speed-up: {seconds['original'] / seconds['current']:.0f} times")


if __name__ == "__main__":
    main()
