"""Measure tagging accuracy on held-out sentences, before and after train().

Usage: python evaluate.py [--train 500] [--test 100] [--iterations 5]

Does not read or write my_trained_viterbi.pkl.
"""
import argparse
import time
from collections import Counter, defaultdict

from corpus_manager import load_brown_corpus
from utils.viterbi import Viterbi


def score(predict, test_sents, vocab):
    """Return accuracy on all, known and unknown words (None if there are none)."""
    right, total = Counter(), Counter()
    for sent in test_sents:
        words = [word for word, _ in sent]
        for (word, true_tag), guess in zip(sent, predict(words), strict=True):
            kind = "known" if word.lower() in vocab else "unknown"
            for key in ("all", kind):
                total[key] += 1
                right[key] += guess == true_tag
    return {k: right[k] / total[k] if total[k] else None
            for k in ("all", "known", "unknown")}


def most_frequent_tagger(train_sents):
    """Baseline: each word's commonest tag; unknown words get the commonest tag overall."""
    by_word, overall = defaultdict(Counter), Counter()
    for sent in train_sents:
        for word, tag in sent:
            by_word[word.lower()][tag] += 1
            overall[tag] += 1
    best = {word: tags.most_common(1)[0][0] for word, tags in by_word.items()}
    default = overall.most_common(1)[0][0]
    return lambda words: [best.get(word.lower(), default) for word in words]


def report(name, result):
    cells = ["   n/a" if result[k] is None else f"{result[k]:6.1%}"
             for k in ("all", "known", "unknown")]
    print(f"{name:<28}" + "".join(f"{c:>10}" for c in cells), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=int, default=500, help="training sentences")
    parser.add_argument("--test", type=int, default=100, help="held-out sentences")
    parser.add_argument("--iterations", type=int, default=5, help="train() iterations")
    args = parser.parse_args()
    if args.train < 1 or args.test < 1 or args.iterations < 0:
        parser.error("--train and --test must be positive, --iterations non-negative")

    # The test sentences directly follow the training ones, so the two never overlap.
    sents = load_brown_corpus()
    train_sents = sents[:args.train]
    test_sents = sents[args.train:args.train + args.test]
    if len(test_sents) < args.test:
        parser.error("--train + --test exceeds the corpus size")

    vocab = {word.lower() for sent in train_sents for word, _ in sent}
    states = sorted({tag for sent in train_sents for _, tag in sent})
    test_words = [word.lower() for sent in test_sents for word, _ in sent]
    unknown = sum(word not in vocab for word in test_words)
    print(f"{len(train_sents)} training / {len(test_sents)} test sentences, "
          f"{len(states)} tags, {len(test_words)} test words ({unknown} unknown)")

    model = Viterbi(train_sents)
    model.initialize()

    def predict(words):
        return model.viterbi_verbose(words, states)[0]

    baseline = score(most_frequent_tagger(train_sents), test_sents, vocab)
    before = score(predict, test_sents, vocab)
    if args.iterations:
        start = time.time()
        model.train(max_iterations=args.iterations, tolerance=1e-11)
        print(f"train() took {time.time() - start:.0f}s")
        after = score(predict, test_sents, vocab)

    print(f"\n{'Held-out accuracy':<28}{'all':>10}{'known':>10}{'unknown':>10}")
    report("Most-frequent-tag baseline", baseline)
    report("HMM before train()", before)
    if args.iterations:
        report("HMM after train()", after)


if __name__ == "__main__":
    main()
