"""How often is the real next word among the suggestions? Writes results/next_word.json.

Usage, from the project root: python experiments/next_word_test.py

The pair weight is chosen on fold 1 and the result is reported on fold 0; both are kept out of
training.
"""
import json
import multiprocessing
import random
from collections import Counter

import run_experiments as base
from utils.next_word import NextWord, SENTENCE_END

WEIGHTS = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95]
SENTENCES = 500


def evaluate(predictor, common, sents, weights):
    """Share of words found in the top 1, 5 and 10 suggestions, skipping punctuation."""
    hits = {name: Counter() for name in ("common", *weights)}
    total = 0
    for sent in sents:
        words = [w.lower() for w, _ in sent]
        table = predictor.model.viterbi_verbose(words, predictor.states)[2]
        for t in range(1, len(words)):
            if not any(c.isalnum() for c in words[t]) or words[t - 1] in SENTENCE_END:
                continue
            total += 1
            ranked = {"common": common}
            for weight in weights:
                scores = predictor.score(table[t - 1], words[t - 1], weight)
                scores[~predictor.usable] = -float("inf")
                top = (-scores).argpartition(60)[:60]
                top = top[(-scores[top]).argsort(kind="stable")]
                ranked[weight] = list(dict.fromkeys(predictor.words[n] for n in top))[:10]
            for name, options in ranked.items():
                for k in (1, 5, 10):
                    hits[name][k] += words[t] in options[:k]
    return {str(name): {f"top{k}": c[k] / total for k in (1, 5, 10)}
            for name, c in hits.items()}, total


def main():
    docs = base.load_documents()
    train = [s for d in docs if d["fold"] > 1 for s in d["sents"]]
    model, _, _, _ = base.fit(train)
    predictor = NextWord(model, sorted({t for s in train for _, t in s}))
    predictor.set_pairs(predictor.count_pairs(train))
    counts = Counter(w.lower() for s in train for w, _ in s if any(c.isalnum() for c in w))
    common = [w for w, _ in counts.most_common(10)]
    rng = random.Random(base.SEED)
    dev, test = (rng.sample([s for d in docs if d["fold"] == f for s in d["sents"]], SENTENCES)
                 for f in (1, 0))
    with multiprocessing.get_context("fork").Pool(4) as pool:
        tuned = [pool.apply_async(evaluate, (predictor, common, dev, WEIGHTS[n::4])) for n in range(4)]
        found = {name: hits for job in tuned for name, hits in job.get()[0].items()}
        tuning = {str(name): found[str(name)] for name in ("common", *WEIGHTS)}
        best = max(WEIGHTS, key=lambda w: tuning[str(w)]["top5"])
        result, words = pool.apply(evaluate, (predictor, common, test, [0, best]))
    out = {"development": tuning, "pair_weight": best, "test_words": words,
           "test": {"most common words": result["common"], "tags only": result["0"],
                    "tags and word pairs": result[str(best)]}}
    (base.RESULTS / "next_word.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
