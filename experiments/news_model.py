"""Build a next-word model from 2020 news and test it on unseen news.

Usage, from the project root: python experiments/news_model.py [--workers 7]

Needs data/news.2020.en.shuffled.deduped (WMT News Crawl, English, 2020), which has no tags. The
Brown-trained tagger tags the training sentences first, so those tags contain its mistakes.
Writes news_2020_model.pkl and news_2020_pairs.npz for the app, and results/news_next_word.json.
"""
import argparse
import itertools
import json
import multiprocessing
import os
import re
import time
from collections import Counter

import run_experiments as base  # also limits BLAS threads and sets the working folder
import numpy as np
from next_word_test import evaluate
from nltk.probability import ConditionalFreqDist, ConditionalProbDist, MLEProbDist

from gui.core import Tagger, model_order, tokenize
from utils.next_word import PAIR_WEIGHT, NextWord
from utils.viterbi import Viterbi

NEWS = base.ROOT / "data" / "news.2020.en.shuffled.deduped"
TEST_LINES, DEV_LINES = 400, 400
SIZES = [50_000, 100_000, 200_000]  # training lines
CHUNK = 1000
MIN_COUNT = 3                       # rarer words are left out of the model
WEIGHTS = [0.6, 0.8, 0.9, 0.95]
TAGGER = None


def complete(line):
    """Skip headlines and cut-off lines."""
    return re.search(r"[.!?][\"'\u201d\u2019)]*$", line) is not None


def sentences(lines):
    return [s for line in lines for s in tokenize(line) if len(s) > 1]


def fast_tags(tokens):
    """Viterbi over only the tags each known word had in Brown; unknown words may take any tag.

    Many times faster than the full search over 472 tags, and nearly always the same answer.
    """
    every = np.arange(len(TAGGER.states))
    allowed, back, scores = [], [], None
    for token in tokens:
        tags, log_b = TAGGER.emissions.get(token.model.lower(), (every, 0.0))
        tags = np.asarray(tags)
        if scores is None:
            scores = TAGGER.log_pi[tags] + log_b
        else:
            step = TAGGER.log_A[tags[:, None], allowed[-1]] + scores
            best = step.argmax(axis=1)
            back.append(best)
            scores = step[np.arange(len(tags)), best] + log_b
        allowed.append(tags)
    at = int(scores.argmax())
    path = [allowed[-1][at]]
    for tags, best in zip(reversed(allowed[:-1]), reversed(back)):
        at = best[at]
        path.append(tags[at])
    return [TAGGER.states[i] for i in reversed(path)]


def count_chunk(lines):
    """Tag some lines and count (word, tag) pairs that follow each other. None marks the start."""
    counts = Counter()
    for sentence in sentences(lines):
        order = model_order(sentence)
        tags = dict(zip(order, fast_tags([sentence[i] for i in order])))
        entries = [None] + [(t.model.lower(), tags[i]) for i, t in enumerate(sentence)]
        counts.update(zip(entries, entries[1:]))
    return counts


def build(counts):
    """Turn the counts into a Viterbi model and a NextWord predictor with word pairs."""
    seen = Counter()
    for (_, entry), n in counts.items():
        seen[entry] += n
    words = Counter()
    for (word, _), n in seen.items():
        words[word] += n
    model, pi = Viterbi([]), Counter()
    transitions, emissions = ConditionalFreqDist(), ConditionalFreqDist()
    for (first, second), n in counts.items():
        if first is None:
            pi[second[1]] += n
        else:
            transitions[first[1]][second[1]] += n
    for (word, tag), n in seen.items():
        if words[word] >= MIN_COUNT:
            emissions[tag][word] += n
    model.pi = {tag: n / sum(pi.values()) for tag, n in pi.items()}
    model.A = ConditionalProbDist(transitions, MLEProbDist)
    model.B = ConditionalProbDist(emissions, MLEProbDist)
    predictor = NextWord(model, sorted(model.B.conditions()))
    tag = {s: i for i, s in enumerate(predictor.states)}

    def number(entry):
        return predictor.index.get((entry[0], tag.get(entry[1])))

    rows = np.array(sorted((number(a), number(b), n) for (a, b), n in counts.items()
                  if a is not None and number(a) is not None and number(b) is not None),
                    dtype=np.int32)
    predictor.set_pairs(rows)
    common = [w for w, _ in words.most_common(40) if any(c.isalnum() for c in w)][:10]
    return predictor, rows, common, sum(seen.values())


def main():
    global TAGGER
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=min(7, os.cpu_count() or 1))
    args = parser.parse_args()
    if not NEWS.exists():
        parser.error(f"{NEWS} is missing. See the note at the top of this file.")
    begin = time.time()
    TAGGER = Tagger(base.ROOT / "my_trained_viterbi.pkl")
    context = multiprocessing.get_context("fork")

    # The file is already shuffled, so consecutive lines are a random sample
    with open(NEWS, encoding="utf-8") as f:
        lines = filter(complete, (line.strip() for line in f))
        test = list(itertools.islice(lines, TEST_LINES))
        dev = list(itertools.islice(lines, DEV_LINES))
        held_out = set(test) | set(dev)
        train = [x for x in itertools.islice(lines, SIZES[-1]) if x not in held_out]
    chunks = [train[n:n + CHUNK] for n in range(0, len(train), CHUNK)]
    total, built = Counter(), {}
    with context.Pool(args.workers) as pool:
        for n, counts in enumerate(pool.imap(count_chunk, chunks), 1):
            total.update(counts)
            if n * CHUNK in SIZES or n == len(chunks):
                built[min(n * CHUNK, SIZES[-1])] = build(total)
                print(f"{n * CHUNK:,} lines, {time.time() - begin:.0f}s", flush=True)
    size = max(built)
    predictor, rows, common, tokens = built[size]
    predictor.model.save("news_2020_model.pkl")
    predictor.save_pairs("news_2020_pairs.npz", rows)

    held = {name: [[(t.model, "") for t in s] for s in sentences(group)]
            for name, group in (("dev", dev), ("test", test))}
    global RUN
    models = {"brown": (TAGGER.next_word, common), **{k: v[0:3:2] for k, v in built.items()}}

    def RUN(job):
        name, group, weights = job
        return evaluate(*models[name], held[group], weights)

    jobs = [(size, "dev", [w]) for w in WEIGHTS]
    jobs += [("brown", "test", [0, PAIR_WEIGHT])] + [(s, "test", [PAIR_WEIGHT]) for s in built]
    with context.Pool(min(args.workers, 6)) as pool:
        results = pool.map(call, jobs, chunksize=1)
    tuning = {str(w): results[n][0][str(w)] for n, w in enumerate(WEIGHTS)}
    brown, words = results[len(WEIGHTS)]
    out = {"training_lines": size, "training_tokens": tokens, "vocabulary": len(set(predictor.words)),
           "development": tuning, "pair_weight": PAIR_WEIGHT, "test_words": words,
           "test": {"most common words": brown["common"], "Brown, tags only": brown["0"],
                    "Brown, tags and word pairs": brown[str(PAIR_WEIGHT)],
                    **{f"2020 news, {s:,} lines": r[0][str(PAIR_WEIGHT)]
                       for s, r in zip(built, results[len(WEIGHTS) + 1:])}}}
    (base.RESULTS / "news_next_word.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
    print(f"Finished in {time.time() - begin:.0f}s")


def call(job):
    return RUN(job)


if __name__ == "__main__":
    main()
