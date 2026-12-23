"""Run every experiment in the README and write the numbers to results/.

Usage, from the project root: python experiments/run_experiments.py [--workers 6]

1. cv     10-fold cross-validation on the whole corpus, split by document
2. curve  accuracy against the number of training sentences
3. train  effect of Viterbi.train() (hard EM) on a supervised model
"""
import os

# One BLAS thread per worker process; must be set before NumPy is imported.
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import contextlib
import csv
import io
import json
import multiprocessing
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import nltk
from nltk.corpus import brown

from corpus_manager import load_brown_corpus
from evaluate import most_frequent_tagger
from utils.viterbi import Viterbi

SEED = 0
FOLDS = 10
CURVE_SIZES = [100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200]
CURVE_TEST = 300       # test sentences per repeat
TRAIN_SENTS = 500      # labelled sentences in the train() experiment
MAX_ITERATIONS = 5
RESULTS = ROOT / "results"

DOCS = []  # one dict per Brown document; filled before the workers fork


def load_documents():
    """Group the corpus by source document and assign genre-stratified folds."""
    try:
        file_ids = brown.fileids()
    except LookupError:
        nltk.download("brown")
        file_ids = brown.fileids()
    sents = load_brown_corpus()
    docs, start = [], 0
    for file_id in file_ids:
        words = brown.sents(file_id)
        end = start + len(words)
        doc_sents = [list(s) for s in sents[start:end]]
        if [w for w, _ in doc_sents[0]] != list(words[0]):
            raise ValueError(f"cached corpus is not aligned with document {file_id}")
        docs.append({"id": file_id, "genre": brown.categories(file_id)[0],
                     "sents": doc_sents})
        start = end
    if start != len(sents):
        raise ValueError("cached corpus and Brown documents differ in length")

    order = list(docs)
    random.Random(SEED).shuffle(order)
    order.sort(key=lambda d: d["genre"])  # stable, so shuffled within each genre
    for i, doc in enumerate(order):
        doc["fold"] = i % FOLDS
    return docs


def fit(train):
    """Return (HMM, HMM tagger, baseline tagger, vocabulary)."""
    model = Viterbi(train)
    model.initialize()
    states = sorted({t for s in train for _, t in s})
    vocab = {w.lower() for s in train for w, _ in s}
    return (model, lambda words: model.viterbi_verbose(words, states)[0],
            most_frequent_tagger(train), vocab)


def count(tagger, sents, vocab, confusions=None):
    """Count correct and total words, split into known and unknown."""
    c = Counter(known=0, unknown=0, known_right=0, unknown_right=0)
    for sent in sents:
        for (word, true), guess in zip(sent, tagger([w for w, _ in sent]), strict=True):
            kind = "known" if word.lower() in vocab else "unknown"
            c[kind] += 1
            c[kind + "_right"] += guess == true
            if confusions is not None:
                confusions[true, guess] += 1
    return c


def accuracy(c):
    return (c["known_right"] + c["unknown_right"]) / (c["known"] + c["unknown"])


def run_cv(fold):
    train = [s for d in DOCS if d["fold"] != fold for s in d["sents"]]
    _, hmm, baseline, vocab = fit(train)
    confusions, rows = Counter(), []
    for doc in DOCS:
        if doc["fold"] == fold:
            h = count(hmm, doc["sents"], vocab, confusions)
            b = count(baseline, doc["sents"], vocab)
            rows.append({"document": doc["id"], "genre": doc["genre"], "fold": fold,
                         "known": h["known"], "unknown": h["unknown"],
                         "hmm_known_right": h["known_right"],
                         "hmm_unknown_right": h["unknown_right"],
                         "baseline_known_right": b["known_right"],
                         "baseline_unknown_right": b["unknown_right"]})
    return rows, confusions


def sample(repeat):
    """Test sentences from fold `repeat`; training sentences in random document order."""
    rng = random.Random(SEED + 1 + repeat)
    held_out = [s for d in DOCS if d["fold"] == repeat for s in d["sents"]]
    others = [d for d in DOCS if d["fold"] != repeat]
    rng.shuffle(others)
    return [s for d in others for s in d["sents"]], rng.sample(held_out, CURVE_TEST)


def run_curve(repeat):
    pool, test = sample(repeat)
    rows = []
    for size in CURVE_SIZES:
        if size > len(pool):
            raise ValueError(f"only {len(pool)} training sentences, wanted {size}")
        _, hmm, baseline, vocab = fit(pool[:size])
        h = count(hmm, test, vocab)
        rows.append({"repeat": repeat, "train_sentences": size,
                     "hmm": accuracy(h), "baseline": accuracy(count(baseline, test, vocab)),
                     "unknown_share": h["unknown"] / (h["known"] + h["unknown"])})
    return rows


def run_train(repeat):
    pool, test = sample(repeat)
    rows = []
    for iterations in range(MAX_ITERATIONS + 1):
        model, hmm, _, vocab = fit(pool[:TRAIN_SENTS])
        if iterations:
            with contextlib.redirect_stdout(io.StringIO()):
                model.train(max_iterations=iterations, tolerance=0)
        rows.append({"repeat": repeat, "iterations": iterations,
                     "hmm": accuracy(count(hmm, test, vocab))})
    return rows


def write_csv(name, rows):
    with open(RESULTS / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean_ci(values):
    """Mean and 95% t-interval half-width for 10 repeats."""
    assert len(values) == 10
    mean = sum(values) / 10
    sd = (sum((v - mean) ** 2 for v in values) / 9) ** 0.5
    return mean, 2.262 * sd / 10 ** 0.5


def bootstrap(rows, stat, n=2000):
    """Point estimate and 95% interval, resampling whole documents."""
    rng = random.Random(SEED)
    values = sorted(stat(rng.choices(rows, k=len(rows))) for _ in range(n))
    return [stat(rows), values[int(0.025 * n)], values[int(0.975 * n) - 1]]


def summarise(cv, curve, train):
    def ratio(numerators, denominators):
        return lambda rows: (sum(r[k] for r in rows for k in numerators)
                             / sum(r[k] for r in rows for k in denominators))

    out = {"cv": {}}
    for name in ("baseline", "hmm"):
        k, u = f"{name}_known_right", f"{name}_unknown_right"
        out["cv"][name] = {
            "all": bootstrap(cv, ratio([k, u], ["known", "unknown"])),
            "known": bootstrap(cv, ratio([k], ["known"])),
            "unknown": bootstrap(cv, ratio([u], ["unknown"]))}
    words = ["known", "unknown"]
    hmm = ratio(["hmm_known_right", "hmm_unknown_right"], words)
    base = ratio(["baseline_known_right", "baseline_unknown_right"], words)
    out["cv"]["gain"] = bootstrap(cv, lambda rows: hmm(rows) - base(rows))
    out["cv"]["words"] = sum(r["known"] + r["unknown"] for r in cv)
    out["cv"]["unknown_words"] = sum(r["unknown"] for r in cv)

    out["curve"] = [
        {"train_sentences": size,
         **{key: mean_ci([r[key] for r in curve if r["train_sentences"] == size])
            for key in ("baseline", "hmm", "unknown_share")}}
        for size in CURVE_SIZES]

    start = {r["repeat"]: r["hmm"] for r in train if r["iterations"] == 0}
    out["train"] = [
        {"iterations": i,
         "hmm": mean_ci([r["hmm"] for r in train if r["iterations"] == i]),
         "change": mean_ci([r["hmm"] - start[r["repeat"]]
                            for r in train if r["iterations"] == i])}
        for i in range(MAX_ITERATIONS + 1)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()

    begin = time.time()
    DOCS.extend(load_documents())
    RESULTS.mkdir(exist_ok=True)
    with multiprocessing.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        cv_job = pool.map_async(run_cv, range(FOLDS), chunksize=1)
        curve_job = pool.map_async(run_curve, range(FOLDS), chunksize=1)
        train_job = pool.map_async(run_train, range(FOLDS), chunksize=1)
        cv_parts = cv_job.get()
        curve = [row for rows in curve_job.get() for row in rows]
        train = [row for rows in train_job.get() for row in rows]

    cv = sorted((row for rows, _ in cv_parts for row in rows), key=lambda r: r["document"])
    confusions = sum((c for _, c in cv_parts), Counter())
    write_csv("cv_documents.csv", cv)
    write_csv("learning_curve.csv", curve)
    write_csv("train_effect.csv", train)
    write_csv("confusions.csv", [{"true": t, "predicted": p, "count": n} for (t, p), n
                                 in sorted(confusions.items(), key=lambda x: (-x[1], x[0]))])
    summary = summarise(cv, curve, train)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"Finished in {time.time() - begin:.0f}s")


if __name__ == "__main__":
    main()
