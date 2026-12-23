"""Does a tagger trained on 1961 text still work on modern media? Writes results/media_*.

Usage, from the project root: python experiments/media_test.py [--workers 6]

Test set: GUM news, podcasts and vlogs created in 2020 or later. It is never trained on.
"""
import argparse
import json
import multiprocessing
import os
import time

import run_experiments as base  # also limits BLAS threads and sets the working folder
from media_data import GUM_COMMIT, brown_shared, convert_brown, is_test, load_gum, penn_shared

from collections import Counter

BROWN_DOCS, GUM_DOCS = [], []
MODELS = {
    "brown": "Brown (1961), its own tags",
    "brown_shared": "Brown, shared classes",
    "gum": "GUM without the test texts, its own tags",
    "gum_shared": "GUM, shared classes",
    "both_shared": "Brown + GUM, shared classes",
}


def training(name):
    """Return (training sentences, function from (word, predicted tag) to shared class)."""
    brown = [s for d in BROWN_DOCS for s in d["sents"]]
    gum = [s for d in GUM_DOCS if not is_test(d) for s in d["sents"]]
    if name == "brown":
        return brown, brown_shared
    if name == "gum":
        return ([[(w, t) for w, t, _ in s] for s in gum],
                lambda w, t: penn_shared(w, w.lower(), t))
    sents = []
    if name in ("brown_shared", "both_shared"):
        sents += [[(w, brown_shared(w, t)) for w, t in s] for s in brown]
    if name in ("gum_shared", "both_shared"):
        sents += [[(w, c) for w, _, c in s] for s in gum]
    return sents, lambda w, t: t


def score(taggers, to_shared, docs, vocab, model):
    """One row per document. Punctuation is left out, as the corpora punctuate differently."""
    rows = []
    for doc in docs:
        c = Counter(words=0, unknown=0, hmm=0, baseline=0, hmm_unknown=0)
        for sent in doc["sents"]:
            words = [token[0] for token in sent]
            guesses = [tagger(words) for tagger in taggers]
            for word, true, hmm, common in zip(words, (t[2] for t in sent), *guesses, strict=True):
                if true == ".":
                    continue
                unknown, right = word.lower() not in vocab, to_shared(word, hmm) == true
                c["words"] += 1
                c["unknown"] += unknown
                c["hmm"] += right
                c["hmm_unknown"] += right and unknown
                c["baseline"] += to_shared(word, common) == true
        rows.append({"model": model, "document": doc["id"], "genre": doc["genre"],
                     "year": doc["year"], "test": int(is_test(doc)), **c})
    return rows


def run(job):
    name, part, parts = job
    if name == "reference":  # Brown on held-out Brown: the score without any change of period
        train = [s for d in BROWN_DOCS if d["fold"] != 0 for s in d["sents"]]
        to_shared = brown_shared
        docs = [{**d, "year": 1961, "sents": [[(w, t, brown_shared(w, t)) for w, t in s]
                                             for s in d["sents"]]}
                for d in BROWN_DOCS if d["fold"] == 0]
    else:
        train, to_shared = training(name)
        # Only the Brown model may be scored on all of GUM; the others trained on the rest
        docs = GUM_DOCS if name == "brown" else [d for d in GUM_DOCS if is_test(d)]
    _, hmm, baseline, vocab = base.fit(train)
    return score((hmm, baseline), to_shared, docs[part::parts], vocab, name)


def ratio(key, total="words"):
    return lambda rows: sum(r[key] for r in rows) / sum(r[total] for r in rows)


def summarise(rows):
    out = {"gum_commit": GUM_COMMIT, "models": {}}
    test = {m: [r for r in rows if r["model"] == m and r["test"]] for m in MODELS}
    out["test"] = {"documents": len(test["brown"]), "words": sum(r["words"] for r in test["brown"])}
    for name, own in test.items():
        out["models"][name] = {
            "label": MODELS[name], "hmm": base.bootstrap(own, ratio("hmm")),
            "baseline": base.bootstrap(own, ratio("baseline")),
            "unknown_share": ratio("unknown")(own),
            "hmm_unknown": ratio("hmm_unknown", "unknown")(own),
            "genres": {g: ratio("hmm")([r for r in own if r["genre"] == g])
                       for g in sorted({r["genre"] for r in own})}}
    reference = [r for r in rows if r["model"] == "reference"]
    out["reference"] = {"hmm": base.bootstrap(reference, ratio("hmm")),
                        "baseline": base.bootstrap(reference, ratio("baseline")),
                        "unknown_share": ratio("unknown")(reference),
                        "hmm_unknown": ratio("hmm_unknown", "unknown")(reference)}

    def change(new, old):
        old = {r["document"]: r for r in test[old]}
        pairs = [{"words": r["words"], "change": r["hmm"] - old[r["document"]]["hmm"]}
                 for r in test[new]]
        return base.bootstrap(pairs, ratio("change"))

    out["changes"] = {f"{a} - {b}": change(a, b) for a, b in (
        ("gum", "brown"), ("gum_shared", "brown_shared"), ("both_shared", "brown_shared"),
        ("both_shared", "gum_shared"), ("both_shared", "gum"), ("both_shared", "brown"))}
    brown = [r for r in rows if r["model"] == "brown"]
    genres = {g for r in brown for g in [r["genre"]]}
    out["brown_on_gum_genres"] = {g: base.bootstrap([r for r in brown if r["genre"] == g],
                                                    ratio("hmm")) for g in sorted(genres)}
    out["brown_on_older_media"] = {
        g: base.bootstrap([r for r in brown if r["genre"] == g and not r["test"]], ratio("hmm"))
        for g in ("news", "podcast", "vlog")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    begin = time.time()
    for doc in base.load_documents():
        BROWN_DOCS.append({**doc, "sents": [convert_brown(s) for s in doc["sents"]]})
    GUM_DOCS.extend(load_gum())
    jobs = [("brown", i, 4) for i in range(4)] + [("reference", i, 2) for i in range(2)]
    jobs += [(m, 0, 1) for m in MODELS if m != "brown"]
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        rows = [row for part in pool.map(run, jobs, chunksize=1) for row in part]
    rows.sort(key=lambda r: (r["model"], r["document"]))
    base.write_csv("media_documents.csv", rows)
    summary = summarise(rows)
    (base.RESULTS / "media_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"Finished in {time.time() - begin:.0f}s")


if __name__ == "__main__":
    main()
