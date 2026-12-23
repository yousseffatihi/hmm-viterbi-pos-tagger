"""Predict the next word by growing the Viterbi table one column at a time.

Every word in the vocabulary is tried as the next column. Its score is the best path that ends
in it: score so far + tag transition + word given tag. That is the ordinary Viterbi step.

Tags alone cannot tell "I" from "we", so a step can also use word pairs: which words followed
this word in training. With weight w, the probability of one step becomes
(1 - w) * P(next tag | tag) * P(next word | next tag) + w * P(next word and tag | word and tag).
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np

PAIR_WEIGHT = 0.8  # chosen on development data in experiments/next_word_test.py
SENTENCE_END = {".", "!", "?"}


@dataclass(frozen=True)
class Suggestion:
    word: str
    tag: str
    score: float         # log score of the best path ending in this word
    previous: str        # tag of the word before on that path; "" at the start of a sentence
    before: float        # log score up to the word before
    tag_step: float      # log P(tag | previous tag)
    word_step: float     # log P(word | tag)
    pair: float          # P(word and tag | previous word and tag), 0 if never seen or not used


class NextWord:
    def __init__(self, model, states):
        self.model, self.states = model, states
        self.log_pi, self.log_A, emissions = model._log_params(states)
        rows = sorted((word, tag, log_b) for word, (tags, log_bs) in emissions.items()
                      for tag, log_b in zip(tags, log_bs))
        self.words = [r[0] for r in rows]
        self.tags = np.array([r[1] for r in rows])
        self.log_b = np.array([r[2] for r in rows])
        self.index = {(r[0], r[1]): n for n, r in enumerate(rows)}
        letters = np.array([any(c.isalnum() for c in w) for w in self.words])
        named = np.array([s != "NIL" for s in states])
        self.usable = letters & named[self.tags]  # never suggest punctuation
        self.pairs = {}

    def count_pairs(self, sentences):
        """Return an array of (entry, next entry, count) rows from tagged sentences."""
        tag_index = {s: i for i, s in enumerate(self.states)}
        counts = Counter()
        for sentence in sentences:
            entries = [self.index[w.lower(), tag_index[t]] for w, t in sentence]
            counts.update(zip(entries, entries[1:]))
        return np.array([(a, b, n) for (a, b), n in sorted(counts.items())], dtype=np.int32)

    def set_pairs(self, rows):
        """Use rows from count_pairs() as P(next entry | entry)."""
        first, following, count = rows.T
        starts = np.flatnonzero(np.r_[True, first[1:] != first[:-1]])
        self.pairs = {}
        for begin, end in zip(starts, np.r_[starts[1:], len(first)]):
            n = count[begin:end]
            self.pairs[int(first[begin])] = (following[begin:end], n / n.sum())

    def save_pairs(self, path, rows):
        np.savez_compressed(path, pairs=rows, entries=len(self.words))

    def load_pairs(self, path):
        with np.load(path) as data:
            if int(data["entries"]) != len(self.words):
                raise ValueError(f"{path} was built for a different model. "
                                 "Run `python __main__.py` to rebuild both.")
            self.set_pairs(data["pairs"])

    def score(self, last_scores, last_word, weight):
        """Best log score for every (word, tag) entry as the next column.

        last_scores is the final row of the Viterbi table, or None at the start of a sentence.
        """
        if last_scores is None:
            return self.log_pi[self.tags] + self.log_b
        reach = (self.log_A + last_scores).max(axis=1)
        if not weight:
            return reach[self.tags] + self.log_b
        scores = np.log1p(-weight) + reach[self.tags] + self.log_b
        for tag, before in enumerate(last_scores):
            entry = self.index.get((last_word.lower(), tag))
            if entry in self.pairs:
                following, p = self.pairs[entry]
                step = np.exp(self.log_A[self.tags[following], tag] + self.log_b[following])
                mixed = before + np.log((1 - weight) * step + weight * p)
                scores[following] = np.maximum(scores[following], mixed)
        return scores

    def suggest(self, words, limit=8, weight=PAIR_WEIGHT):
        """Best next words after `words`, as Suggestions, best first."""
        if words and words[-1] in SENTENCE_END:
            return []
        last = self.model.viterbi_verbose(words, self.states)[2][-1] if words else None
        scores = self.score(last, words[-1] if words else "", weight)
        scores = np.where(self.usable, scores, -np.inf)
        out, seen = [], set()
        # A word can have several tags; its best one counts
        for n in np.argsort(-scores, kind="stable")[:limit * 12]:
            if self.words[n] not in seen and len(out) < limit:
                seen.add(self.words[n])
                out.append(self._explain(int(n), last, words, weight))
        return out

    def _explain(self, n, last, words, weight):
        tag, log_b = int(self.tags[n]), float(self.log_b[n])
        if last is None:
            step = float(self.log_pi[tag])
            return Suggestion(self.words[n], self.states[tag], step + log_b, "", 0.0, step, log_b, 0.0)
        best = None
        for i, before in enumerate(last):
            pair = 0.0
            step = self.log_A[tag, i] + log_b
            if weight:
                following, p = self.pairs.get(self.index.get((words[-1].lower(), i)), ((), ()))
                hit = np.flatnonzero(np.asarray(following) == n)
                pair = float(p[hit[0]]) if len(hit) else 0.0
                step = np.log((1 - weight) * np.exp(step) + weight * pair)
            if best is None or before + step > best.score:
                best = Suggestion(self.words[n], self.states[tag], float(before + step),
                                  self.states[i], float(before), float(self.log_A[tag, i]), log_b, pair)
        return best
