"""Everything the app does without a window: tokenising, tagging, explaining, exporting."""
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils.next_word import NextWord
from utils.viterbi import FLOOR, Viterbi

MAX_SENTENCE = 400  # longer runs without a full stop are split, to bound memory use

TAG_MEANINGS = {
    "ABL": "pre-qualifier (quite, such)", "ABN": "pre-quantifier (all, half)",
    "ABX": "pre-quantifier (both)", "AP": "post-determiner (many, next, several)",
    "AT": "article (the, a, no)", "BE": "verb: be", "BED": "verb: were", "BEDZ": "verb: was",
    "BEG": "verb: being", "BEM": "verb: am", "BEN": "verb: been", "BER": "verb: are",
    "BEZ": "verb: is", "CC": "coordinating conjunction (and, or)", "CD": "number (one, 2)",
    "CS": "subordinating conjunction (if, although)", "DO": "verb: do", "DOD": "verb: did",
    "DOZ": "verb: does", "DT": "singular determiner (this, that)",
    "DTI": "determiner (some, any)", "DTS": "plural determiner (these, those)",
    "DTX": "determiner (either, neither)", "EX": "existential there", "HV": "verb: have",
    "HVD": "verb: had (past tense)", "HVG": "verb: having", "HVN": "verb: had (past participle)",
    "HVZ": "verb: has", "IN": "preposition (in, of, about)", "JJ": "adjective",
    "JJR": "comparative adjective (bigger)", "JJS": "superlative in meaning (chief, top)",
    "JJT": "superlative adjective (biggest)", "MD": "modal verb (can, should, will)",
    "NIL": "no tag recorded", "NN": "singular noun", "NNS": "plural noun",
    "NP": "proper noun (a name)", "NPS": "plural proper noun",
    "NR": "adverbial noun (home, Monday)", "NRS": "plural adverbial noun (Mondays)",
    "OD": "ordinal number (first, 2nd)", "PN": "indefinite pronoun (everybody, nothing)",
    "PP$": "possessive determiner (my, our)", "PP$$": "possessive pronoun (mine, ours)",
    "PPL": "singular reflexive pronoun (myself)", "PPLS": "plural reflexive pronoun (ourselves)",
    "PPO": "object pronoun (me, him, them)", "PPS": "third-person singular subject pronoun (he, it)",
    "PPSS": "other subject pronoun (I, we, they, you)", "QL": "qualifier (very, fairly)",
    "QLP": "qualifier after the word (enough, indeed)", "RB": "adverb",
    "RBR": "comparative adverb", "RBT": "superlative adverb", "RN": "nominal adverb (here, then)",
    "RP": "particle (up, off, out)", "TO": "to before a verb", "UH": "interjection (oh, yes)",
    "VB": "verb, base form", "VBD": "verb, past tense", "VBG": "verb, -ing form",
    "VBN": "verb, past participle", "VBZ": "verb, third-person singular present",
    "WDT": "question determiner (what, which)", "WP$": "possessive whose",
    "WPO": "object pronoun (whom, which, that)", "WPS": "subject pronoun (who, which, that)",
    "WQL": "question qualifier (how)", "WRB": "question adverb (how, where, when)",
    ".": "end of sentence", ",": "comma", ":": "colon", "--": "dash", "*": "not",
    "(": "opening bracket", ")": "closing bracket", "``": "opening quotation mark",
    "''": "closing quotation mark", "'": "apostrophe",
    # Three tags are cut short in the corpus itself
    "AT-T": "article", "BER-N": "verb: are", "PP": "pronoun",
}
SUFFIXES = {"-TL": "in a title", "-HL": "in a headline", "-NC": "cited as a word"}

GROUPS = ["Noun", "Verb", "Adjective", "Adverb", "Pronoun", "Determiner",
          "Preposition or conjunction", "Other"]
_GROUP_TAGS = {
    "Noun": "NN NNS NP NPS NR NRS", "Verb": "VB VBD VBG VBN VBZ BE BED BEDZ BEG BEM BEN BER "
    "BEZ DO DOD DOZ HV HVD HVG HVN HVZ MD", "Adjective": "JJ JJR JJS JJT",
    "Adverb": "RB RBR RBT RN RP QL QLP WRB WQL *",
    "Pronoun": "PN PP$$ PPL PPLS PPO PPS PPSS WPO WPS EX",
    "Determiner": "AT DT DTI DTS DTX AP ABL ABN ABX PP$ WDT WP$",
    "Preposition or conjunction": "IN TO CC CS",
}
GROUP_OF = {tag: group for group, tags in _GROUP_TAGS.items() for tag in tags.split()}


def split_tag(tag):
    """Return (base tag, notes) with the title, headline and foreign markers removed."""
    notes = []
    if tag.startswith("FW-"):
        tag, notes = tag[3:], ["foreign word"]
    while len(tag) > 3 and tag[-3:] in SUFFIXES:
        notes.append(SUFFIXES[tag[-3:]])
        tag = tag[:-3]
    return tag, notes


def _describe_simple(tag):
    if tag in TAG_MEANINGS:
        return TAG_MEANINGS[tag]
    if tag.endswith("*") and len(tag) > 1:
        return _describe_simple(tag[:-1]) + " + not"
    if tag.endswith("$") and len(tag) > 1:
        return "possessive " + _describe_simple(tag[:-1])
    return tag


def describe(tag):
    """Plain-English meaning of a Brown tag, such as NN-TL or PPSS+BEM."""
    base, notes = split_tag(tag)
    text = " + ".join(_describe_simple(part) for part in base.split("+"))
    return f"{text}, {', '.join(notes)}" if notes else text


def group(tag):
    """Broad word class of a tag, used for colour."""
    base = split_tag(tag)[0].split("+")[0]
    for candidate in (base, base.rstrip("*"), base.rstrip("*").rstrip("$")):
        if candidate in GROUP_OF:
            return GROUP_OF[candidate]
    return "Other"


# --- Tokenising, following the Brown conventions ("don't" and "Anna's" are one token) ---

ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "gen", "sen", "rep", "gov",
                 "col", "capt", "lt", "vs", "etc", "inc", "co", "corp"}
TOKEN = re.compile(r"""
    (?P<space>\s+)
  | (?P<number>\$?\d+(?:[.,:/]\d+)*(?:[^\W\d_]+|%)?)
  | (?P<initials>(?:[^\W\d_]\.){2,})
  | (?P<word>[^\W_]+(?:['\-][^\W_]+)*(?:(?<=s)'(?=\s))?)
  | (?P<dash>--+)
  | (?P<dots>\.{2,})
  | (?P<other>.)
""", re.VERBOSE | re.DOTALL)


@dataclass(frozen=True)
class Token:
    text: str    # as the user typed it
    model: str   # as the model expects it
    tag: str = ""
    known: bool = True


def tokenize(text):
    """Split text into sentences of Tokens."""
    text = text.translate({0x2018: "'", 0x2019: "'", 0x2014: "--", 0x2013: "--", 0x2026: "..."})
    sentences, current, ended, quote_open = [], [], False, False

    def finish():
        nonlocal current, ended
        if current:
            sentences.append(current)
        current, ended = [], False

    position = 0
    while position < len(text):
        match = TOKEN.match(text, position)
        raw, kind = match.group(), match.lastgroup
        position = match.end()
        if kind == "space":
            if raw.count("\n") >= 2:
                finish()
                quote_open = False
            continue
        if kind == "word" and raw.lower() in ABBREVIATIONS and text[position:position + 1] == ".":
            if text[position + 1:].strip():  # not the end of the text
                raw += "."
                position += 1
        model = raw
        closing = raw in ")]"
        if raw in ('"', "\u201c", "\u201d"):
            opening = raw == "\u201c" or (raw == '"' and not quote_open)
            model, quote_open, closing = ("``", True, False) if opening else ("''", False, True)
        elif kind == "dash":
            model = "--"
        elif kind == "dots":
            model = "."
        if ended and not closing and raw not in (".", "!", "?"):
            finish()
        current.append(Token(raw, model))
        if raw in (".", "!", "?") or kind == "dots":
            ended = True
        if len(current) >= MAX_SENTENCE:
            finish()
    finish()
    return sentences


def model_order(tokens):
    """Token positions in Brown order, which puts a closing quote before . , ! or ?"""
    order = list(range(len(tokens)))
    for i in range(1, len(tokens)):
        if tokens[i].model == "''":
            j = i
            while j > 0 and tokens[order[j - 1]].model in (".", ",", "!", "?"):
                order[j - 1], order[j] = order[j], order[j - 1]
                j -= 1
    return order


@dataclass
class Trellis:
    """The Viterbi table for one sentence, with tokens in the order the model reads them."""
    tokens: list
    order: list           # position of each token in the sentence as typed
    states: list
    scores: np.ndarray    # [t, tag] best log probability ending in tag
    back: np.ndarray      # [t, tag] best previous tag
    path: list            # winning tag index for each word
    log_pi: np.ndarray
    log_A: np.ndarray     # [tag, previous tag]

    def candidates(self, t, limit=6):
        """Strongest tags for word t, best first, always including the winning one."""
        order = np.argsort(-self.scores[t], kind="stable")[:limit].tolist()
        if self.path[t] not in order:
            order[-1] = self.path[t]
        return order

    def parts(self, t, i):
        """(score so far, tag-sequence term, word term); they sum to scores[t, i]."""
        if t == 0:
            before, step = 0.0, self.log_pi[i]
        else:
            previous = self.back[t, i]
            before, step = self.scores[t - 1, previous], self.log_A[i, previous]
        return float(before), float(step), float(self.scores[t, i] - before - step)


class Tagger:
    """The saved model plus the lookups the app needs."""

    def __init__(self, path):
        self.model = Viterbi([])
        if not self.model.load(str(path)):
            raise RuntimeError(f"Could not load the model from {path}.\n"
                               "Run `python __main__.py` in the project folder to create it.")
        self.states = sorted(self.model.B.conditions())
        self.log_pi, self.log_A, self.emissions = self.model._log_params(self.states)

        self.next_word = NextWord(self.model, self.states)
        pairs = Path(path).with_name("next_word_pairs.npz")
        if pairs.exists():
            self.next_word.load_pairs(pairs)
        self.news_next_word = self.load_news(Path(path).parent)

    @staticmethod
    def load_news(folder):
        """The 2020 news predictor, or None if experiments/news_model.py has not been run."""
        model, pairs = Viterbi([]), folder / "news_2020_pairs.npz"
        if not pairs.exists() or not model.load(str(folder / "news_2020_model.pkl")):
            return None
        predictor = NextWord(model, sorted(model.B.conditions()))
        predictor.load_pairs(pairs)
        return predictor

    def known(self, word):
        return word.lower() in self.emissions

    def tag(self, tokens):
        order = model_order(tokens)
        path, _, _ = self.model.viterbi_verbose([tokens[i].model for i in order], self.states)
        tags = dict(zip(order, path, strict=True))
        return [Token(t.text, t.model, tags[i], self.known(t.model))
                for i, t in enumerate(tokens)]

    def trellis(self, tokens):
        order = model_order(tokens)
        tokens = [tokens[i] for i in order]
        path, _, scores = self.model.viterbi_verbose([t.model for t in tokens], self.states)
        back = np.zeros(scores.shape, dtype=int)
        for t in range(1, len(tokens)):
            back[t] = (self.log_A + scores[t - 1]).argmax(axis=1)
        index = {s: i for i, s in enumerate(self.states)}
        return Trellis(tokens, order, self.states, scores, back, [index[p] for p in path],
                       self.log_pi, self.log_A)

    def word_tags(self, word):
        """[(tag, times this word had it in training)], most common first."""
        word = word.lower()
        tags = self.emissions.get(word, ([], []))[0]
        rows = [(self.states[i], self.model.B[self.states[i]].freqdist()[word]) for i in tags]
        return sorted(rows, key=lambda r: (-r[1], r[0]))

    def next_tags(self, tag):
        """[(next tag, probability)], most likely first."""
        if tag not in self.model.A:
            return []
        dist = self.model.A[tag]
        return sorted(((n, dist.prob(n)) for n in dist.samples()), key=lambda r: (-r[1], r[0]))


def show_word(suggestion):
    """Capitalise a suggested word the way it would be written."""
    word, base = suggestion.word, split_tag(suggestion.tag)[0]
    if word == "i" or word.startswith("i'") or base.startswith("NP"):
        return word[:1].upper() + word[1:]
    return word


def join_words(words):
    """Join tokens into a sentence, without a space before punctuation."""
    text = ""
    for word in words:
        text += word if not text or word in (".", ",", "!", "?", ";", ":", ")") else " " + word
    return text


def is_floor(log_prob):
    return math.isclose(log_prob, math.log(FLOOR), abs_tol=1e-6)


def export(path, sentences):
    """Write tagged sentences as CSV, or as word/TAG lines for any other extension."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["sentence", "word", "tag", "meaning", "in_training"])
            for number, sentence in enumerate(sentences, 1):
                for t in sentence:
                    writer.writerow([number, t.text, t.tag, describe(t.tag),
                                     "known" if t.known else "unknown"])
    else:
        lines = (" ".join(f"{t.text}/{t.tag}" for t in s) for s in sentences)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
