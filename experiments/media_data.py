"""Put Brown and GUM into one format, so a tagger trained on one can be tested on the other.

The corpora differ in two ways, and both are handled here:
- Tags. Brown tags and GUM's Penn Treebank tags are mapped to 13 shared classes.
- Tokens. GUM splits "don't" into "do" + "n't" and "Anna's" into "Anna" + "'s". Brown does not,
  so its tokens are split the same way.
"""
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUM_DIR = ROOT / "data" / "gum"  # not in git: the texts have their own licenses
GUM_COMMIT = "8e168382a25686ca6253deb7c4ef839494ddb154"
GUM_URL = "https://raw.githubusercontent.com/UniversalDependencies/UD_English-GUM"
MEDIA = ("news", "podcast", "vlog")

_BROWN = {
    "NOUN": "NN NNS NP NPS NR NRS PN", "ADJ": "JJ JJR JJS JJT AP OD",
    "VERB": "VB VBD VBG VBN VBZ BE BED BEDZ BEG BEM BEN BER BER-N BEZ DO DOD DOZ HV HVD HVG HVN HVZ MD",
    "ADV": "RB RBR RBT RN QL QLP WRB WQL *", "PRON": "PPO PPS PPSS PPL PPLS PP$$ WPO WPS EX PP",
    "DET": "AT DT DTI DTS DTX ABL ABN ABX PP$ WP$ WDT AT-T", "ADP": "IN CS", "CONJ": "CC",
    "NUM": "CD", "PRT": "RP TO POS", "INTJ": "UH", "X": "NIL", ".": ". , : -- ( ) `` '' '",
}
_PENN = {
    "NOUN": "NN NNS NNP NNPS", "ADJ": "JJ JJR JJS", "VERB": "VB VBD VBG VBN VBP VBZ MD",
    "ADV": "RB RBR RBS WRB", "PRON": "PRP WP EX", "DET": "DT PDT PRP$ WP$ WDT", "ADP": "IN",
    "CONJ": "CC", "NUM": "CD", "PRT": "RP TO POS", "INTJ": "UH", "X": "FW GW LS SYM ADD AFX",
    ".": ". , : `` '' -LRB- -RRB- HYPH NFP $",
}
BROWN = {tag: shared for shared, tags in _BROWN.items() for tag in tags.split()}
PENN = {tag: shared for shared, tags in _PENN.items() for tag in tags.split()}


def brown_shared(word, tag):
    """Shared class of a Brown tag (already split, so without + or a possessive ending)."""
    if tag.startswith("FW-"):
        return "X"
    while len(tag) > 3 and tag[-3:] in ("-TL", "-HL", "-NC"):
        tag = tag[:-3]
    if tag == "WDT" and word.lower() in ("what", "whatever"):
        return "PRON"  # as in GUM
    if tag == "RB" and word.lower() in ("yes", "yeah", "no"):
        return "INTJ"  # as in GUM
    return BROWN[tag]


def split_brown(word, tag):
    """Split one Brown token into GUM-style [(word, Brown tag)]."""
    if tag.startswith("FW-"):
        return [(word, tag)]
    base, ending = tag, ""
    while len(base) > 3 and base[-3:] in ("-TL", "-HL", "-NC"):
        base, ending = base[:-3], base[-3:] + ending
    lower = word.lower()
    if "+" in base:
        first, *rest = base.split("+")
        if lower in ("gonna", "gotta", "wanna"):
            return [(word[:3], first + ending), (word[3:], rest[0] + ending)]
        cut = word.rfind("'")
        if len(rest) == 1 and cut > 0:
            return (split_brown(word[:cut], first + ending)
                    + split_brown(word[cut:], rest[0] + ending))
        return [(word, first + ending)]
    if base.endswith("*") and base != "*":
        if lower.endswith("n't"):
            return [(word[:-3], base[:-1] + ending), (word[-3:], "*" + ending)]
        if lower == "cannot":
            return [(word[:3], base[:-1] + ending), (word[3:], "*" + ending)]
        return [(word, base[:-1] + ending)]
    if base.endswith("$") and base not in ("PP$", "WP$", "PP$$"):
        match = re.fullmatch(r"(.+?)('s?)", word, re.IGNORECASE)
        if match:
            return [(match[1], base[:-1] + ending), (match[2], "POS" + ending)]
        return [(word, base[:-1] + ending)]
    return [(word, tag)]


def convert_brown(sentence):
    """Return [(word, Brown tag)] with GUM's tokens and modern punctuation order."""
    out = [pair for word, tag in sentence for pair in split_brown(word, tag)]
    tidy = []
    for word, tag in out:
        before = [w for w, _ in tidy[-2:] if w != "''"]
        if word in ("!", "?") and before[-1:] == [word]:
            continue  # Brown writes "! !" for one exclamation mark
        if tidy and word in (".", ",", "!", "?") and tidy[-1][0] == "''":
            tidy.insert(-1, (word, tag))  # Brown closes the quotation first
        else:
            tidy.append((word, tag))
    return tidy


def download_gum():
    GUM_DIR.mkdir(parents=True, exist_ok=True)
    for part in ("train", "dev", "test"):
        path = GUM_DIR / f"en_gum-ud-{part}.conllu"
        if not path.exists():
            print("downloading", path.name)
            with urllib.request.urlopen(f"{GUM_URL}/{GUM_COMMIT}/{path.name}", timeout=60) as r:
                data = r.read()
            path.write_bytes(data)


def penn_shared(word, lemma, tag):
    if tag == "WDT" and lemma == "that":
        return "PRON"  # Brown tags relative "that" as a pronoun
    if tag == "CC" and word.lower() == "both":
        return "DET"  # as in Brown
    return PENN[tag]


def load_gum():
    """Return documents: {id, genre, year, sents: [[(word, Penn tag, shared class)]]}."""
    download_gum()
    docs, sent = [], []
    for path in sorted(GUM_DIR.glob("*.conllu")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# newdoc id"):
                docs.append({"id": line.split("=", 1)[1].strip(), "sents": []})
            elif line.startswith("# meta::genre"):
                docs[-1]["genre"] = line.split("=", 1)[1].strip()
            elif line.startswith("# meta::dateCreated"):
                docs[-1]["year"] = int(line.split("=", 1)[1].strip()[:4])
            elif line and line[0].isdigit():
                fields = line.split("\t")
                if fields[0].isdigit():
                    word, lemma, tag = fields[1], fields[2], fields[4]
                    shared = penn_shared(word, lemma, tag)
                    word = word.replace("\u2019", "'").replace("\u2018", "'")
                    if tag in ("``", "''"):
                        word = tag
                    elif word in ("\u2014", "\u2013", "--"):
                        word, shared = "--", "."
                    sent.append((word, tag, shared))
            elif not line and sent:
                docs[-1]["sents"].append(sent)
                sent = []
    return docs


def is_test(doc):
    """The test set: news, podcasts and vlogs created in 2020 or later."""
    return doc["genre"] in MEDIA and doc["year"] >= 2020
