"""Draw every figure in figures/ from the numbers in results/.

Usage, from the project root: python experiments/plot_results.py
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, NullLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"

HMM, BASELINE = "#257de0", "#f47230"  # colour follows the tagger in every figure
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.titlelocation": "left",
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlepad": 14,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "legend.labelcolor": MUTED, "savefig.dpi": 200,
})


def read(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIGURES.name + "/" + name)


def cv_accuracy(summary):
    fig, ax = plt.subplots(figsize=(7, 3))
    groups = [("all", "All words"), ("known", "Known words"), ("unknown", "Unknown words")]
    for offset, name, color, label in ((-0.17, "hmm", HMM, "HMM + Viterbi"),
                                       (0.17, "baseline", BASELINE, "Most frequent tag")):
        for i, (key, _) in enumerate(groups):
            value, low, high = summary["cv"][name][key]
            ax.barh(i + offset, value, height=0.3, color=color, label=label if i == 0 else None)
            ax.plot([low, high], [i + offset] * 2, color=INK, lw=1.2)
            ax.text(high + 0.012, i + offset, f"{value:.1%}", va="center")
    ax.set(yticks=range(3), yticklabels=[g[1] for g in groups], xlim=(0, 1.08),
           xticks=np.arange(0, 1.01, 0.2), xlabel="Tagging accuracy (95% interval over documents)",
           title="The HMM beats the baseline, but unknown words stay hard")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0))
    save(fig, "cv_accuracy.png")


def learning_curve(summary):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = [row["train_sentences"] for row in summary["curve"]]
    for name, color, label in (("hmm", HMM, "HMM + Viterbi"),
                               ("baseline", BASELINE, "Most frequent tag")):
        mean = np.array([row[name][0] for row in summary["curve"]])
        half = np.array([row[name][1] for row in summary["curve"]])
        ax.fill_between(x, mean - half, mean + half, color=color, alpha=0.12, lw=0)
        ax.plot(x, mean, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=label)
        ax.annotate(f"{mean[-1]:.1%}", (x[-1], mean[-1]), xytext=(9, 0),
                    textcoords="offset points", va="center")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set(xlabel="Training sentences (log scale)", ylabel="Accuracy on held-out documents",
           title="The HMM pulls ahead once it has enough labelled text")
    ax.grid(axis="y")
    ax.legend(loc="lower right")
    save(fig, "learning_curve.png")


def train_effect(summary):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    by_repeat = defaultdict(list)
    for row in read("train_effect.csv"):
        by_repeat[row["repeat"]].append(float(row["hmm"]))
    for i, values in enumerate(by_repeat.values()):
        ax.plot(100 * (np.array(values) - values[0]), color=AXIS, lw=1,
                label="One random split" if i == 0 else None)
    mean = np.array([100 * row["change"][0] for row in summary["train"]])
    half = np.array([100 * row["change"][1] for row in summary["train"]])
    x = np.arange(len(mean))
    ax.axhline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.fill_between(x, mean - half, mean + half, color=HMM, alpha=0.12, lw=0)
    ax.plot(x, mean, color=HMM, lw=2, marker="o", ms=7, mec="white", mew=1.5,
            label="Mean and 95% interval")
    ax.annotate(f"{mean[-1]:+.2f}", (x[-1], mean[-1]), xytext=(9, 0),
                textcoords="offset points", va="center")
    ax.set(xticks=x, xlabel="train() iterations", ylabel="Accuracy change (points)",
           title="Retraining on its own guesses slightly lowers accuracy")
    ax.grid(axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncols=2)
    save(fig, "train_effect.png")


def genre_accuracy():
    totals = defaultdict(Counter)
    for row in read("cv_documents.csv"):
        c = totals[row["genre"]]
        c["words"] += int(row["known"]) + int(row["unknown"])
        for name in ("hmm", "baseline"):
            c[name] += int(row[f"{name}_known_right"]) + int(row[f"{name}_unknown_right"])
    genres = sorted(totals, key=lambda g: totals[g]["hmm"] / totals[g]["words"])
    hmm, base = ([totals[g][n] / totals[g]["words"] for g in genres] for n in ("hmm", "baseline"))
    fig, ax = plt.subplots(figsize=(7, 5))
    y = np.arange(len(genres))
    ax.hlines(y, base, hmm, color=AXIS, lw=1.5, zorder=1)
    ax.scatter(hmm, y, s=70, color=HMM, ec="white", lw=1.5, label="HMM + Viterbi", zorder=2)
    ax.scatter(base, y, s=70, color=BASELINE, ec="white", lw=1.5,
               label="Most frequent tag", zorder=2)
    for i in (0, len(genres) - 1):
        ax.annotate(f"{hmm[i]:.1%}", (hmm[i], i), xytext=(9, 0),
                    textcoords="offset points", va="center")
    ax.set(yticks=y, yticklabels=[g.replace("_", " ").capitalize() for g in genres],
           xlabel="Tagging accuracy (axis does not start at zero)",
           title="The HMM leads in every genre" if all(h > b for h, b in zip(hmm, base))
           else "Accuracy by genre")
    ax.margins(x=0.09)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncols=2)
    save(fig, "genre_accuracy.png")


def confusion_matrix(top=14):
    counts = {(r["true"], r["predicted"]): int(r["count"]) for r in read("confusions.csv")}
    true_totals, errors = Counter(), Counter()
    for (t, p), n in counts.items():
        true_totals[t] += n
        if t != p:
            errors[t] += n
            errors[p] += n
    tags = [t for t, _ in errors.most_common(top)]
    tags.sort(key=lambda t: -true_totals[t])
    share = np.array([[counts.get((t, p), 0) / true_totals[t] for p in tags] for t in tags])
    shown = share.copy()
    np.fill_diagonal(shown, np.nan)  # the diagonal would swamp the errors
    cmap = BLUES.copy()
    cmap.set_bad("#efefef")
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    image = ax.imshow(shown, cmap=cmap, vmin=0)
    limit = np.nanmax(shown)
    for i in range(len(tags)):
        ax.text(i, i, f"{share[i, i]:.0%}", ha="center", va="center", color=MUTED, fontsize=8)
        for j in range(len(tags)):
            if i != j and share[i, j] >= 0.03:
                ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.5 * limit else INK)
    ax.set(xticks=range(len(tags)), yticks=range(len(tags)), xticklabels=tags, yticklabels=tags,
           xlabel="Predicted tag", ylabel="True tag", title="Where the HMM goes wrong")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, shrink=0.7, format=PercentFormatter(1, decimals=0))
    bar.outline.set_visible(False)
    bar.set_label("Share of the true tag's words\n(gray diagonal: tagged correctly)")
    save(fig, "confusion_matrix.png")


def media_test():
    data = json.loads((RESULTS / "media_summary.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1, 1.05])
    models = data["models"]
    rows = [("Brown held out\n(1961, no change of period)", data["reference"]),
            ("Trained on Brown", models["brown"]),
            ("Trained on GUM", models["gum"]),
            ("Trained on both\n(simplified tags)", models["both_shared"])]
    for y, (_, row) in enumerate(rows):
        for key, color, label in (("hmm", HMM, "HMM + Viterbi"),
                                  ("baseline", BASELINE, "Most frequent tag")):
            value, low, high = row[key]
            left.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round")
            left.scatter(value, y, s=70, color=color, ec="white", lw=1.5, zorder=3,
                         label=label if y == 0 else None)
        left.annotate(f"{row['hmm'][0]:.1%}", (row["hmm"][0], y), xytext=(0, 9),
                      textcoords="offset points", ha="center")
    left.axhline(0.5, color=AXIS, lw=1)
    left.set(yticks=range(4), yticklabels=[r[0] for r in rows], ylim=(3.5, -0.6),
             title="Held-out Brown, then 2020\u20132024 media")
    left.legend(loc="upper left", bbox_to_anchor=(-0.45, -0.17), ncols=2)

    genres = sorted(data["brown_on_gum_genres"].items(), key=lambda g: -g[1][0])
    names = {"bio": "Biography", "court": "Court hearing", "letter": "Letter",
             "voyage": "Travel guide", "whow": "How-to guide"}
    media = ("news", "podcast", "vlog")
    for y, (genre, (value, low, high)) in enumerate(genres):
        color = HMM if genre in media else AXIS
        right.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round")
        right.scatter(value, y, s=60, color=color, ec="white", lw=1.5, zorder=3)
    reference = data["reference"]["hmm"][0]
    right.axvline(reference, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    right.annotate(f"Brown held out {reference:.1%}", (reference, len(genres) - 1),
                   xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                   color=MUTED, fontsize=9)
    right.set(yticks=range(len(genres)), ylim=(len(genres) - 0.4, -0.6),
              yticklabels=[names.get(g, g.capitalize()) for g, _ in genres],
              title="Brown-trained HMM on all GUM text types")
    for tick, (genre, _) in zip(right.get_yticklabels(), genres):
        if genre in media:
            tick.set(color=INK, fontweight="bold")
    for ax in (left, right):
        ax.set_xlabel("Accuracy on words, 95% interval (axis does not start at zero)")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
    fig.tight_layout(w_pad=3)
    save(fig, "media_test.png")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    data = json.loads((RESULTS / "summary.json").read_text())
    cv_accuracy(data)
    learning_curve(data)
    train_effect(data)
    genre_accuracy()
    confusion_matrix()
    media_test()
