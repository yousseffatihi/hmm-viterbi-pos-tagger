"""The main window and its tabs."""
import html
import json
import math
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QComboBox, QCompleter, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
                               QTabWidget, QVBoxLayout, QWidget)

from gui import theme
from gui.core import (GROUPS, Tagger, describe, export, is_floor, join_words, show_word,
                      tokenize)
from gui.widgets import BarList, ChainView, GridView, TokenView
from utils.next_word import PAIR_WEIGHT, SENTENCE_END

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "my_trained_viterbi.pkl"
EXAMPLES = [
    "I remember all those things.",
    "They can fish in the old river, but they can't can the fish.",
    "The run was long, so we run every day.",
    "She said that that book was hers.",
    "The blorptastic robot smiled at Anna.",
]
FIGURES = [
    ("cv_accuracy.png", "The HMM beats the baseline, which gives every word its most common tag. "
     "Words missing from the training text are still hard."),
    ("learning_curve.png", "More hand-tagged text helps both methods. The HMM needs about 400 "
     "sentences before it pulls ahead."),
    ("train_effect.png", "Letting the model retrain on its own guesses slightly lowered accuracy, "
     "so this app's model does not use it."),
    ("genre_accuracy.png", "Fiction is easiest to tag and news is hardest."),
    ("confusion_matrix.png", "The most common mistake is between ordinary nouns (NN) and nouns "
     "inside titles (NN-TL)."),
    ("media_test.png", "On podcasts, vlogs and news from 2020 to 2024 the model loses about 4 points. "
     "These scores use 13 simplified word classes, so they cannot be compared with the ones above."),
]


def label(text="", name="", wrap=True):
    widget = QLabel(text)
    widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


def scroll(widget):
    area = QScrollArea()
    area.setWidget(widget)
    area.setWidgetResizable(True)
    return area


class Loader(QThread):
    loaded = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            self.loaded.emit(Tagger(MODEL))
        except Exception as error:
            self.failed.emit(str(error))


class TagJob(QThread):
    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, tagger, text):
        super().__init__()
        self.tagger, self.text = tagger, text

    def run(self):
        try:
            sentences = tokenize(self.text)
            tagged = []
            for n, sentence in enumerate(sentences, 1):
                if self.isInterruptionRequested():
                    return
                tagged.append(self.tagger.tag(sentence))
                if n % 20 == 0:
                    self.progress.emit(n, len(sentences))
            self.done.emit(tagged)
        except Exception as error:
            self.failed.emit(str(error))


class TagTab(QWidget):
    tagged = Signal(object)
    explain = Signal(int, int)

    def __init__(self, colors):
        super().__init__()
        self.tagger, self.job, self.sentences, self.selection = None, None, [], None
        self.input = QPlainTextEdit(EXAMPLES[0])
        self.input.setPlaceholderText("Type or paste English text")
        self.input.setAccessibleName("Text to tag")
        self.input.setTabChangesFocus(True)
        self.input.setFixedHeight(96)
        self.button = QPushButton("Loading model…")
        self.button.setObjectName("primary")
        self.button.setToolTip("Ctrl+Enter")
        self.button.setEnabled(False)
        self.button.clicked.connect(self.start)
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(keys), self, activated=self.start)
        self.examples = QComboBox()
        self.examples.addItem("Try an example")
        self.examples.addItems(EXAMPLES)
        self.examples.setAccessibleName("Example sentences")
        self.examples.activated.connect(self.use_example)
        self.export_button = QPushButton("Export…")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.save)
        self.status = label(name="muted")
        row = QHBoxLayout()
        for widget in (self.button, self.examples):
            row.addWidget(widget)
        row.addWidget(self.status, 1)
        row.addWidget(self.export_button)

        self.legend = label()
        self.view = TokenView(colors)
        self.view.selected.connect(self.show_token)
        self.detail = label("Click a word to see what its tag means.")
        self.detail.setMinimumHeight(48)
        self.why = QPushButton("See how Viterbi chose it")
        self.why.setEnabled(False)
        self.why.clicked.connect(lambda: self.explain.emit(*self.selection))
        bottom = QHBoxLayout()
        bottom.addWidget(self.detail, 1)
        bottom.addWidget(self.why)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(self.input)
        layout.addLayout(row)
        layout.addWidget(self.legend)
        layout.addWidget(self.view, 1)
        layout.addLayout(bottom)
        self.set_colors(colors)
        self.input.textChanged.connect(self.text_changed)

    def set_colors(self, colors):
        self.view.set_colors(colors)
        self.legend.setText("&nbsp;&nbsp; ".join(
            f"<span style='color:{colors['groups'][g]}'>■</span>&nbsp;{g.replace(' ', '&nbsp;')}"
            for g in GROUPS))

    def ready(self, tagger):
        self.tagger = tagger
        self.button.setText("Tag")
        self.button.setEnabled(True)
        self.start()

    def text_changed(self):
        if self.sentences:
            self.status.setText("Text changed. Press Tag to update.")

    def use_example(self, index):
        if index:
            self.input.setPlainText(EXAMPLES[index - 1])
            self.examples.setCurrentIndex(0)
            self.start()

    def start(self):
        if self.tagger is None or self.job is not None:
            return
        self.button.setEnabled(False)
        self.status.setText("Tagging…")
        self.job = TagJob(self.tagger, self.input.toPlainText())
        self.job.progress.connect(
            lambda n, total: self.status.setText(f"Tagging… {n:,} of {total:,} sentences"))
        self.job.done.connect(self.finish)
        self.job.failed.connect(lambda message: self.status.setText(f"Could not tag: {message}"))
        self.job.finished.connect(self.job_ended)
        self.source = self.input.toPlainText()
        self.job.start()

    def job_ended(self):
        self.job = None
        self.button.setEnabled(True)

    def finish(self, sentences):
        self.sentences, self.selection = sentences, None
        self.view.set_sentences(sentences)
        self.why.setEnabled(False)
        self.detail.setText("Click a word to see what its tag means.")
        self.export_button.setEnabled(bool(sentences))
        words = sum(map(len, sentences))
        unknown = sum(not t.known for s in sentences for t in s)
        if not words:
            self.status.setText("Type some text first.")
        elif self.input.toPlainText() != self.source:
            self.status.setText("Text changed. Press Tag to update.")
        else:
            note = f", {unknown:,} not seen in training" if unknown else ""
            self.status.setText(f"{words:,} word{'s' * (words != 1)} and punctuation marks{note}"
                                if words != 1 else f"1 word{note}")
        self.tagged.emit(sentences)

    def show_token(self, s, t):
        self.selection = (s, t)
        token = self.sentences[s][t]
        if token.known:
            total = sum(n for _, n in self.tagger.word_tags(token.model))
            note = f"Seen {total:,} time{'s' * (total != 1)} in training."
        else:
            note = "Never seen in training, so this tag is a guess from the words around it."
        self.detail.setText(f"<b>{html.escape(token.text)}</b> &nbsp;{html.escape(token.tag)}: "
                            f"{html.escape(describe(token.tag))}<br>{note}")
        self.why.setEnabled(True)

    def save(self):
        path, chosen = QFileDialog.getSaveFileName(
            self, "Export tagged text", str(Path.home() / "tagged.csv"),
            "CSV table (*.csv);;Plain text, word/TAG (*.txt)")
        if not path:
            return
        if not Path(path).suffix:
            path += ".txt" if "txt" in chosen else ".csv"
        try:
            export(path, self.sentences)
            self.status.setText(f"Saved {path}")
        except OSError as error:
            QMessageBox.warning(self, "Export failed", str(error))


class ViterbiTab(QWidget):
    def __init__(self, colors):
        super().__init__()
        self.tagger, self.sentences, self.trellis, self.step = None, [], None, 0
        self.sentence = QComboBox()
        self.sentence.setAccessibleName("Sentence to explain")
        self.sentence.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sentence.currentIndexChanged.connect(self.load)
        self.back = QPushButton("Back")
        self.next = QPushButton("Next")
        self.play = QPushButton("Play")
        self.end = QPushButton("Show result")
        self.next.setObjectName("primary")
        self.back.clicked.connect(lambda: self.go(self.step - 1))
        self.next.clicked.connect(lambda: self.go(self.step + 1))
        self.play.clicked.connect(self.toggle)
        self.end.clicked.connect(lambda: self.go(self.last))
        self.timer = QTimer(self, interval=900)
        self.timer.timeout.connect(lambda: self.go(self.step + 1, playing=True))
        self.caption = label(name="heading")
        self.caption.setMinimumHeight(44)
        self.grid = GridView(colors)
        self.grid.selected.connect(self.explain)
        self.area = QScrollArea()
        self.area.setWidget(self.grid)
        self.detail = label()
        self.detail.setMinimumHeight(96)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop)

        row = QHBoxLayout()
        row.addWidget(self.sentence, 1)
        for button in (self.back, self.next, self.play, self.end):
            row.addWidget(button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        layout.addLayout(row)
        layout.addWidget(self.caption)
        layout.addWidget(self.area, 1)
        layout.addWidget(self.detail)
        self.load(-1)

    @property
    def last(self):
        """Steps: one for each word, then one to trace the winning path back."""
        return len(self.trellis.tokens) + 1 if self.trellis else 0

    def set_colors(self, colors):
        self.grid.set_colors(colors)

    def set_sentences(self, tagger, sentences):
        self.tagger, self.sentences = tagger, sentences
        self.sentence.blockSignals(True)
        self.sentence.clear()
        for n, s in enumerate(sentences, 1):
            text = " ".join(t.text for t in s)
            self.sentence.addItem(f"{n}. {text[:90]}{'…' if len(text) > 90 else ''}")
        self.sentence.blockSignals(False)
        self.load(self.sentence.currentIndex())

    def load(self, index):
        self.timer.stop()
        self.trellis = self.tagger.trellis(self.sentences[index]) if index >= 0 else None
        self.grid.set_trellis(self.trellis)
        self.go(min(1, self.last))

    def toggle(self):
        if self.timer.isActive():
            self.timer.stop()
        else:
            if self.step >= self.last:
                self.go(1)
            self.timer.start()
        self.play.setText("Pause" if self.timer.isActive() else "Play")

    def go(self, step, playing=False):
        self.step = max(min(1, self.last), min(step, self.last))
        if not playing or self.step == self.last:
            self.timer.stop()
        self.play.setText("Pause" if self.timer.isActive() else "Play")
        for button in (self.next, self.end):
            button.setEnabled(self.step < self.last)
        self.back.setEnabled(self.step > 1)
        self.play.setEnabled(self.last > 0)
        words = self.last - 1
        traced = self.last > 0 and self.step == self.last
        self.grid.show_steps(min(self.step, words) if self.trellis else 0, traced)
        note = "Click a tag to see how its score is worked out."
        if self.trellis:
            note += (f" Only the strongest of the model's {len(self.trellis.states)} tags are "
                     "shown for each word.")
            if self.trellis.order != sorted(self.trellis.order):
                note += (" The closing quote comes before the punctuation here because the "
                         "training text is written that way.")
        self.detail.setText(note)
        if not self.trellis:
            self.caption.setText("Tag some text first, then come back to see how it was done.")
            self.detail.setText("")
            return
        if traced:
            self.caption.setText("Done. Start from the best tag for the last word and follow the "
                                 "lines back: the blue path is the answer.")
        elif self.step == 1:
            self.caption.setText("Step 1. Score each tag for the first word: how often does a "
                                 "sentence start with it, and how well does it fit the word?")
        else:
            word = self.trellis.tokens[self.step - 1].text
            self.caption.setText(f"Step {self.step} of {words}. For “{word}”, keep only the best "
                                 "way to reach each tag. The gray lines show where it came from.")
        self.reveal(min(self.step, words) - 1)

    def reveal(self, t):
        x = t * self.grid.COLUMN + self.grid.COLUMN // 2
        self.area.ensureVisible(x, self.area.verticalScrollBar().value(), self.grid.COLUMN, 0)

    def focus_word(self, s, t):
        self.sentence.setCurrentIndex(s)
        self.go(self.last)
        column = self.trellis.order.index(t)
        self.grid.choose(column, self.trellis.path[column])
        self.reveal(column)

    def explain(self, t, i):
        trellis = self.trellis
        tag, word = trellis.states[i], trellis.tokens[t].text
        before, step, emission = trellis.parts(t, i)

        if t:
            previous = trellis.states[trellis.back[t, i]]
            lines = [f"Best score up to “{trellis.tokens[t - 1].text}” as {previous}: "
                     f"{before:.2f}",
                     f"How often {tag} follows {previous}: {chance(step)} ({step:+.2f})"]
        else:
            lines = [f"How often a sentence starts with {tag}: {chance(step)} ({step:+.2f})"]
        lines.append(f"How often a {tag} word is “{word}”: {chance(emission)} ({emission:+.2f})")
        body = "<br>".join(html.escape(line) for line in lines)
        self.detail.setText(
            f"<b>{html.escape(word)} as {html.escape(tag)}</b> ({html.escape(describe(tag))})"
            f"<br>{body}<br><b>Total: {trellis.scores[t, i]:.2f}</b> "
            "(log probability; closer to 0 is better)")


def chance(value):
    """A log probability in plain words."""
    if is_floor(value):
        return "never seen in training, so a tiny fixed value"
    p = math.exp(value)
    return f"{p:.1%}" if p >= 0.001 else f"about 1 in {1 / p:,.0f}"


class NextWordTab(QWidget):
    LONGEST = 40  # words

    def __init__(self, colors):
        super().__init__()
        self.tagger, self.words = None, []
        self.input = QLineEdit("I")
        self.input.setPlaceholderText("Start a sentence, or pick a first word below")
        self.input.setAccessibleName("Sentence so far. Press Enter to update the suggestions.")
        self.input.returnPressed.connect(self.read_input)
        self.mode = QComboBox()
        self.mode.setAccessibleName("What the suggestions are based on")
        self.mode.addItem("Words from 1961 (Brown)", (False, PAIR_WEIGHT))
        self.mode.addItem("Words from 2020 (news)", (True, PAIR_WEIGHT))
        self.mode.addItem("Tags only (plain Viterbi)", (False, 0))
        self.mode.currentIndexChanged.connect(self.refresh)
        self.best = QPushButton("Add best guess")
        self.best.setObjectName("primary")
        self.best.clicked.connect(self.add_best)
        self.undo = QPushButton("Undo")
        self.undo.clicked.connect(lambda: self.set_words(self.words[:-1]))
        self.restart = QPushButton("Start over")
        self.restart.clicked.connect(lambda: self.set_words([]))
        self.caption = label(name="heading")
        self.path = label()
        self.path.setMinimumHeight(44)
        self.chain = ChainView(colors)
        self.chain.picked.connect(lambda n, word: self.set_words(self.words[:n] + [word]))
        self.chain.pointed.connect(self.explain)
        self.area = QScrollArea()
        self.area.setWidget(self.chain)
        self.detail = label()
        self.detail.setMinimumHeight(116)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop)

        row = QHBoxLayout()
        row.addWidget(self.input, 1)
        for widget in (self.mode, self.best, self.undo, self.restart):
            row.addWidget(widget)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        layout.addLayout(row)
        layout.addWidget(self.caption)
        layout.addWidget(self.area, 1)
        layout.addWidget(self.path)
        layout.addWidget(self.detail)
        for widget in (self.input, self.mode, self.best, self.undo, self.restart):
            widget.setEnabled(False)

    def set_colors(self, colors):
        self.chain.set_colors(colors)

    def ready(self, tagger):
        self.tagger = tagger
        if not tagger.next_word.pairs:  # the word-pair file is missing
            self.mode.setCurrentIndex(2)
            self.mode.model().item(0).setEnabled(False)
        if tagger.news_next_word is None:
            self.mode.model().item(1).setEnabled(False)
        for widget in (self.input, self.mode, self.restart):
            widget.setEnabled(True)
        self.read_input()

    def read_input(self):
        """Use the last sentence typed."""
        sentences = tokenize(self.input.text())
        self.set_words([t.model for t in sentences[-1]] if sentences else [])

    def set_words(self, words):
        self.words = words[:self.LONGEST]
        self.input.setText(join_words(self.words))
        self.refresh()

    @property
    def predictor(self):
        news, _ = self.mode.currentData()
        return self.tagger.news_next_word if news else self.tagger.next_word

    def suggest(self, n):
        _, weight = self.mode.currentData()
        return self.predictor.suggest(self.words[:n], weight=weight)

    def refresh(self):
        if self.tagger is None:
            return
        columns = []
        for n, word in enumerate(self.words):
            options = self.suggest(n)
            if word.lower() not in [option.word for option in options]:
                options = options[:-1]  # make room for the user's own word
            columns.append((word, options))
        ended = bool(self.words) and self.words[-1] in SENTENCE_END
        full = len(self.words) >= self.LONGEST
        options = [] if ended or full else self.suggest(len(self.words))
        if options:
            columns.append((None, options))
        self.chain.set_columns(columns)
        self.best.setEnabled(bool(options))
        self.undo.setEnabled(bool(self.words))
        if ended:
            self.caption.setText("The sentence has ended. Undo, or start over.")
        elif full:
            self.caption.setText(f"That is the limit of {self.LONGEST} words. Undo, or start over.")
        elif self.words:
            self.caption.setText(f"What could follow “{self.words[-1]}”? Click a word to choose it.")
        else:
            self.caption.setText("How could a sentence start? Click a word to choose it.")
        self.show_path()
        if options:
            self.explain(len(self.words), options[0])
        else:
            self.detail.setText("")
        QTimer.singleShot(0, self.reveal)

    def reveal(self):
        bar = self.area.horizontalScrollBar()
        bar.setValue(bar.maximum())

    def tags(self, words):
        if not words:
            return []
        return self.predictor.model.viterbi_verbose(words, self.predictor.states)[0]

    def show_path(self):
        """Show the tags so far, and point out any that the newest word made Viterbi change."""
        tags = self.tags(self.words)
        if not tags:
            self.path.setText("")
            return
        text = " → ".join(f"{html.escape(w)}&nbsp;<b>{html.escape(t)}</b>"
                          for w, t in zip(self.words, tags))
        changed = [f"“{html.escape(w)}” from {html.escape(old)} to {html.escape(new)}"
                   for w, old, new in zip(self.words, self.tags(self.words[:-1]), tags) if old != new]
        if changed:
            text += (f"<br>“{html.escape(self.words[-1])}” made Viterbi change its mind about "
                     + ", ".join(changed) + ".")
        self.path.setText(f"Best tags so far: {text}")

    def add_best(self):
        self.set_words(self.words + [show_word(self.suggest(len(self.words))[0])])

    def explain(self, n, option):
        word, tag = show_word(option), option.tag
        if n:
            before = self.words[n - 1]
            lines = [f"Best score up to “{before}” as {option.previous}: {option.before:.2f}",
                     f"How often {tag} follows {option.previous}: {chance(option.tag_step)}"]
        else:
            lines = [f"How often a sentence starts with {tag}: {chance(option.tag_step)}"]
        lines.append(f"How often a {tag} word is “{word}”: {chance(option.word_step)}")
        _, weight = self.mode.currentData()
        if n and weight:
            seen = chance(math.log(option.pair)) if option.pair else "never in training"
            lines.append(f"How often “{word}” came right after “{before}”: {seen} "
                         f"(counts for {weight:.0%} of this step)")
        body = "<br>".join(html.escape(line) for line in lines)
        self.detail.setText(
            f"<b>{html.escape(word)} as {html.escape(tag)}</b> ({html.escape(describe(tag))})"
            f"<br>{body}<br><b>Total: {option.score:.2f}</b> "
            "(log probability; closer to 0 is better)")


class ExploreTab(QWidget):
    LIMIT = 12

    def __init__(self, colors):
        super().__init__()
        self.tagger = None
        self.word = QLineEdit()
        self.word.setPlaceholderText("Type a word, such as run")
        self.word.setAccessibleName("Word to look up")
        self.word.textChanged.connect(self.show_word)
        self.word_note = label(name="muted")
        self.word_bars = BarList(colors, "Type a word to see its tags.")
        self.tag = QComboBox()
        self.tag.setAccessibleName("Tag to look up")
        self.tag.setEditable(True)
        self.tag.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.tag.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tag.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.tag.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.tag.currentIndexChanged.connect(self.show_tag)
        self.tag_note = label(name="muted")
        self.tag_bars = BarList(colors)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(24)
        for title, control, note, bars in (
                ("Which tags does a word get?", self.word, self.word_note, self.word_bars),
                ("What usually comes after a tag?", self.tag, self.tag_note, self.tag_bars)):
            column = QVBoxLayout()
            column.setSpacing(10)
            column.addWidget(label(title, "heading"))
            column.addWidget(control)
            column.addWidget(note)
            column.addWidget(scroll(bars), 1)
            layout.addLayout(column, 1)

    def set_colors(self, colors):
        self.word_bars.set_colors(colors)
        self.tag_bars.set_colors(colors)

    def ready(self, tagger):
        self.tagger = tagger
        self.tag.blockSignals(True)
        for state in tagger.states:
            self.tag.addItem(f"{state}: {describe(state)}", state)
        self.tag.blockSignals(False)
        self.word.setText("run")
        self.tag.setCurrentIndex(self.tag.findData("AT"))

    def show_word(self, text):
        if self.tagger is None:
            return
        rows = self.tagger.word_tags(text.strip())
        total = sum(n for _, n in rows)
        self.word_note.setText(f"Seen {total:,} time{'s' * (total != 1)} in training, "
                               f"with {len(rows)} tag{'s' * (len(rows) != 1)}" if rows else "")
        empty = (f"“{text.strip()}” is not in the training text. The tagger would have to guess."
                 if text.strip() else "Type a word to see its tags.")
        self.word_bars.set_rows([(t, n / total, f"{n / total:.1%}") for t, n in rows], empty)

    def show_tag(self, index):
        tag = self.tag.itemData(index)
        rows = self.tagger.next_tags(tag)
        extra = f", showing the top {self.LIMIT}" if len(rows) > self.LIMIT else ""
        self.tag_note.setText(f"{len(rows)} different tags can follow {tag}{extra}")
        self.tag_bars.set_rows([(t, p, f"{p:.1%}") for t, p in rows[:self.LIMIT]],
                               "Nothing followed this tag in training.")


class Figure(QLabel):
    """An image that shrinks to fit the width it is given and stays sharp."""

    def __init__(self, path, description):
        super().__init__()
        self.setObjectName("figure")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAccessibleName(description)
        self.source = QPixmap(str(path))
        if self.source.isNull():
            self.setText(f"{Path(path).name} is missing. "
                         "Run python experiments/plot_results.py to draw it.")

    def fit(self, width):
        if self.source.isNull():
            return
        ratio = self.devicePixelRatioF()
        image = self.source.scaledToWidth(int(min(width, 820) * ratio),
                                          Qt.TransformationMode.SmoothTransformation)
        image.setDevicePixelRatio(ratio)
        self.setPixmap(image)
        self.setFixedHeight(int(image.height() / ratio) + 32)


class ResultsTab(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(12)
        try:
            cv = json.loads((ROOT / "results" / "summary.json").read_text())["cv"]
            hmm, baseline = cv["hmm"]["all"][0], cv["baseline"]["all"][0]
            layout.addWidget(label(f"{hmm:.1%}", "hero"))
            layout.addWidget(label(
                f"of words tagged correctly in 10-fold cross-validation on {cv['words']:,} words. "
                f"Giving each word its most common tag scores {baseline:.1%}."))
        except (OSError, KeyError, ValueError):
            layout.addWidget(label("results/summary.json is missing or unreadable. Run "
                                   "python experiments/run_experiments.py to create it."))
        self.figures = []
        for name, text in FIGURES:
            layout.addSpacing(16)
            layout.addWidget(label(text, "heading"))
            figure = Figure(ROOT / "figures" / name, text)
            self.figures.append(figure)
            layout.addWidget(figure)
        layout.addStretch()
        self.setWidget(content)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        for figure in self.figures:
            figure.fit(self.viewport().width() - 90)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Viterbi Tagger")
        self.resize(1120, 780)
        self.setMinimumSize(780, 600)
        self.hints = QGuiApplication.styleHints()
        colors = theme.colors(self.is_dark())
        self.tag_tab, self.viterbi_tab = TagTab(colors), ViterbiTab(colors)
        self.next_tab = NextWordTab(colors)
        self.explore_tab, self.results_tab = ExploreTab(colors), ResultsTab()
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        for tab, name in ((self.tag_tab, "Tag text"), (self.viterbi_tab, "Viterbi steps"),
                          (self.next_tab, "Next word"), (self.explore_tab, "Explore model"), (self.results_tab, "Results")):
            self.tabs.addTab(tab, name)
        self.setCentralWidget(self.tabs)
        self.apply_theme()
        self.hints.colorSchemeChanged.connect(self.apply_theme)
        self.tag_tab.tagged.connect(
            lambda s: self.viterbi_tab.set_sentences(self.tag_tab.tagger, s))
        self.tag_tab.explain.connect(self.show_explanation)

        self.loader = Loader()
        self.loader.loaded.connect(self.tag_tab.ready)
        self.loader.loaded.connect(self.next_tab.ready)
        self.loader.loaded.connect(self.explore_tab.ready)
        self.loader.failed.connect(self.load_failed)
        self.loader.start()

    def is_dark(self):
        return self.hints.colorScheme() == Qt.ColorScheme.Dark

    def apply_theme(self, *_):
        colors = theme.colors(self.is_dark())
        self.setStyleSheet(theme.style_sheet(colors))
        for tab in (self.tag_tab, self.viterbi_tab, self.next_tab, self.explore_tab):
            tab.set_colors(colors)

    def show_explanation(self, s, t):
        self.tabs.setCurrentWidget(self.viterbi_tab)
        self.viterbi_tab.focus_word(s, t)

    def load_failed(self, message):
        self.tag_tab.button.setText("No model")
        self.tag_tab.status.setText(message)

    def closeEvent(self, event):
        self.viterbi_tab.timer.stop()
        self.loader.wait()
        if self.tag_tab.job is not None:
            self.tag_tab.job.requestInterruption()
            self.tag_tab.job.wait()
        super().closeEvent(event)
