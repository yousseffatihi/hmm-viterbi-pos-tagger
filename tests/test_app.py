"""Check the app's behaviour without a screen. Run: python -m unittest tests.test_app"""
import csv
import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QElapsedTimer, QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from gui.core import describe, export, split_tag, tokenize, _describe_simple
from gui.window import MainWindow


def pause(ms):
    """Run the event loop. QTest.qWait() would hold Python's lock and stall the worker thread."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")
        cls.window = MainWindow()
        cls.window.show()
        cls.wait(lambda: cls.window.tag_tab.sentences)

    @classmethod
    def tearDownClass(cls):
        cls.window.close()

    @staticmethod
    def wait(condition, seconds=60):
        end = time.time() + seconds
        while not condition():
            if time.time() > end:
                raise TimeoutError
            pause(10)

    def tag(self, text):
        tab = self.window.tag_tab
        self.wait(lambda: tab.job is None)
        tab.input.setPlainText(text)
        tab.button.click()
        self.wait(lambda: tab.job is None)
        return tab.sentences

    def test_tags_and_explains_a_sentence(self):
        [sentence] = self.tag("I remember all those things.")
        self.assertEqual([t.tag for t in sentence], ["PPSS", "VB", "ABN", "DTS", "NNS", "."])
        self.window.tag_tab.view.select(0)
        self.assertIn("subject pronoun", self.window.tag_tab.detail.text())

    def test_unknown_word_is_marked(self):
        [sentence] = self.tag("The blorptastic robot smiled.")
        self.assertEqual([t.text for t in sentence if not t.known], ["blorptastic"])
        self.assertIn("1 not seen", self.window.tag_tab.status.text())

    def test_steps_end_at_the_same_tags(self):
        text = 'She said, "I can\'t go!" The old man ran home.'
        for n, sentence in enumerate(self.tag(text)):
            tab = self.window.viterbi_tab
            tab.sentence.setCurrentIndex(n)
            self.assertEqual(tab.grid.shown, 1)
            for step in range(2, len(sentence) + 1):
                tab.next.click()
                self.assertEqual((tab.grid.shown, tab.grid.traced), (step, False))
            tab.next.click()
            self.assertTrue(tab.grid.traced)
            path = {tab.trellis.order[t]: tab.trellis.states[i]
                    for t, i in enumerate(tab.trellis.path)}
            self.assertEqual([path[t] for t in range(len(sentence))], [t.tag for t in sentence])
            for t in range(1, len(sentence)):  # the drawn links must follow the winning path
                self.assertEqual(tab.trellis.back[t, tab.trellis.path[t]], tab.trellis.path[t - 1])

    def test_next_word_chain(self):
        tab = self.window.next_tab
        tab.mode.setCurrentIndex(0)
        tab.input.setText("I")
        tab.read_input()
        words = [option.word for option in tab.chain.columns[-1][1]]
        self.assertTrue({"was", "am"} <= set(words))
        self.assertNotIn("are", words)
        tab.chain.choose((1, words.index("am")))
        self.assertEqual((tab.words, len(tab.chain.columns)), (["I", "am"], 3))
        tab.best.click()
        self.assertEqual(len(tab.words), 3)
        tab.chain.choose((1, words.index("was")))  # going back drops the later words
        self.assertEqual(tab.words, ["I", "was"])
        tab.mode.setCurrentIndex(2)
        self.assertIn("are", [option.word for option in tab.chain.columns[1][1]])
        tab.restart.click()
        self.assertEqual((tab.words, len(tab.chain.columns)), ([], 1))
        tab.input.setText("We zorblax <b>.")
        tab.read_input()
        self.assertFalse(tab.best.isEnabled())  # the sentence has ended
        tab.undo.click()
        self.assertTrue(tab.best.isEnabled())

    def test_next_word_from_news(self):
        tab = self.window.next_tab
        if tab.tagger.news_next_word is None:
            self.skipTest("the 2020 news model has not been built")
        tab.input.setText("The coronavirus")
        tab.read_input()
        tab.mode.setCurrentIndex(0)
        old = [option.word for option in tab.chain.columns[-1][1]]
        tab.mode.setCurrentIndex(1)
        new = [option.word for option in tab.chain.columns[-1][1]]
        self.assertIn("pandemic", new)
        self.assertNotIn("pandemic", old)

    def test_next_word_scores_are_viterbi_scores(self):
        predictor = self.window.tag_tab.tagger.next_word
        for words in (["i"], ["she", "can"]):
            for option in predictor.suggest(words, weight=0):
                table = predictor.model.viterbi_verbose(words + [option.word], predictor.states)[2]
                self.assertAlmostEqual(option.score, table[-1].max())

    def test_explore(self):
        tab = self.window.explore_tab
        tab.word.setText("run")
        self.assertEqual(tab.word_bars.rows[0][0], "VB")
        self.assertAlmostEqual(sum(r[1] for r in tab.word_bars.rows), 1)
        tab.tag.setCurrentIndex(tab.tag.findData("AT"))
        shares = [r[1] for r in tab.tag_bars.rows]
        self.assertEqual(shares, sorted(shares, reverse=True))
        self.assertEqual(tab.tag_bars.rows[0][0], "NN")

    def test_results_figures_exist(self):
        self.assertEqual([f.source.isNull() for f in self.window.results_tab.figures], [False] * 6)

    def test_export(self):
        sentences = self.tag('He said, "Hi, Zorblax."')
        with tempfile.TemporaryDirectory() as folder:
            export(Path(folder) / "out.csv", sentences)
            with open(Path(folder) / "out.csv", newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            export(Path(folder) / "out.txt", sentences)
            text = (Path(folder) / "out.txt").read_text()
        self.assertEqual([r["word"] for r in rows], [t.text for s in sentences for t in s])
        self.assertEqual({r["word"]: r["in_training"] for r in rows}["Zorblax"], "unknown")
        self.assertTrue(text.startswith("He/PPS said/VBD ,/,"))

    def test_window_responds_during_a_long_paste(self):
        gaps, clock = [], QElapsedTimer()
        clock.start()
        timer = QTimer(interval=10)
        timer.timeout.connect(lambda: gaps.append(clock.restart()))
        timer.start()
        sentences = self.tag("The jury said that no evidence of any irregularities took place. " * 1500)
        pause(50)
        timer.stop()
        self.assertEqual(len(sentences), 1500)
        self.assertLess(max(gaps), 1000, "the window froze for over a second")
        print(f"\nlongest pause with {sum(map(len, sentences)):,} words: {max(gaps)} ms")

    def test_empty_text(self):
        self.assertEqual(self.tag("   "), [])
        self.assertFalse(self.window.tag_tab.export_button.isEnabled())

    def test_every_tag_has_a_meaning(self):
        for tag in self.window.tag_tab.tagger.states:
            for part in split_tag(tag)[0].split("+"):
                self.assertNotEqual(_describe_simple(part), part, tag)
            self.assertTrue(describe(tag))

    def test_tokenizer(self):
        def words(text):
            return [[t.model for t in s] for s in tokenize(text)]
        self.assertEqual(words("Mr. Smith left the U.S. in 1961. He's back."),
                         [["Mr.", "Smith", "left", "the", "U.S.", "in", "1961", "."],
                          ["He's", "back", "."]])
        self.assertEqual(words("\u201cGo!\u201d she said."),
                         [["``", "Go", "!", "''"], ["she", "said", "."]])


if __name__ == "__main__":
    unittest.main()
