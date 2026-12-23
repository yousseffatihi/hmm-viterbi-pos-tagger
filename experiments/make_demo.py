"""Record figures/demo.gif from the real app. Run: python experiments/make_demo.py"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from gui.window import MainWindow

WIDTH = 900


def pause(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def main():
    app = QApplication([])
    app.setStyle("Fusion")
    MainWindow.is_dark = lambda self: False
    window = MainWindow()
    window.resize(1080, 700)
    window.show()
    while not window.next_tab.words:
        pause(20)
    frames, times = [], []

    def shoot(ms):
        pause(60)
        image = window.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
        frame = Image.frombytes("RGB", (image.width(), image.height()), bytes(image.constBits()),
                                "raw", "RGB", image.bytesPerLine())
        height = round(frame.height * WIDTH / frame.width)
        frames.append(frame.resize((WIDTH, height), Image.Resampling.LANCZOS))
        times.append(ms)

    tab = window.tag_tab
    tab.input.setPlainText("I can open the can.")
    tab.start()
    while tab.job is not None:
        pause(20)
    shoot(1400)
    tab.view.select(1)  # "can" as a verb
    shoot(1500)
    tab.view.select(4)  # "can" as a noun
    shoot(1800)

    steps = window.viterbi_tab
    window.tabs.setCurrentWidget(steps)
    steps.go(1)
    shoot(1100)
    while steps.step < steps.last:
        steps.go(steps.step + 1)
        shoot(650 if steps.step < steps.last else 2400)

    chain = window.next_tab
    window.tabs.setCurrentWidget(chain)
    chain.mode.setCurrentIndex(1 if chain.tagger.news_next_word else 0)
    chain.set_words(["The"])
    shoot(1300)
    for word in ("government", "has", "been"):
        options = [option.word for option in chain.chain.columns[-1][1]]
        if word in options:
            chain.chain.choose((len(chain.chain.columns) - 1, options.index(word)))
        else:
            chain.add_best()
        shoot(1200)
    times[-1] = 2600
    window.close()

    # One palette for all frames, drawn from every tab so no colour is lost
    strip = Image.new("RGB", (WIDTH, sum(f.height for f in frames)))
    for n, frame in enumerate(frames):
        strip.paste(frame, (0, n * frame.height))
    palette = strip.quantize(256, method=Image.Quantize.FASTOCTREE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path = ROOT / "figures" / "demo.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=True)
    print(f"wrote {path.name}: {len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
