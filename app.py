"""Desktop app for the HMM + Viterbi tagger. Run: python app.py"""
import sys

from PySide6.QtWidgets import QApplication

from gui.window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Viterbi Tagger")
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
