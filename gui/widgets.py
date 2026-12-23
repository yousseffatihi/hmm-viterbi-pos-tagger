"""Custom-painted views: tagged text, the Viterbi grid, and horizontal bars."""
import bisect
import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QAbstractScrollArea, QToolTip, QWidget

from gui.core import describe, group, show_word


def font(size, bold=False):
    f = QFont()
    f.setPixelSize(size)
    f.setBold(bold)
    return f


class TokenView(QAbstractScrollArea):
    """Tagged words as wrapped chips. Paints only what is visible, so long texts stay fast."""

    selected = Signal(int, int)  # sentence, token
    CHIP, GAP, LINE, PAD = 48, 6, 58, 12

    def __init__(self, colors):
        super().__init__()
        self.setObjectName("panel")
        self.setAccessibleName("Tagged text. Use the left and right arrow keys to move between words.")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.viewport().setMouseTracking(True)
        self.colors = colors
        self.sentences, self.chips, self.tops, self.current = [], [], [], -1

    def set_sentences(self, sentences):
        self.sentences, self.current = sentences, -1
        self.verticalScrollBar().setValue(0)
        self.arrange()

    def set_colors(self, colors):
        self.colors = colors
        self.viewport().update()

    def arrange(self):
        """Work out every chip's rectangle; chips are (QRectF, sentence, token)."""
        word, tag = QFontMetricsF(font(15)), QFontMetricsF(font(11))
        width = max(self.viewport().width() - 2 * self.PAD, 100)
        self.chips, widths = [], {}
        y = self.PAD
        for s, sentence in enumerate(self.sentences):
            x = self.PAD
            for t, token in enumerate(sentence):
                key = (token.text, token.tag, token.known)
                if key not in widths:
                    label = token.tag + ("" if token.known else "  guess")
                    widths[key] = max(word.horizontalAdvance(token.text),
                                      tag.horizontalAdvance(label), 12) + 16
                w = min(widths[key], width)
                if x + w > self.PAD + width and x > self.PAD:
                    x, y = self.PAD, y + self.LINE
                self.chips.append((QRectF(x, y, w, self.CHIP), s, t))
                x += w + self.GAP
            y += self.LINE + 8
        self.tops = [c[0].top() for c in self.chips]
        bar = self.verticalScrollBar()
        bar.setPageStep(self.viewport().height())
        bar.setSingleStep(self.LINE // 2)
        bar.setRange(0, max(0, int(y + self.PAD - self.viewport().height())))
        self.viewport().update()

    def resizeEvent(self, event):
        self.arrange()

    def paintEvent(self, event):
        c, offset = self.colors, self.verticalScrollBar().value()
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(event.rect(), QColor(c["surface"]))
        if not self.chips:
            painter.setPen(QColor(c["muted"]))
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter,
                             "Tagged words will appear here.")
        first = bisect.bisect_left(self.tops, offset - self.LINE)
        for n in range(first, len(self.chips)):
            box, s, t = self.chips[n]
            if box.top() > offset + self.viewport().height():
                break
            box = box.translated(0, -offset)
            token = self.sentences[s][t]
            if n == self.current:
                painter.setPen(QPen(QColor(c["accent"]), 1.5))
                painter.setBrush(QColor(c["wash"]))
                painter.drawRoundedRect(box, 6, 6)
            elif not token.known:
                painter.setPen(QPen(QColor(c["muted"]), 1, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(box, 6, 6)
            painter.setFont(font(15))
            painter.setPen(QColor(c["ink"]))
            centre = Qt.AlignmentFlag.AlignCenter
            text = QFontMetricsF(font(15)).elidedText(
                token.text, Qt.TextElideMode.ElideRight, box.width() - 8)
            painter.drawText(QRectF(box.x(), box.y() + 3, box.width(), 21), centre, text)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(c["groups"][group(token.tag)]))
            painter.drawRoundedRect(QRectF(box.x() + 6, box.y() + 25, box.width() - 12, 3), 1.5, 1.5)
            painter.setFont(font(11))
            painter.setPen(QColor(c["muted"]))
            painter.drawText(QRectF(box.x(), box.y() + 30, box.width(), 15), centre,
                             token.tag + ("" if token.known else "  guess"))

    def chip_at(self, position):
        point = QPointF(position.x(), position.y() + self.verticalScrollBar().value())
        for n in range(bisect.bisect_left(self.tops, point.y() - self.LINE), len(self.chips)):
            if self.chips[n][0].top() > point.y():
                break
            if self.chips[n][0].contains(point):
                return n
        return -1

    def select(self, n):
        if 0 <= n < len(self.chips):
            self.current = n
            box, s, t = self.chips[n]
            bar = self.verticalScrollBar()
            if box.top() < bar.value():
                bar.setValue(int(box.top()) - self.PAD)
            elif box.bottom() > bar.value() + self.viewport().height():
                bar.setValue(int(box.bottom()) + self.PAD - self.viewport().height())
            self.viewport().update()
            self.selected.emit(s, t)

    def mousePressEvent(self, event):
        self.select(self.chip_at(event.position()))

    def mouseMoveEvent(self, event):
        n = self.chip_at(event.position())
        if n < 0:
            QToolTip.hideText()
            return
        token = self.sentences[self.chips[n][1]][self.chips[n][2]]
        note = "" if token.known else "\nNot seen in training, so this tag is a guess"
        QToolTip.showText(event.globalPosition().toPoint(),
                          f"{token.text}\n{token.tag}: {describe(token.tag)}{note}", self)

    def keyPressEvent(self, event):
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(event.key())
        if step is None:
            super().keyPressEvent(event)
        elif self.chips:
            self.select(max(0, min(self.current + step, len(self.chips) - 1)))


def odds(difference):
    """Describe a gap in log probability in plain words."""
    if difference < 1e-9:
        return "best so far"
    exponent = difference / math.log(10)
    if exponent < 1:
        return f"{math.exp(difference):.1f}× less likely"
    if exponent < 4:
        return f"{math.exp(difference):,.0f}× less likely"
    return f"10^{exponent:.0f}× less likely"


class GridView(QWidget):
    """Words as columns, candidate tags as rows, and lines for the best way into each tag."""

    selected = Signal(int, int)  # word, tag index
    COLUMN, CELL, TOP, ROW, HEIGHT = 172, 128, 56, 56, 44

    def __init__(self, colors):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Viterbi grid. Use the arrow keys to move between candidate tags.")
        self.colors, self.trellis, self.rows = colors, None, []
        self.shown, self.traced, self.current = 0, False, None

    def set_trellis(self, trellis):
        self.trellis, self.current = trellis, None
        self.rows = [trellis.candidates(t) for t in range(len(trellis.tokens))] if trellis else []
        self.setFixedSize(max(1, len(self.rows)) * self.COLUMN,
                          self.TOP + max(map(len, self.rows), default=1) * self.ROW + 8)
        self.show_steps(0, False)

    def show_steps(self, shown, traced):
        self.shown, self.traced = shown, traced
        if self.current and self.current[0] >= shown:
            self.current = None
        self.update()

    def set_colors(self, colors):
        self.colors = colors
        self.update()

    def cell(self, t, row):
        return QRectF(t * self.COLUMN + 16, self.TOP + row * self.ROW, self.CELL, self.HEIGHT)

    def paintEvent(self, event):
        c, painter = self.colors, QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(event.rect(), QColor(c["surface"]))
        if not self.trellis:
            return
        centre = Qt.AlignmentFlag.AlignCenter
        first = max(0, event.rect().left() // self.COLUMN - 1)
        last = min(len(self.rows), event.rect().right() // self.COLUMN + 2)
        path, back = self.trellis.path, self.trellis.back

        for t in range(first, last):  # words; those not reached yet are faded
            token = self.trellis.tokens[t]
            box = QRectF(t * self.COLUMN + 16, 8, self.CELL, 24)
            painter.setFont(font(15, bold=t < self.shown))
            painter.setPen(QColor(c["ink"] if t < self.shown else c["axis"]))
            painter.drawText(box, centre, painter.fontMetrics().elidedText(
                token.text, Qt.TextElideMode.ElideRight, self.CELL))
            if not token.known:
                painter.setFont(font(11))
                painter.setPen(QColor(c["muted"]))
                painter.drawText(box.translated(0, 20), centre, "not seen in training")

        def link(t, row, winner):
            previous = int(back[t, self.rows[t][row]])
            if previous in self.rows[t - 1]:
                a = self.cell(t - 1, self.rows[t - 1].index(previous))
                b = self.cell(t, row)
                painter.setPen(QPen(QColor(c["accent"] if winner else c["axis"]),
                                    3 if winner else 1.2))
                painter.drawLine(QPointF(a.right(), a.center().y()),
                                 QPointF(b.left(), b.center().y()))

        for winner in (False, True):  # winning lines go on top
            for t in range(max(1, first), min(last, self.shown)):
                for row, i in enumerate(self.rows[t]):
                    if (self.traced and i == path[t]) == winner:
                        link(t, row, winner)

        for t in range(first, min(last, self.shown)):
            best = self.trellis.scores[t].max()
            for row, i in enumerate(self.rows[t]):
                box, tag = self.cell(t, row), self.trellis.states[i]
                won = self.traced and i == path[t]
                chosen = self.current == (t, i)
                painter.setPen(QPen(QColor(c["accent"] if won or chosen else c["axis"]),
                                    2 if won else 1.5 if chosen else 1,
                                    Qt.PenStyle.DashLine if chosen and not won
                                    else Qt.PenStyle.SolidLine))
                painter.setBrush(QColor(c["wash"] if won else c["surface"]))
                painter.drawRoundedRect(box, 6, 6)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(c["groups"][group(tag)]))
                painter.drawRoundedRect(QRectF(box.x() + 6, box.y() + 8, 3, box.height() - 16), 1.5, 1.5)
                painter.setPen(QColor(c["ink"]))
                painter.setFont(font(14, bold=won))
                painter.drawText(QRectF(box.x(), box.y() + 4, box.width(), 19), centre, tag)
                painter.setPen(QColor(c["muted"]))
                painter.setFont(font(11))
                painter.drawText(QRectF(box.x() + 8, box.y() + 23, box.width() - 8, 16), centre,
                                 odds(float(best - self.trellis.scores[t, i])))

    def choose(self, t, i):
        self.current = (t, i)
        self.update()
        self.selected.emit(t, i)

    def mousePressEvent(self, event):
        t = int(event.position().x() // self.COLUMN)
        if 0 <= t < self.shown:
            for row, i in enumerate(self.rows[t]):
                if self.cell(t, row).contains(event.position()):
                    self.choose(t, i)

    def keyPressEvent(self, event):
        moves = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
                 Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if event.key() not in moves or not self.shown:
            super().keyPressEvent(event)
            return
        if self.current is None:
            self.choose(self.shown - 1, self.rows[self.shown - 1][0])
            return
        dt, dr = moves[event.key()]
        t = max(0, min(self.current[0] + dt, self.shown - 1))
        row = self.rows[self.current[0]].index(self.current[1]) + dr
        self.choose(t, self.rows[t][max(0, min(row, len(self.rows[t]) - 1))])


class BarList(QWidget):
    """Horizontal bars with a tag, its meaning and a value; one row per entry."""

    ROW = 46

    def __init__(self, colors, empty=""):
        super().__init__()
        self.colors, self.empty, self.rows = colors, empty, []
        self.setMinimumWidth(300)

    def set_rows(self, rows, empty=None):
        """rows: [(tag, share from 0 to 1, value text)]"""
        self.rows = rows
        if empty is not None:
            self.empty = empty
        self.setMinimumHeight(max(len(rows), 2) * self.ROW + 16)
        self.setAccessibleName("; ".join(f"{t}, {describe(t)}, {v}" for t, _, v in rows))
        self.update()

    def set_colors(self, colors):
        self.colors = colors
        self.update()

    def paintEvent(self, event):
        c, painter = self.colors, QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(event.rect(), QColor(c["surface"]))
        if not self.rows:
            painter.setPen(QColor(c["muted"]))
            painter.drawText(self.rect().adjusted(16, 16, -16, -16),
                             Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, self.empty)
        width = self.width() - 32
        for n, (tag, share, value) in enumerate(self.rows):
            y = 10 + n * self.ROW
            left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            painter.setPen(QColor(c["ink"]))
            painter.setFont(font(13, bold=True))
            tag_width = painter.fontMetrics().horizontalAdvance(tag) + 10
            painter.drawText(QRectF(16, y, tag_width, 18), left, tag)
            painter.setFont(font(13))
            value_width = painter.fontMetrics().horizontalAdvance(value) + 10
            painter.drawText(QRectF(16 + width - value_width, y, value_width, 18),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, value)
            painter.setPen(QColor(c["muted"]))
            room = width - tag_width - value_width
            painter.drawText(QRectF(16 + tag_width, y, room, 18), left,
                             painter.fontMetrics().elidedText(
                                 describe(tag), Qt.TextElideMode.ElideRight, int(room)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(c["grid"]))
            painter.drawRoundedRect(QRectF(16, y + 22, width, 8), 4, 4)
            painter.setBrush(QColor(c["accent"]))
            painter.drawRoundedRect(QRectF(16, y + 22, max(width * share, 4), 8), 4, 4)


class ChainView(QWidget):
    """The words chosen so far, one column each, with the suggestions that were on offer.

    The last column holds the suggestions for the next word. Clicking any word chooses it, and
    everything after it is worked out again.
    """

    picked = Signal(int, str)       # position, word
    pointed = Signal(int, object)   # position, Suggestion
    COLUMN, CELL, TOP, ROW, HEIGHT = 184, 140, 36, 47, 40

    def __init__(self, colors):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName("Next-word suggestions. Use the arrow keys to move and Enter to choose.")
        self.colors, self.columns, self.current = colors, [], None

    def set_columns(self, columns):
        """columns: [(chosen word or None, [Suggestion])]"""
        self.columns = columns
        last = len(columns) - 1
        self.current = (last, 0) if columns and columns[last][1] else None
        rows = max((len(options) + (self.chosen_row(n) == len(options))
                    for n, (_, options) in enumerate(columns)), default=1)
        self.setFixedSize(max(1, len(columns)) * self.COLUMN, self.TOP + rows * self.ROW + 8)
        self.update()

    def set_colors(self, colors):
        self.colors = colors
        self.update()

    def chosen_row(self, n):
        """Row of the chosen word; one past the end if it was typed and not suggested."""
        chosen, options = self.columns[n]
        if chosen is None:
            return None
        for row, option in enumerate(options):
            if option.word == chosen.lower():
                return row
        return len(options)

    def cell(self, n, row):
        return QRectF(n * self.COLUMN + 16, self.TOP + row * self.ROW, self.CELL, self.HEIGHT)

    def paintEvent(self, event):
        c, painter = self.colors, QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(event.rect(), QColor(c["surface"]))
        centre = Qt.AlignmentFlag.AlignCenter
        first = max(0, event.rect().left() // self.COLUMN - 1)
        last = min(len(self.columns), event.rect().right() // self.COLUMN + 2)
        for n in range(max(1, first), last):  # links from the chosen word to what may follow it
            start = self.cell(n - 1, self.chosen_row(n - 1))
            chosen = self.chosen_row(n)
            rows = [r for r in range(len(self.columns[n][1])) if r != chosen]
            for row in rows + ([chosen] if chosen is not None else []):
                end, won = self.cell(n, row), row == chosen
                painter.setPen(QPen(QColor(c["accent"] if won else c["axis"]), 3 if won else 1.2))
                painter.drawLine(QPointF(start.right(), start.center().y()),
                                 QPointF(end.left(), end.center().y()))
        for n in range(first, last):
            chosen, options = self.columns[n]
            picked = self.chosen_row(n)
            painter.setPen(QColor(c["muted"]))
            painter.setFont(font(12))
            painter.drawText(QRectF(n * self.COLUMN + 16, 8, self.CELL, 24), centre,
                             f"Word {n + 1}" if chosen else "Next word?")
            for row in range(len(options) + (picked == len(options))):
                option = options[row] if row < len(options) else None
                box, won, here = self.cell(n, row), row == picked, self.current == (n, row)
                painter.setPen(QPen(QColor(c["accent"] if won or here else c["axis"]),
                                    2 if won else 1.5 if here else 1))
                painter.setBrush(QColor(c["wash"] if won else c["surface"]))
                painter.drawRoundedRect(box, 6, 6)
                if option:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(c["groups"][group(option.tag)]))
                    painter.drawRoundedRect(QRectF(box.x() + 6, box.y() + 8, 3, box.height() - 16),
                                            1.5, 1.5)
                painter.setPen(QColor(c["ink"]))
                painter.setFont(font(15, bold=won))
                text = show_word(option) if option else chosen
                painter.drawText(QRectF(box.x() + 8, box.y() + 3, box.width() - 12, 20), centre,
                                 painter.fontMetrics().elidedText(
                                     text, Qt.TextElideMode.ElideRight, int(box.width() - 16)))
                painter.setPen(QColor(c["muted"]))
                painter.setFont(font(11))
                note = odds(options[0].score - option.score) if option else "your word"
                painter.drawText(QRectF(box.x() + 8, box.y() + 23, box.width() - 12, 15), centre,
                                 "best guess" if note == "best so far" else note)

    def find(self, position):
        n = int(position.x() // self.COLUMN)
        if 0 <= n < len(self.columns):
            for row in range(len(self.columns[n][1])):
                if self.cell(n, row).contains(position):
                    return n, row
        return None

    def point(self, spot):
        if spot and spot != self.current:
            self.current = spot
            self.pointed.emit(spot[0], self.columns[spot[0]][1][spot[1]])
            self.update()

    def choose(self, spot):
        if spot:
            n, row = spot
            self.picked.emit(n, show_word(self.columns[n][1][row]))

    def mouseMoveEvent(self, event):
        spot = self.find(event.position())
        self.setCursor(Qt.CursorShape.PointingHandCursor if spot else Qt.CursorShape.ArrowCursor)
        self.point(spot)

    def mousePressEvent(self, event):
        self.choose(self.find(event.position()))

    def keyPressEvent(self, event):
        moves = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
                 Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.choose(self.current)
        elif event.key() in moves and self.current:
            dn, dr = moves[event.key()]
            n = max(0, min(self.current[0] + dn, len(self.columns) - 1))
            if self.columns[n][1]:
                self.point((n, max(0, min(self.current[1] + dr, len(self.columns[n][1]) - 1))))
        else:
            super().keyPressEvent(event)
