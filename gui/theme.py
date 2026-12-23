"""Colours for light and dark mode, and the style sheet built from them."""
from pathlib import Path

from gui.core import GROUPS

CHEVRON = (Path(__file__).parent / "chevron.svg").as_posix()

LIGHT = dict(page="#f9f9f9", surface="#ffffff", ink="#191919", muted="#666666", grid="#e7e7e7",
             axis="#c2c2c2", accent="#2370cd", wash="#e3effd", on_accent="#ffffff")
DARK = dict(page="#0f0f0f", surface="#191919", ink="#efefef", muted="#a3a3a3", grid="#303030",
            axis="#555555", accent="#338ced", wash="#17304d", on_accent="#0b0b0b")
_LIGHT_GROUPS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
_DARK_GROUPS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"]


def colors(dark):
    c = dict(DARK if dark else LIGHT)
    hues = (_DARK_GROUPS if dark else _LIGHT_GROUPS) + [c["axis"]]
    c["groups"] = dict(zip(GROUPS, hues, strict=True))
    return c


def style_sheet(c):
    return f"""
    QWidget {{ background: {c['page']}; color: {c['ink']}; font-size: 14px; }}
    QLabel {{ background: transparent; }}
    QLabel#title {{ font-size: 20px; font-weight: 600; }}
    QLabel#hero {{ font-size: 48px; font-weight: 600; }}
    QLabel#heading {{ font-size: 16px; font-weight: 600; }}
    QLabel#muted {{ color: {c['muted']}; }}
    QLabel#figure {{ background: #ffffff; border-radius: 8px; }}
    QTabWidget::pane {{ border: none; border-top: 1px solid {c['grid']}; }}
    QTabBar::tab {{ background: transparent; color: {c['muted']}; padding: 10px 18px;
        border-bottom: 2px solid transparent; }}
    QTabBar::tab:selected {{ color: {c['ink']}; border-bottom-color: {c['accent']}; }}
    QTabBar::tab:focus {{ color: {c['accent']}; }}
    QPlainTextEdit, QLineEdit, QComboBox, QTableWidget, QScrollArea, QAbstractScrollArea#panel {{
        background: {c['surface']}; border: 1px solid {c['axis']}; border-radius: 6px; }}
    QPlainTextEdit, QLineEdit {{ padding: 6px; selection-background-color: {c['accent']};
        selection-color: {c['on_accent']}; }}
    QComboBox {{ padding: 6px 10px; }}
    QComboBox::drop-down {{ border: none; width: 28px; }}
    QComboBox::down-arrow {{ image: url("{CHEVRON}"); width: 12px; height: 12px; }}
    QComboBox QLineEdit {{ border: none; padding: 0; }}
    QScrollBar {{ background: transparent; border: none; }}
    QScrollBar:vertical {{ width: 12px; }}
    QScrollBar:horizontal {{ height: 12px; }}
    QScrollBar::handle {{ background: {c['axis']}; border-radius: 4px; margin: 2px; }}
    QScrollBar::handle:vertical {{ min-height: 32px; }}
    QScrollBar::handle:horizontal {{ min-width: 32px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
    QComboBox QAbstractItemView {{ background: {c['surface']};
        selection-background-color: {c['wash']}; selection-color: {c['ink']}; }}
    QPlainTextEdit:focus, QLineEdit:focus, QComboBox:focus, QAbstractScrollArea#panel:focus {{
        border-color: {c['accent']}; }}
    QPushButton {{ background: {c['surface']}; border: 1px solid {c['axis']};
        border-radius: 6px; padding: 7px 14px; }}
    QPushButton:hover, QPushButton:focus {{ border-color: {c['accent']}; }}
    QPushButton:disabled {{ color: {c['axis']}; border-color: {c['grid']}; }}
    QPushButton#primary {{ background: {c['accent']}; color: {c['on_accent']};
        border-color: {c['accent']}; font-weight: 600; }}
    QPushButton#primary:focus {{ border-color: {c['ink']}; }}
    QPushButton#primary:disabled {{ background: {c['grid']}; color: {c['muted']};
        border-color: {c['grid']}; }}
    QTableWidget {{ gridline-color: {c['grid']}; }}
    QHeaderView::section {{ background: {c['surface']}; color: {c['muted']}; border: none;
        border-bottom: 1px solid {c['axis']}; padding: 6px; }}
    QToolTip {{ background: {c['surface']}; color: {c['ink']}; border: 1px solid {c['axis']}; }}
    """
