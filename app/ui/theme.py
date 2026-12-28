"""Green tactical theme: palette, fonts and the application stylesheet."""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtGui import QColor, QFont, QFontDatabase

BG = QColor("#060d09")
PANEL = QColor("#0a1510")
GRID = QColor("#103022")
GRID_MAJOR = QColor("#17402d")
PRIMARY = QColor("#3dff8c")        # primary guidance
PRIMARY_DIM = QColor("#2bbf68")
MUTED = QColor("#2e7d55")          # contextual information
FAINT = QColor("#1b4a33")
TEXT = QColor("#b9f3cf")
TEXT_DIM = QColor("#6fae8a")
GHOST = QColor("#8dffc6")          # recommended (not real) geometry
AMBER = QColor("#ffb547")          # uncertainty / caution
RED = QColor("#ff4f4f")            # serious warnings only
SIM_BLUE = QColor("#59c2ff")       # simulation ground-truth marking

STATE_COLORS = {
    "READY": MUTED, "ENTRY": PRIMARY, "EXECUTION": PRIMARY, "ADAPTATION": AMBER,
    "RECOVERY": AMBER, "COMPLETE": PRIMARY_DIM, "UNCERTAIN": AMBER,
}
SEVERITY_COLORS = {"info": TEXT_DIM, "guidance": PRIMARY, "caution": AMBER, "warning": RED}


@lru_cache(maxsize=1)
def _mono_family() -> str:
    families = set(QFontDatabase.families())
    for name in ("Cascadia Mono", "Consolas", "Lucida Console", "Courier New"):
        if name in families:
            return name
    return QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()


@lru_cache(maxsize=64)
def _mono_cached(size: int, bold: bool) -> QFont:
    f = QFont(_mono_family(), size)
    f.setBold(bold)
    f.setStyleHint(QFont.StyleHint.Monospace)
    return f


def mono(size: int = 9, bold: bool = False) -> QFont:
    """Monospace font (cached: font lookup is far too slow to repeat inside paint events)."""
    return QFont(_mono_cached(size, bold))


def with_alpha(c: QColor, a: int) -> QColor:
    q = QColor(c)
    q.setAlpha(a)
    return q


STYLESHEET = f"""
* {{ color: {TEXT.name()}; font-family: "Cascadia Mono", "Consolas", monospace; font-size: 9pt; }}
QMainWindow, QDialog, QWidget#root {{ background: {BG.name()}; }}
QWidget {{ background: {BG.name()}; }}
QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {PANEL.name()}; padding: 4px 6px; border-bottom: 1px solid {FAINT.name()};
    color: {PRIMARY_DIM.name()}; text-transform: uppercase; }}
QGroupBox {{ border: 1px solid {FAINT.name()}; margin-top: 12px; padding: 6px 4px 4px 4px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {PRIMARY_DIM.name()}; }}
QPushButton, QToolButton {{ background: {PANEL.name()}; border: 1px solid {MUTED.name()}; padding: 4px 10px;
    color: {TEXT.name()}; }}
QPushButton:hover, QToolButton:hover {{ border-color: {PRIMARY.name()}; color: {PRIMARY.name()}; }}
QPushButton:checked, QToolButton:checked {{ background: #12301f; border-color: {PRIMARY.name()}; color: {PRIMARY.name()}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {FAINT.name()}; border-color: {FAINT.name()}; }}
QPushButton#danger:checked {{ border-color: {RED.name()}; color: {RED.name()}; background: #2a0d0d; }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background: {PANEL.name()}; border: 1px solid {FAINT.name()};
    padding: 2px 4px; selection-background-color: #1d5a3a; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border-color: {MUTED.name()}; }}
QComboBox QAbstractItemView {{ background: {PANEL.name()}; border: 1px solid {MUTED.name()};
    selection-background-color: #1d5a3a; }}
QTabWidget::pane {{ border: 1px solid {FAINT.name()}; top: -1px; }}
QTabBar::tab {{ background: {PANEL.name()}; border: 1px solid {FAINT.name()}; padding: 5px 14px; margin-right: 2px;
    color: {TEXT_DIM.name()}; }}
QTabBar::tab:selected {{ color: {PRIMARY.name()}; border-bottom-color: {PRIMARY.name()}; }}
QTableWidget, QTreeWidget, QListWidget, QTextEdit, QPlainTextEdit {{ background: {PANEL.name()};
    border: 1px solid {FAINT.name()}; gridline-color: {FAINT.name()}; selection-background-color: #1d5a3a; }}
QHeaderView::section {{ background: {BG.name()}; color: {PRIMARY_DIM.name()}; border: none;
    border-bottom: 1px solid {FAINT.name()}; padding: 3px; }}
QStatusBar {{ background: {PANEL.name()}; border-top: 1px solid {FAINT.name()}; }}
QStatusBar QLabel {{ padding: 0 8px; background: transparent; }}
QToolBar {{ background: {PANEL.name()}; border-bottom: 1px solid {FAINT.name()}; spacing: 4px; padding: 2px; }}
QCheckBox::indicator {{ width: 12px; height: 12px; border: 1px solid {MUTED.name()}; background: {PANEL.name()}; }}
QCheckBox::indicator:checked {{ background: {PRIMARY_DIM.name()}; }}
QScrollBar:vertical {{ background: {BG.name()}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {FAINT.name()}; min-height: 20px; }}
QScrollBar:horizontal {{ background: {BG.name()}; height: 10px; }}
QScrollBar::handle:horizontal {{ background: {FAINT.name()}; min-width: 20px; }}
QSplitter::handle {{ background: {FAINT.name()}; }}
QLabel#title {{ color: {PRIMARY.name()}; font-size: 11pt; font-weight: bold; }}
QLabel#dim {{ color: {TEXT_DIM.name()}; }}
QLabel#amber {{ color: {AMBER.name()}; }}
QMenu {{ background: {PANEL.name()}; border: 1px solid {MUTED.name()}; }}
QMenu::item:selected {{ background: #1d5a3a; }}
QToolTip {{ background: {PANEL.name()}; color: {TEXT.name()}; border: 1px solid {MUTED.name()}; }}
"""
