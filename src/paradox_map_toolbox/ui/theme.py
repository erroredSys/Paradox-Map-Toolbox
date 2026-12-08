"""The app's look: one dark, low-saturation palette and the operating system's own fonts.

Every colour the UI uses is defined here, so the whole program can be restyled from this file.
The node graph's own colours (sockets, node categories) live in nodegraph/style.py.
"""
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PyQt6.QtWidgets import QApplication

# Greys, darkest to lightest. The window behind the panels is the darkest, so the panels read
# as separate blocks; input fields are darker than the panel they sit on.
WINDOW = "#111213"      # behind the panels, splitters, status bar
INPUT = "#0c0d0e"       # text fields, spin boxes, lists, console
PANEL = "#1b1c1e"       # panel background
HEADER = "#222326"      # tab bars, menus, overlays on top of a panel
BUTTON = "#2b2c2f"
BUTTON_HOVER = "#35373b"
BUTTON_PRESSED = "#1f2022"
BORDER = "#303235"      # outlines of fields and buttons
BORDER_DARK = "#08090a" # lines between panels

TEXT = "#c6c8cb"
TEXT_DIM = "#8b8e93"
TEXT_OFF = "#5a5d62"    # disabled

# Accent: a dark, greyish steel blue. ACCENT fills things (primary buttons, checked modes,
# selection); ACCENT_LINE is the lighter version for thin lines and outlines that must show up.
ACCENT = "#344a60"
ACCENT_HOVER = "#3d566f"
ACCENT_PRESSED = "#2c3f52"
ACCENT_LINE = "#6d88a3"
HIGHLIGHT = "#7eaad0"   # selected line on the map, selected ramp stop: must stand out against any colour

# Messages
OK = "#7aa383"
WARN = "#b09a6e"
ERROR = "#c47272"

# Diff window
DIFF_ADD_BG, DIFF_DEL_BG, DIFF_BLANK_BG = "#1d2c22", "#33201f", "#151617"
DIFF_ADD_FG, DIFF_DEL_FG = "#a9c9b0", "#d2aaa8"
DIFF_ADD_WORD, DIFF_DEL_WORD = "#2e4d37", "#5c3331"

# Fixed-width fonts that ship with Windows, macOS and Linux, in that order; Qt picks the first
# one that is installed.
MONO_FAMILIES = ["Consolas", "Menlo", "DejaVu Sans Mono", "Liberation Mono", "Courier New"]

_base_pt = 9.0  # replaced by the system font's size in apply_theme


def pt(factor: float = 1.0) -> str:
    """A font size relative to the system's UI font, for style sheets: pt(1.2) -> '10.8pt'."""
    return f"{_base_pt * factor:.1f}pt"


def mono_font(factor: float = 1.0) -> QFont:
    font = QFont()
    font.setFamilies(MONO_FAMILIES)
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSizeF(_base_pt * factor)
    return font


def rgba(color: str, alpha: int) -> str:
    c = QColor(color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {alpha})"


def _mono_css() -> str:
    return ", ".join(f'"{f}"' for f in MONO_FAMILIES) + ", monospace"


def stylesheet() -> str:
    return f"""
* {{ outline: none; }}
QWidget {{ color: {TEXT}; }}
QMainWindow, QDialog {{ background: {WINDOW}; }}
QToolTip {{ background: {HEADER}; color: {TEXT}; border: 1px solid {BORDER}; padding: 3px; }}

QTabWidget::pane {{ background: {WINDOW}; border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{
    background: {HEADER}; color: {TEXT_DIM};
    padding: 5px 16px; border: 1px solid {BORDER_DARK}; border-bottom: none; margin-right: 1px;
}}
QTabBar::tab:hover {{ color: {TEXT}; background: {BUTTON}; }}
QTabBar::tab:selected {{ background: {PANEL}; color: {TEXT}; border-top: 2px solid {ACCENT_LINE}; }}
QTabBar::tab:disabled {{ color: {TEXT_OFF}; }}

QFrame#Panel {{ background: {PANEL}; border: 1px solid {BORDER_DARK}; border-radius: 2px; }}
QLabel#PanelTitle {{ font-size: {pt(1.3)}; font-weight: 600; }}
QLabel#Dim {{ color: {TEXT_DIM}; }}
QLabel#SectionTitle {{ font-weight: 600; color: {TEXT_DIM}; padding-top: 3px; }}

QPushButton, QToolButton {{
    background: {BUTTON}; border: 1px solid {BORDER_DARK}; border-radius: 2px; padding: 5px 12px;
}}
QPushButton:hover, QToolButton:hover {{ background: {BUTTON_HOVER}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {BUTTON_PRESSED}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {TEXT_OFF}; background: {HEADER}; }}
QPushButton:checked {{ background: {ACCENT}; }}
QPushButton#Primary {{
    background: {ACCENT}; color: #e2e5e8; font-weight: 600; font-size: {pt(1.1)};
    border: 1px solid {BORDER_DARK}; padding: 8px 14px;
}}
QPushButton#Primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#Primary:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton#Primary:disabled {{ background: {HEADER}; color: {TEXT_OFF}; }}
QPushButton#ModeButton {{ border-radius: 0; padding: 4px 14px; }}
QPushButton#ModeButton:checked {{ background: {ACCENT}; color: #e2e5e8; font-weight: 600; }}
QPushButton#ModeButton:disabled {{ color: {TEXT_OFF}; }}

QLineEdit, QComboBox, QPlainTextEdit, QTextEdit, QListView, QListWidget, QTreeView, QTableView {{
    background: {INPUT}; border: 1px solid {BORDER}; border-radius: 2px;
    selection-background-color: {ACCENT}; selection-color: {TEXT};
}}
QLineEdit {{ padding: 2px 4px; }}
QLineEdit:focus, QComboBox:focus {{ border-color: {ACCENT_LINE}; }}
QSpinBox, QDoubleSpinBox {{ selection-background-color: {ACCENT}; selection-color: {TEXT}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLabel:disabled,
QCheckBox:disabled, QRadioButton:disabled {{ color: {TEXT_OFF}; }}
QComboBox {{ padding: 3px 8px; min-width: 160px; }}
QComboBox:hover {{ background: {PANEL}; }}
QComboBox QAbstractItemView {{
    background: {HEADER}; border: 1px solid {BORDER_DARK};
    selection-background-color: {ACCENT}; selection-color: {TEXT};
}}

QSlider::groove:horizontal {{ height: 4px; background: {INPUT}; border: 1px solid {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT_LINE}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {TEXT_DIM}; width: 10px; margin: -5px 0; border-radius: 2px; border: 1px solid {BORDER_DARK};
}}
QSlider::handle:horizontal:hover {{ background: {TEXT}; }}
QSlider::handle:horizontal:disabled {{ background: {BORDER}; }}
QSlider::sub-page:horizontal:disabled {{ background: {BORDER}; }}

QTabWidget#PropsTabs::pane {{ border: none; }}
QPlainTextEdit {{ font-family: {_mono_css()}; }}
QPlainTextEdit, QTextEdit {{ background: {INPUT}; border: none; }}
QGraphicsView {{ background: {PANEL}; border: none; }}
QScrollArea {{ background: transparent; border: none; }}

QSplitter::handle {{ background: {WINDOW}; }}
QSplitter::handle:horizontal {{ width: 6px; }}
QSplitter::handle:vertical {{ height: 6px; }}
QScrollBar:vertical {{ background: {PANEL}; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: {PANEL}; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {BUTTON_HOVER}; border-radius: 2px; margin: 2px; }}
QScrollBar::handle:hover {{ background: {TEXT_OFF}; }}
QScrollBar::handle:vertical {{ min-height: 24px; }}
QScrollBar::handle:horizontal {{ min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

QStatusBar {{ background: {WINDOW}; color: {TEXT_DIM}; border-top: 1px solid {BORDER_DARK}; }}
QStatusBar::item {{ border: none; }}
QMenuBar {{ background: {WINDOW}; border-bottom: 1px solid {BORDER_DARK}; }}
QMenuBar::item {{ padding: 4px 9px; background: transparent; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {ACCENT}; }}
QMenu {{ background: {HEADER}; border: 1px solid {BORDER_DARK}; padding: 2px; }}
QMenu::item {{ padding: 4px 22px 4px 18px; }}
QMenu::item:disabled {{ color: {TEXT_OFF}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 3px 6px; }}
QProgressBar {{
    background: {INPUT}; border: 1px solid {BORDER}; border-radius: 2px; text-align: center; color: {TEXT};
}}
QProgressBar::chunk {{ background: {ACCENT}; }}
"""


def apply_theme(app: QApplication) -> None:
    global _base_pt
    app.setStyle("Fusion")
    # The operating system's own UI font (Segoe UI on Windows, San Francisco on macOS, the
    # desktop's font on Linux) at its usual size.
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    if font.pointSizeF() > 0:
        _base_pt = font.pointSizeF()
    else:
        font.setPointSizeF(_base_pt)
    app.setFont(font)

    pal = QPalette()
    roles = QPalette.ColorRole
    for role, colour in (
        (roles.Window, PANEL), (roles.WindowText, TEXT), (roles.Base, INPUT), (roles.AlternateBase, PANEL),
        (roles.Text, TEXT), (roles.PlaceholderText, TEXT_OFF), (roles.Button, BUTTON), (roles.ButtonText, TEXT),
        (roles.BrightText, "#ffffff"), (roles.ToolTipBase, HEADER), (roles.ToolTipText, TEXT),
        (roles.Highlight, ACCENT), (roles.HighlightedText, TEXT), (roles.Link, ACCENT_LINE),
        (roles.Light, BUTTON_HOVER), (roles.Midlight, BUTTON), (roles.Mid, BORDER),
        (roles.Dark, BORDER_DARK), (roles.Shadow, "#000000"),
    ):
        pal.setColor(role, QColor(colour))
    disabled = QPalette.ColorGroup.Disabled
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        pal.setColor(disabled, role, QColor(TEXT_OFF))
    app.setPalette(pal)
    app.setStyleSheet(stylesheet())
