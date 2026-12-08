"""Colours for sockets and node categories. Change them here to restyle the whole graph."""
from PyQt6.QtGui import QColor

from ...core.nodes.types import SocketType
from .. import theme

SOCKET_COLORS = {
    SocketType.FLOAT: QColor("#9a9b9d"),      # grey
    SocketType.VECTOR: QColor("#7173a8"),     # blue-violet
    SocketType.COLOR: QColor("#a8a364"),      # muted yellow
    SocketType.IDS: QColor("#bf5b5b"),        # red: Cell IDs only connect to Cell IDs
    SocketType.SELECTION: QColor("#5f9db8"),  # cyan: pre-process (Selection) links
}
# Node header colours: dark and greyed down so the thumbnails and wires stand out.
CATEGORY_COLORS = {
    "Pre-process": QColor("#34506a"),
    "Noise": QColor("#54465f"),
    "Provinces": QColor("#355755"),
    "Utility": QColor("#434f5b"),
    "Math": QColor("#4c5538"),
    "Output": QColor("#6a4635"),
    "Wrangle": QColor("#5f5036"),
}
NODE_BODY = QColor("#26272a")
NODE_BORDER = QColor("#0c0d0e")
NODE_SELECTED = QColor(theme.ACCENT_LINE).lighter(125)
TEXT = QColor(theme.TEXT)
TEXT_DIM = QColor(theme.TEXT_DIM)
ERROR = QColor(theme.ERROR)
GRID_BG = QColor("#151617")
GRID_MINOR = QColor("#1b1c1e")
GRID_MAJOR = QColor("#222326")
