"""Console for log output and HoI4 map validation warnings/errors."""
from datetime import datetime
from html import escape

from PyQt6.QtWidgets import QFrame, QPlainTextEdit, QVBoxLayout, QWidget
from .. import theme

_LEVEL_COLORS = {"INFO": theme.TEXT_DIM, "WARN": theme.WARN, "ERROR": theme.ERROR}


class ConsolePanel(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Panel")
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(5000)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.output)

    def log(self, message: str, level: str = "INFO") -> None:
        stamp = datetime.now().strftime("%H:%M - %d/%m/%Y")
        color = _LEVEL_COLORS.get(level, _LEVEL_COLORS["INFO"])
        self.output.appendHtml(
            f'<span style="color:{theme.TEXT_OFF}">{stamp}</span> '
            f'<span style="color:{color}">[{level}]</span> {escape(message)}'
        )

    def info(self, message: str) -> None:
        self.log(message, "INFO")

    def warn(self, message: str) -> None:
        self.log(message, "WARN")

    def error(self, message: str) -> None:
        self.log(message, "ERROR")
