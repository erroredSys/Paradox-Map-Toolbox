"""Nudge Fixer tab: checks for nudger-file problems HoI4 complains about (core.nudge.CHECKS),
plus the map validators, each with a Fix."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QSplitter, QTextBrowser, QVBoxLayout, QWidget,
)

from ..core.nudge import CHECKS, NudgeContext, report_title


class NudgeWorkspace(QWidget):
    added_changed = pyqtSignal()  # the lines fixes added changed (main window: unsaved edits)

    def __init__(self, context: Callable[[], NudgeContext | None], validators: list[tuple[str, str, Callable]],
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._validators = validators
        self.added: dict[str, list[str]] = {}
        self._report = None
        self._check = None

        self.list = QListWidget()
        for c in CHECKS:
            item = QListWidgetItem(c.title)
            item.setToolTip(c.description)
            item.setData(Qt.ItemDataRole.UserRole, ("check", c))
            self.list.addItem(item)
        for title, tip, fn in validators:
            item = QListWidgetItem(title)
            item.setToolTip(tip)
            item.setData(Qt.ItemDataRole.UserRole, ("validator", fn))
            self.list.addItem(item)
        self.list.currentItemChanged.connect(self._on_pick)

        self.desc = QLabel()
        self.desc.setWordWrap(True)
        self.desc.setObjectName("Dim")
        self.check_button = QPushButton("Check")
        self.check_button.setObjectName("Primary")
        self.check_button.clicked.connect(self.run_check)
        self.fix_button = QPushButton("Fix")
        self.fix_button.setEnabled(False)
        self.fix_button.clicked.connect(self.apply_fix)
        self.report = QTextBrowser()
        self.added_label = QLabel()
        self.added_label.setObjectName("Dim")
        self.clear_button = QPushButton("Undo all fixes")
        self.clear_button.setToolTip("Take back every fix made in this tab (nothing has been written yet).")
        self.clear_button.clicked.connect(self.clear_added)

        buttons = QHBoxLayout()
        buttons.addWidget(self.check_button)
        buttons.addWidget(self.fix_button)
        buttons.addStretch()
        footer = QHBoxLayout()
        footer.addWidget(self.added_label, 1)
        footer.addWidget(self.clear_button)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addWidget(self.desc)
        rl.addLayout(buttons)
        rl.addWidget(self.report, 1)
        rl.addLayout(footer)
        left = QWidget()
        ll = QVBoxLayout(left)
        title = QLabel("Checks")
        title.setObjectName("PanelTitle")
        ll.addWidget(title)
        ll.addWidget(self.list, 1)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 3)
        split.setSizes([280, 900])
        layout = QVBoxLayout(self)
        layout.addWidget(split)
        self.list.setCurrentRow(0)
        self._update_added()

    def _on_pick(self, item, _prev=None) -> None:
        self._report = None
        self.fix_button.setEnabled(False)
        self.fix_button.setText("Fix")
        self.report.setHtml("")
        if item is None:
            return
        kind, obj = item.data(Qt.ItemDataRole.UserRole)
        self.desc.setText(item.toolTip())
        self.check_button.setText("Check" if kind == "check" else "Open validator")
        self._check = (kind, obj)

    def run_check(self) -> None:
        if self._check is None:
            return
        kind, obj = self._check
        if kind == "validator":
            obj()
            return
        ctx = self._context()
        if ctx is None:
            self.report.setHtml("<p>Load a map first (File &gt; Open).</p>")
            return
        try:
            rep = obj.run(ctx)
        except Exception as exc:  # noqa: BLE001 - show it instead of closing the program
            self.report.setHtml(f"<p>The check failed: {type(exc).__name__}: {exc}</p>")
            return
        self._report = rep
        self.report.setHtml(report_title(obj, rep) + rep.html)
        self.fix_button.setEnabled(bool(rep.fix_text))
        self.fix_button.setText(rep.fix_text or "Fix")

    def apply_fix(self) -> None:
        rep = self._report
        if rep is None or not rep.add_lines:
            return
        for rel, lines in rep.add_lines.items():
            if rel.startswith("replace:"):
                self.added[rel] = list(lines)  # a whole new version of the file
            else:
                self.added.setdefault(rel, []).extend(lines)
        self._update_added()
        self.added_changed.emit()
        self.run_check()  # show what's left

    def clear_added(self) -> None:
        self.added = {}
        self._update_added()
        self.added_changed.emit()
        if self._check is not None and self._check[0] == "check":
            self.run_check()

    def set_added(self, added: dict[str, list[str]]) -> None:
        self.added = {k: list(v) for k, v in (added or {}).items()}
        self._update_added()
        self._report = None
        self.fix_button.setEnabled(False)
        self.report.setHtml("")

    def _update_added(self) -> None:
        lines = {k: v for k, v in self.added.items() if not k.startswith("replace:")}
        replaced = sorted(k[len("replace:"):] for k in self.added if k.startswith("replace:"))
        n = sum(len(v) for v in lines.values())
        parts = []
        if n:
            parts.append(f"{n} line(s) added to {', '.join(sorted(lines))}")
        if replaced:
            parts.append(f"{len(replaced)} file(s) changed ({', '.join(Path(r).name for r in replaced[:4])}"
                         f"{'...' if len(replaced) > 4 else ''})")
        self.added_label.setText("Fixes: " + "; ".join(parts) + ". Written when you export." if parts
                                 else "No fixes yet. Fixes are written when you export; your mod files are unchanged.")
        self.clear_button.setEnabled(bool(parts))
