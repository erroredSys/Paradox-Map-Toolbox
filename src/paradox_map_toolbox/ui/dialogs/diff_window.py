"""Floating window that shows what an export would change: the changed files on the left, the
selected file on the right as an inline or side-by-side diff against the mod/game original."""
from __future__ import annotations

import difflib
import html
from dataclasses import dataclass
from typing import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QButtonGroup, QCheckBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
    QSplitter, QTextEdit, QVBoxLayout, QWidget,
)
from .. import theme

ADD_BG, DEL_BG, BLANK_BG = theme.DIFF_ADD_BG, theme.DIFF_DEL_BG, theme.DIFF_BLANK_BG
ADD_FG, DEL_FG, NUM_FG, TEXT_FG = theme.DIFF_ADD_FG, theme.DIFF_DEL_FG, theme.TEXT_OFF, theme.TEXT


@dataclass
class FileDiff:
    rel: str           # path relative to the mod root, e.g. history/states/1-Berlin.txt
    old: str | None    # original text (mod first, then game); None for a new file
    new: str | None    # exported text; None for a binary file (provinces.bmp)
    source: str        # "mod", "game" or "new"
    old_normalized: str | None = None  # the original re-written by the same writer (script files)

    @property
    def is_history(self) -> bool:
        return self.rel.startswith("history/")


ADD_WORD, DEL_WORD = theme.DIFF_ADD_WORD, theme.DIFF_DEL_WORD


def _intraline(a: str, b: str) -> tuple[str, str]:
    """HTML for a changed line pair with the words that differ highlighted (e.g. the
    province IDs that left or joined a long provinces = { ... } line)."""
    import re
    ta, tb = re.findall(r"\s+|[^\s]+", a), re.findall(r"\s+|[^\s]+", b)
    ha, hb = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        sa, sb = html.escape("".join(ta[i1:i2])), html.escape("".join(tb[j1:j2]))
        if tag == "equal":
            ha.append(sa)
            hb.append(sb)
        else:
            if sa:
                ha.append(f"<span style='background:{DEL_WORD}'>{sa}</span>")
            if sb:
                hb.append(f"<span style='background:{ADD_WORD}'>{sb}</span>")
    return "".join(ha), "".join(hb)


def _line(num_old, num_new, text: str, bg: str | None, fg: str, mark: str, anchor: str = "", raw: str | None = None) -> str:
    style = f"background:{bg};" if bg else ""
    nums = "" if num_old is None and num_new is None else (
        f"<span style='color:{NUM_FG}'>{'' if num_old is None else num_old:>5} {'' if num_new is None else num_new:>5} </span>"
    )
    a = f"<a name='{anchor}'></a>" if anchor else ""
    body = raw if raw is not None else html.escape(text)
    return f"<div style='{style}color:{fg};white-space:pre'>{a}{nums}{mark} {body or ' '}</div>"


def _side_line(num, text: str | None, bg: str | None, fg: str, anchor: str = "", raw: str | None = None) -> str:
    a = f"<a name='{anchor}'></a>" if anchor else ""
    if text is None:  # filler so both sides stay aligned
        return f"<div style='background:{BLANK_BG};white-space:pre'>{a} </div>"
    style = f"background:{bg};" if bg else ""
    return (f"<div style='{style}color:{fg};white-space:pre'>{a}<span style='color:{NUM_FG}'>{num:>5} </span>"
            f"{(raw if raw is not None else html.escape(text)) or ' '}</div>")


def inline_html(old: list[str], new: list[str]) -> str:
    rows, first = [], True
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                rows.append(_line(i1 + k + 1, j1 + k + 1, old[i1 + k], None, TEXT_FG, " "))
            continue
        anchor = "first" if first else ""
        first = False
        pairs = tag == "replace" and i2 - i1 == j2 - j1
        marked = [_intraline(old[i1 + k], new[j1 + k]) for k in range(i2 - i1)] if pairs else None
        for k in range(i1, i2):
            rows.append(_line(k + 1, None, old[k], DEL_BG, DEL_FG, "-", anchor, marked[k - i1][0] if pairs else None))
            anchor = ""
        for k in range(j1, j2):
            rows.append(_line(None, k + 1, new[k], ADD_BG, ADD_FG, "+", anchor, marked[k - j1][1] if pairs else None))
            anchor = ""
    return "".join(rows)


def side_by_side_html(old: list[str], new: list[str]) -> tuple[str, str]:
    left, right, first = [], [], True
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                left.append(_side_line(i1 + k + 1, old[i1 + k], None, TEXT_FG))
                right.append(_side_line(j1 + k + 1, new[j1 + k], None, TEXT_FG))
            continue
        anchor = "first" if first else ""
        first = False
        for k in range(max(i2 - i1, j2 - j1)):
            a = old[i1 + k] if i1 + k < i2 else None
            b = new[j1 + k] if j1 + k < j2 else None
            ra = rb = None
            if a is not None and b is not None:
                ra, rb = _intraline(a, b)
            left.append(_side_line(i1 + k + 1, a, DEL_BG, DEL_FG, anchor, ra))
            right.append(_side_line(j1 + k + 1, b, ADD_BG, ADD_FG, anchor, rb))
            anchor = ""
    return "".join(left), "".join(right)


def _viewer() -> QTextEdit:
    view = QTextEdit()
    view.setReadOnly(True)
    view.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
    view.setFont(theme.mono_font())
    view.document().setDefaultStyleSheet("div { margin: 0; }")
    return view


class DiffWindow(QWidget):
    """Non-modal tool window. `collect()` returns the current list of FileDiffs (it runs a dry
    export, so Refresh picks up edits made since the window was opened)."""

    def __init__(self, collect: Callable[[], list[FileDiff]], parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle("Changed files (export preview)")
        self.resize(1200, 720)
        self.collect = collect
        self.diffs: list[FileDiff] = []

        self.only_history = QCheckBox("History files only")
        self.only_history.setChecked(True)
        self.only_history.setToolTip("Untick to also see changed map files (definition.csv, strategic regions, ...).")
        self.only_history.toggled.connect(self._fill_list)
        self.ignore_format = QCheckBox("Ignore formatting")
        self.ignore_format.setChecked(True)
        self.ignore_format.setToolTip(
            "Export re-writes a whole script file in one layout (tabs, one value per line, no comments).\n"
            "On: the original is laid out the same way first, so only real changes show.\n"
            "Off: compare with the file exactly as it is (layout and lost comments show up too).")
        self.ignore_format.toggled.connect(lambda _: self._show_current())
        self.inline_btn = QPushButton("Inline")
        self.side_btn = QPushButton("Side by side")
        self.mode = QButtonGroup(self)
        for i, b in enumerate((self.inline_btn, self.side_btn)):
            b.setCheckable(True)
            b.setObjectName("ModeButton")
            self.mode.addButton(b, i)
        self.inline_btn.setChecked(True)
        self.mode.idClicked.connect(lambda _: self._show_current())
        refresh = QPushButton("Refresh")
        refresh.setToolTip("Re-run the export preview (after more map edits).")
        refresh.clicked.connect(self.refresh)
        self.summary = QLabel()
        self.summary.setObjectName("Dim")

        top = QHBoxLayout()
        top.addWidget(self.only_history)
        top.addWidget(self.ignore_format)
        top.addSpacing(16)
        top.addWidget(self.inline_btn)
        top.addWidget(self.side_btn)
        top.addSpacing(16)
        top.addWidget(refresh)
        top.addStretch()
        top.addWidget(self.summary)

        self.files = QListWidget()
        self.files.currentRowChanged.connect(lambda _: self._show_current())
        self.inline_view = _viewer()
        self.left_view, self.right_view = _viewer(), _viewer()
        self.left_title, self.right_title = QLabel("Original"), QLabel("After export")
        for title in (self.left_title, self.right_title):
            title.setObjectName("Dim")
        # Scroll both sides together.
        lb, rb = self.left_view.verticalScrollBar(), self.right_view.verticalScrollBar()
        lb.valueChanged.connect(rb.setValue)
        rb.valueChanged.connect(lb.setValue)
        lh, rh = self.left_view.horizontalScrollBar(), self.right_view.horizontalScrollBar()
        lh.valueChanged.connect(rh.setValue)
        rh.valueChanged.connect(lh.setValue)

        self.side_host = QWidget()
        side = QHBoxLayout(self.side_host)
        side.setContentsMargins(0, 0, 0, 0)
        for title, view in ((self.left_title, self.left_view), (self.right_title, self.right_view)):
            col = QVBoxLayout()
            col.addWidget(title)
            col.addWidget(view, 1)
            side.addLayout(col, 1)
        self.message = QLabel()
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setWordWrap(True)
        self.message.setObjectName("Dim")

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.file_title = QLabel()
        rl.addWidget(self.file_title)
        rl.addWidget(self.inline_view, 1)
        rl.addWidget(self.side_host, 1)
        rl.addWidget(self.message, 1)

        split = QSplitter()
        split.addWidget(self.files)
        split.addWidget(right)
        split.setSizes([300, 900])

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(split, 1)
        QShortcut(QKeySequence("F5"), self, activated=self.refresh)

    def refresh(self) -> None:
        current = self.files.currentItem().data(Qt.ItemDataRole.UserRole) if self.files.currentItem() else None
        self.diffs = sorted(self.collect(), key=lambda d: (not d.is_history, d.rel.lower()))
        self._fill_list(keep=current)

    def _fill_list(self, *_, keep: str | None = None) -> None:
        shown = [d for d in self.diffs if d.is_history or not self.only_history.isChecked()]
        self.files.blockSignals(True)
        self.files.clear()
        for d in shown:
            tag = "new" if d.old is None else ("binary" if d.new is None else d.source)
            item = QListWidgetItem(f"{d.rel}   [{tag}]")
            item.setData(Qt.ItemDataRole.UserRole, d.rel)
            item.setToolTip({"new": "New file (doesn't exist in the mod or game).",
                             "binary": "Binary file: no text diff.",
                             "mod": "Compared with the mod's copy.",
                             "game": "Compared with the game's copy (the mod doesn't override it)."}[tag])
            self.files.addItem(item)
        self.files.blockSignals(False)
        n_hist = sum(d.is_history for d in self.diffs)
        self.summary.setText(f"{len(self.diffs)} changed file(s), {n_hist} in history/")
        rels = [d.rel for d in shown]
        self.files.setCurrentRow(rels.index(keep) if keep in rels else (0 if rels else -1))
        self._show_current()

    def _show_current(self) -> None:
        item = self.files.currentItem()
        d = next((x for x in self.diffs if item is not None and x.rel == item.data(Qt.ItemDataRole.UserRole)), None)
        inline = self.mode.checkedId() == 0
        if d is None or d.new is None:
            self.message.setText("No edits that change any files yet." if not self.diffs else
                                 "No history files changed: untick 'History files only' to see the others."
                                 if d is None else "provinces.bmp is an image, so there's no text diff.")
            self.file_title.setText(d.rel if d is not None else "")
            self.inline_view.hide()
            self.side_host.hide()
            self.message.show()
            return
        self.message.hide()
        normalized = self.ignore_format.isChecked() and d.old_normalized is not None
        old = ((d.old_normalized if normalized else d.old) or "").splitlines()
        new = d.new.splitlines()
        added = removed = 0
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if tag != "equal":
                removed += i2 - i1
                added += j2 - j1
        origin = "new file" if d.old is None else f"vs the {d.source}'s copy" + (", formatting ignored" if normalized else "")
        self.file_title.setText(f"<b>{html.escape(d.rel)}</b> ({origin}): "
                                f"<span style='color:{ADD_FG}'>+{added}</span> "
                                f"<span style='color:{DEL_FG}'>-{removed}</span>")
        self.inline_view.setVisible(inline)
        self.side_host.setVisible(not inline)
        if inline:
            self.inline_view.setHtml(inline_html(old, new))
            self.inline_view.scrollToAnchor("first")
        else:
            left, right = side_by_side_html(old, new)
            self.left_title.setText("Original" if d.old is not None else "Original (none: new file)")
            self.left_view.setHtml(left)
            self.right_view.setHtml(right)
            self.left_view.scrollToAnchor("first")
