"""Tab / right-click menu for adding nodes, with a search box like Houdini's Tab menu."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QLineEdit, QMenu, QWidget, QWidgetAction

from ...core.nodes.library import NODE_TYPES


class _SearchBox(QLineEdit):
    def __init__(self, menu: "AddNodeMenu") -> None:
        super().__init__()
        self.menu = menu

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.menu.trigger_first()
            return
        if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self.menu.setFocus()
            self.menu.keyPressEvent(event)
            return
        super().keyPressEvent(event)


CATEGORY_ORDER = ("Noise", "Math", "Terrain", "Generator", "Provinces", "Pre-process", "Wrangle", "Utility", "Output")


class AddNodeMenu(QMenu):
    """Search box on top, then one submenu per category. Typing in the search box swaps the
    submenus for a flat list of matching nodes (Enter adds the first one)."""
    node_chosen = pyqtSignal(str)  # type_id

    def __init__(self, parent: QWidget | None = None, allow=None) -> None:
        super().__init__(parent)
        self.search = _SearchBox(self)
        self.search.setPlaceholderText("Search nodes...")
        self.search.textChanged.connect(self._filter)
        search_action = QWidgetAction(self)
        search_action.setDefaultWidget(self.search)
        self.addAction(search_action)

        categories: dict[str, list] = {}
        for t in NODE_TYPES.values():
            if allow is not None and not allow(t):
                continue
            categories.setdefault(t.category, []).append(t)
        order = [c for c in CATEGORY_ORDER if c in categories] + sorted(c for c in categories if c not in CATEGORY_ORDER)

        # Browsing: a submenu per category.
        self.submenu_actions: list[QAction] = []
        for category in order:
            sub = QMenu(f"{category}  ({len(categories[category])})", self)
            for t in categories[category]:
                action = sub.addAction(t.label)
                action.triggered.connect(lambda _=False, tid=t.type_id: self.node_chosen.emit(tid))
            self.submenu_actions.append(self.addMenu(sub))

        # Searching: every node as a flat entry "Label  (Category)", hidden until you type.
        self.node_actions: list[QAction] = []
        for category in order:
            for t in categories[category]:
                action = QAction(f"{t.label}    ({category})", self)
                action.setData((t.type_id, t.label.lower(), category.lower()))
                action.triggered.connect(lambda _=False, tid=t.type_id: self.node_chosen.emit(tid))
                action.setVisible(False)
                self.addAction(action)
                self.node_actions.append(action)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.search.clear()
        self.search.setFocus()

    def _filter(self, text: str) -> None:
        text = text.strip().lower()
        for action in self.submenu_actions:
            action.setVisible(not text)
        for action in self.node_actions:
            _, label, category = action.data()
            action.setVisible(bool(text) and (text in label or text in category))

    def trigger_first(self) -> None:
        first = next((a for a in self.node_actions if a.isVisible()), None)
        if first is not None:
            self.close()
            first.trigger()
