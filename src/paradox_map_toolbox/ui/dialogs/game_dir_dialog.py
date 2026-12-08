"""Asks for the Hearts of Iron IV install folder and checks it before accepting.

Continue stays greyed out until the folder is a valid install, or the user ticks
"Continue without game install" (the Generate tab works fine without one)."""
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout,
    QWidget,
)

from ...core.game_install import EXPECTED_DIRS, check_game_dir, guess_game_dir
from .. import theme


class GameDirDialog(QDialog):
    def __init__(self, current: str = "", first_run: bool = False, parent: QWidget | None = None,
                 skip: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("Hearts of Iron IV folder")
        self.setMinimumWidth(560)

        intro = QLabel(
            ("Welcome! " if first_run else "")
            + "Select your Hearts of Iron IV install folder. Files your mod doesn't include "
            "(states, country colours, map files) are read from here, like the game does."
        )
        intro.setWordWrap(True)

        self.path_edit = QLineEdit(current or guess_game_dir())
        self.path_edit.setPlaceholderText(r"e.g. C:\Program Files (x86)\Steam\steamapps\common\Hearts of Iron IV")
        self.browse = QPushButton("Browse...")
        self.browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path_edit)
        row.addWidget(self.browse)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.expected = QLabel("Expected folders: " + ", ".join(EXPECTED_DIRS))
        self.expected.setObjectName("Dim")

        self.skip_check = QCheckBox("Continue without game install (might break things)")
        self.skip_check.setToolTip(
            "Use the toolbox without Hearts of Iron IV installed.\n"
            "The Generate tab works fully. In the Edit tab, mods that rely on the game's own files\n"
            "(states, country colours, map files they don't include) will load with missing data.\n"
            "You can set the folder later under Settings > Hearts of Iron IV folder."
        )
        self.skip_check.setChecked(skip)
        self.skip_check.toggled.connect(self._update_status)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok_button = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok_button.setText("Continue")
        self.buttons.accepted.connect(self._try_accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(row)
        layout.addWidget(self.status)
        layout.addWidget(self.expected)
        layout.addSpacing(6)
        layout.addWidget(self.skip_check)
        layout.addWidget(self.buttons)

        self.path_edit.textChanged.connect(self._update_status)
        self._update_status()

    def path(self) -> str:
        return self.path_edit.text().strip()

    def skipped(self) -> bool:
        """True when the user chose to continue without a game install."""
        return self.skip_check.isChecked()

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Hearts of Iron IV folder", self.path())
        if folder:
            self.path_edit.setText(folder)

    def _update_status(self) -> None:
        skipping = self.skipped()
        for w in (self.path_edit, self.browse, self.expected):
            w.setEnabled(not skipping)
        valid = bool(self.path()) and check_game_dir(self.path()).ok
        self.ok_button.setEnabled(skipping or valid)
        if skipping:
            self.status.setText(f'<span style="color:{theme.WARN}">Continuing without a game install. '
                                "Mods that rely on the game's files may load with missing data.</span>")
            self.ok_button.setToolTip("")
            return
        self.ok_button.setToolTip("" if valid else "Select a valid Hearts of Iron IV folder, or tick "
                                                   "'Continue without game install'.")
        if not self.path():
            self.status.setText("")
            return
        check = check_game_dir(self.path())
        color = theme.OK if check.ok else theme.ERROR
        self.status.setText(f'<span style="color:{color}">{check.message.replace(chr(10), "<br>")}</span>')

    def _try_accept(self) -> None:
        if self.skipped() or check_game_dir(self.path()).ok:
            self.accept()
