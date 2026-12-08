"""Validate strategic regions: lists the problems and offers to fix states split over regions."""
from __future__ import annotations

from html import escape

from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPushButton, QTextBrowser, QVBoxLayout


def _ids(values, limit: int = 40) -> str:
    values = list(values)
    more = f" ... and {len(values) - limit} more" if len(values) > limit else ""
    return ", ".join(map(str, values[:limit])) + more


def report_html(check, regions, model) -> str:
    def rname(r: int) -> str:
        reg = regions.regions.get(r)
        return f"{r} ({escape(reg.name)}, {escape(reg.file.name)})" if reg else str(r)

    parts = []
    if check.split_states:
        parts.append(f"<h3>{len(check.split_states)} state(s) in more than one strategic region</h3><ul>")
        for sid in sorted(check.split_states):
            d = check.split_states[sid]
            st = model.states.get(sid)
            name = f" {escape(st.name)}" if st else ""
            spread = "; ".join(f"{n} province(s) in {rname(r)}" for r, n in sorted(d.items(), key=lambda kv: -kv[1]))
            parts.append(f"<li><b>State {sid}{name}</b>: {spread}. Fix: all into region {check.fixes[sid]}.</li>")
        parts.append("</ul>")
    if check.duplicates:
        parts.append(f"<h3>{len(check.duplicates)} province(s) listed in more than one region file</h3><ul>")
        for p, rs in sorted(check.duplicates.items())[:60]:
            parts.append(f"<li>Province {p}: regions {', '.join(rname(r) for r in rs)}</li>")
        parts.append("</ul><p>On export each one is kept only in the last region that lists it "
                     "(or its state's region, after Fix).</p>")
    if check.homeless:
        parts.append(f"<h3>{len(check.homeless)} land province(s) in no strategic region</h3>"
                     f"<p>{_ids(check.homeless)}</p>")
    if check.homeless_sea:
        parts.append(f"<h3>{len(check.homeless_sea)} sea province(s) in no strategic region</h3>"
                     f"<p>{_ids(check.homeless_sea)}</p>")
    if regions.errors:
        parts.append("<h3>Files</h3><ul>" + "".join(f"<li>{escape(e)}</li>" for e in regions.errors) + "</ul>")
    return "".join(parts) or "<p>Every state is in exactly one strategic region and every province is in one.</p>"


class ValidationDialog(QDialog):
    """A validation report (HTML) with an optional Fix button; fix_requested says if it was pressed."""

    def __init__(self, title: str, summary: str, html: str, fix_text: str = "", fix_tip: str = "",
                 parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(720, 520)
        self.fix_requested = False
        label = QLabel(summary)
        label.setWordWrap(True)
        text = QTextBrowser()
        text.setHtml(html)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        if fix_text:
            fix = QPushButton(fix_text)
            fix.setObjectName("Primary")
            fix.setToolTip(fix_tip)
            fix.clicked.connect(self._fix)
            buttons.addButton(fix, QDialogButtonBox.ButtonRole.AcceptRole)
        layout = QVBoxLayout(self)
        layout.addWidget(label)
        layout.addWidget(text)
        layout.addWidget(buttons)

    def _fix(self) -> None:
        self.fix_requested = True
        self.accept()


class RegionsDialog(ValidationDialog):
    def __init__(self, check, regions, model, parent=None) -> None:
        n = len(check.split_states)
        summary = ("No problems found." if check.ok and not regions.errors else
                   f"{n} state(s) span several regions, {len(check.duplicates)} province(s) are listed twice, "
                   f"{len(check.homeless) + len(check.homeless_sea)} province(s) are in no region.")
        super().__init__("Validate strategic regions", summary, report_html(check, regions, model),
                         f"Fix {n} state(s)" if n else "",
                         "Move every province of each listed state into the region that already has most of\n"
                         "it. Undo with Ctrl+Z; written to map/strategicregions when you export.", parent)


def coastal_html(missing: list[int], extra: list[int]) -> str:
    parts = []
    if missing:
        parts.append(f"<h3>{len(missing)} land province(s) touch the sea but aren't marked coastal</h3>"
                     f"<p>{_ids(missing, 200)}</p>")
    if extra:
        parts.append(f"<h3>{len(extra)} province(s) are marked coastal but don't touch the sea</h3>"
                     f"<p>{_ids(extra, 200)}</p>")
    if not parts:
        return "<p>Every land province's coastal flag matches the map.</p>"
    parts.append("<p>HoI4 logs <i>Bitmap and province definition disagree on whether or not province N is "
                 "coastal</i> for each of these and goes by the bitmap: a land province is coastal when it "
                 "touches a sea province (lakes don't count). Fix sets the flags in definition.csv to match.</p>")
    return "".join(parts)
