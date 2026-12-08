"""Background cooking (like Houdini): long graph evaluations run in a worker thread so the
program stays usable. Each channel ("preview", "thumbnails", "apply") runs one job at a time;
starting a new job on a channel cancels the old one (it stops at the next node)."""
from __future__ import annotations

import threading
import traceback

from PyQt6.QtCore import QObject, pyqtSignal

from ..core.nodes.parallel import set_cancel
from ..core.nodes.types import Cancelled


class Cooker(QObject):
    progress = pyqtSignal(str, int, str, float)   # channel, job, text, fraction 0..1
    done = pyqtSignal(str, int, object)           # channel, job, result
    partial = pyqtSignal(str, int, object)        # channel, job, an early result (progressive refinement)
    failed = pyqtSignal(str, int, object)         # channel, job, exception
    busy_changed = pyqtSignal(bool)                # any channel cooking

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._job: dict[str, int] = {}
        self._running: dict[str, bool] = {}
        self.done.connect(self._finished)
        self.failed.connect(self._finished)

    def start(self, channel: str, work) -> int:
        """Run work(report, cancelled) in a thread. report(text, fraction) updates progress;
        cancelled() is True once a newer job replaced this one; report.partial(result) hands over an
        early (e.g. low-resolution) result while the job keeps going. Returns the job number."""
        job = self._job.get(channel, 0) + 1
        self._job[channel] = job
        was_busy = self.busy
        self._running[channel] = True
        if not was_busy:
            self.busy_changed.emit(True)

        def cancelled() -> bool:
            return self._job.get(channel) != job

        def report(text: str, fraction: float) -> None:
            if not cancelled():
                self.progress.emit(channel, job, text, max(0.0, min(1.0, fraction)))

        def partial(result) -> None:
            if not cancelled():
                self.partial.emit(channel, job, result)

        report.partial = partial  # work can call report.partial(result) to show a rough result early

        def run() -> None:
            set_cancel(cancelled)  # parallel noise chunks stop as soon as this job is replaced
            try:
                result = work(report, cancelled)
            except Cancelled:
                return
            except Exception as exc:  # noqa: BLE001 - reported to the UI
                exc.trace = traceback.format_exc()
                if not cancelled():
                    self.failed.emit(channel, job, exc)
                return
            if not cancelled():
                self.done.emit(channel, job, result)

        threading.Thread(target=run, daemon=True, name=f"cook-{channel}").start()
        return job

    def cancel(self, channel: str) -> None:
        self._job[channel] = self._job.get(channel, 0) + 1
        self._set_idle(channel)

    def is_current(self, channel: str, job: int) -> bool:
        return self._job.get(channel) == job

    def running(self, channel: str) -> bool:
        """Is a job cooking on this channel (not counting cancelled ones)?"""
        return bool(self._running.get(channel))

    @property
    def busy(self) -> bool:
        return any(self._running.values())

    def _finished(self, channel: str, job: int, _result) -> None:
        if self.is_current(channel, job):
            self._set_idle(channel)

    def _set_idle(self, channel: str) -> None:
        was = self.busy
        self._running[channel] = False
        if was and not self.busy:
            self.busy_changed.emit(False)


def node_counter(report, total: int, prefix: str = "Cooking", start: float = 0.0, span: float = 1.0):
    """on_node callback that turns 'node X started' into progress text and a fraction."""
    count = [0]

    def on_node(name: str) -> None:
        count[0] += 1
        frac = start + span * min(count[0] / max(total, 1), 0.98)
        report(f"{prefix} {name}" if name != "checks" else "Checking provinces", frac)

    return on_node
