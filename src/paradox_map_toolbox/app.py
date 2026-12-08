import sys

from PyQt6.QtWidgets import QApplication

from .ui.main_window import MainWindow
from .ui.theme import apply_theme


def _keep_running(exc_type, exc, tb) -> None:
    """PyQt6 closes the whole program on an error inside a Qt event handler. Print it instead,
    so one bug in, say, a mouse handler doesn't lose the user's unsaved work."""
    import traceback
    traceback.print_exception(exc_type, exc, tb)


def run() -> int:
    sys.excepthook = _keep_running
    app = QApplication(sys.argv)
    app.setApplicationName("Paradox Map Toolbox")
    apply_theme(app)
    window = MainWindow()

    def keep_running_and_tell(exc_type, exc, tb) -> None:
        """Also show the error in the console of the open tab, so a feature that silently stops
        working leaves a trace you can see (the full traceback is printed to the terminal)."""
        _keep_running(exc_type, exc, tb)
        try:
            tab = window.tabs.currentWidget()
            console = getattr(tab, "console", None) or window.console
            console.error(f"Internal error ({exc_type.__name__}: {exc}). The details are in the terminal.")
        except Exception:  # noqa: BLE001 - never fail inside the error handler
            pass

    sys.excepthook = keep_running_and_tell
    window.show()
    return app.exec()
