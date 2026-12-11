"""Launch the Retina DR screening desktop application."""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from .gui.main_window import MainWindow
from .inference import InferenceEngine


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Retina DR Screening Support")
    engine = None
    model_error = ""
    try:
        engine = InferenceEngine()
    except Exception as exc:
        model_error = f"{type(exc).__name__}: {exc}"

    window = MainWindow(engine, model_error)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
