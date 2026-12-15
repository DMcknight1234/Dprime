"""Entry point for ``imquest-gui``."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")


def main(argv: list[str] | None = None) -> int:
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow
    from .theme import apply_theme

    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("imquest")
    app.setOrganizationName("imquest")
    win = MainWindow()
    apply_theme(app, win.theme)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
