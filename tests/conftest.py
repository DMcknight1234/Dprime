import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")       # headless Qt for the GUI tests
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")
