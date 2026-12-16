"""Main window: one tab per registered analysis module."""
from __future__ import annotations

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QMessageBox, QTabWidget

from .. import __version__
from ..modules import discover
from .panel import ModulePanel
from .theme import DARK, THEMES, apply_theme


class MainWindow(QMainWindow):
    def __init__(self, modules=None, settings: QSettings | None = None):
        super().__init__()
        self.settings = settings or QSettings("imquest", "imquest")
        self.setWindowTitle("imquest")
        self.resize(1440, 840)
        self.theme = THEMES.get(self.settings.value("theme", "dark"), DARK)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(False)
        self.setCentralWidget(self.tabs)
        self.panels: list[ModulePanel] = []
        for mod in (modules if modules is not None else discover()):
            panel = ModulePanel(mod, self.theme)
            panel.start_dir = self.settings.value("last_dir", "")
            panel.message.connect(self.statusBar().showMessage)
            panel.hovered.connect(self._hover)
            panel.fileLoaded.connect(self._remember_dir)
            self.tabs.addTab(panel, mod.title)
            self.tabs.setTabToolTip(self.tabs.count() - 1, mod.description)
            self.panels.append(panel)

        self.tabs.currentChanged.connect(lambda _i: self.statusBar().clearMessage())
        self.cursor_label = QLabel("")
        self.cursor_label.setMinimumWidth(220)
        self.statusBar().addPermanentWidget(self.cursor_label)
        self.statusBar().showMessage("Open a DICOM image or series on each tab to begin.")
        self._build_menus()
        self.set_overlay_visible(self.overlay_action.isChecked())
        geom = self.settings.value("geometry")
        if geom is not None:
            self.restoreGeometry(geom)

    # ----------------------------------------------------------------- menus
    def _build_menus(self) -> None:
        mb = self.menuBar()
        file = mb.addMenu("&File")
        self._act(file, "&Open images…", QKeySequence.StandardKey.Open, lambda: self.current_panel().choose_files())
        self._act(file, "Open &folder…", "Ctrl+Shift+O", lambda: self.current_panel().choose_folder())
        self._act(file, "&Add images (another series)…", "Ctrl+Shift+A",
                  lambda: self.current_panel().choose_files_to_add())
        self._act(file, "Add f&older (another series)…", None, lambda: self.current_panel().choose_folder_to_add())
        self._act(file, "&Export results…", "Ctrl+E", lambda: self.current_panel().export())
        file.addSeparator()
        self._act(file, "&Quit", QKeySequence.StandardKey.Quit, self.close)

        ana = mb.addMenu("&Analysis")
        self._act(ana, "&Measure", "F5", lambda: self.current_panel().run())
        self._act(ana, "&Clear ROIs", "Ctrl+Backspace", lambda: self.current_panel().clear_rois())

        view = mb.addMenu("&View")
        self._act(view, "&Fit image to window", "Ctrl+0", lambda: self.current_panel().viewer.fit())
        self._act(view, "&Previous slice", "PgUp", lambda: self.current_panel().viewer.step(-1))
        self._act(view, "&Next slice", "PgDown", lambda: self.current_panel().viewer.step(1))
        self.overlay_action = QAction("Show &DICOM information", self, checkable=True)
        self.overlay_action.setChecked(self.settings.value("overlay", True, type=bool))
        self.overlay_action.toggled.connect(self.set_overlay_visible)
        view.addAction(self.overlay_action)
        view.addSeparator()
        group = QActionGroup(self)
        for name in ("dark", "light"):
            a = QAction(f"{name.capitalize()} theme", self, checkable=True)
            a.setChecked(self.theme.name == name)
            a.triggered.connect(lambda _c, n=name: self.set_theme(n))
            group.addAction(a)
            view.addAction(a)

        helpm = mb.addMenu("&Help")
        self._act(helpm, "&About imquest", None, self._about)

    def _act(self, menu, text, shortcut, slot) -> QAction:
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(shortcut)
        a.triggered.connect(lambda _c=False: slot())
        menu.addAction(a)
        return a

    # --------------------------------------------------------------- helpers
    def current_panel(self) -> ModulePanel:
        return self.tabs.currentWidget()

    def set_theme(self, name: str) -> None:
        self.theme = THEMES[name]
        apply_theme(QApplication.instance(), self.theme)
        for p in self.panels:
            p.apply_theme(self.theme)
        self.settings.setValue("theme", name)

    def set_overlay_visible(self, on: bool) -> None:
        for p in self.panels:
            p.viewer.set_overlay_visible(on)
        self.settings.setValue("overlay", bool(on))

    def _hover(self, text: str) -> None:
        self.cursor_label.setText(text)

    def _remember_dir(self, path: str) -> None:
        d = path.replace("\\", "/").rsplit("/", 1)[0]
        self.settings.setValue("last_dir", d)
        for p in self.panels:
            p.start_dir = d

    def _about(self) -> None:
        QMessageBox.about(self, "About imquest",
                          f"<b>imquest {__version__}</b><br>Task-based CT image quality assessment "
                          "(AAPM TG-233).<br><br>Python redesign of the MATLAB imQuest tool "
                          "(Samei Research Group, Duke University). Licensed under the GNU GPL v2.")

    def closeEvent(self, event) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(event)
