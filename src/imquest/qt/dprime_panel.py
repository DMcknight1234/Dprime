"""The d′ tab. Step 1: choose TTFs and define the task function."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pydantic import ValidationError
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QDoubleSpinBox, QFileDialog, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QPushButton, QScrollArea, QSplitter, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ..dprime import TaskParams
from ..task import TaskSpec
from .panel import ROI_COLORS, ModulePanel
from .paramform import ParamForm
from .session import SessionStore, TTFEntry
from .theme import DARK, Theme

DISPLAY_PAD = 256          # until an NPS is chosen, plots use a 256-point grid at the TTF's pixel size


class DprimePanel(QWidget):
    message = Signal(str)
    tasksChanged = Signal()

    COLS = ("", "TTF", "Source", "Measured contrast", "Task contrast")

    def __init__(self, store: SessionStore, theme: Theme = DARK, parent=None):
        super().__init__(parent)
        self.store = store
        self.theme = theme
        self.start_dir = ""
        # per TTF entry id: {"use": bool, "contrast": float}
        self._choices: dict[int, dict] = {}
        self._colors: dict[int, str] = {}
        self._rebuilding = False

        split = QSplitter(Qt.Orientation.Horizontal, self)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        split.addWidget(self._build_controls())
        split.addWidget(self._build_results())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([520, 900])
        split.setChildrenCollapsible(False)
        store.ttfsChanged.connect(self._store_changed)
        self.apply_theme(theme)
        self._store_changed()

    # ------------------------------------------------------------------ UI
    def _build_controls(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        tbox = QGroupBox("TTFs")
        tl = QVBoxLayout(tbox)
        hint = QLabel("Tick the TTFs to use. TTFs measured on the TTF tab appear here automatically; saved TTF "
                      "files (.npz) can be loaded. Each ticked TTF gets its own task, with that rod's contrast "
                      "unless you change it.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        tl.addWidget(hint)
        self.ttf_table = QTableWidget(0, len(self.COLS))
        self.ttf_table.setObjectName("ttfTable")
        self.ttf_table.setHorizontalHeaderLabels(self.COLS)
        self.ttf_table.verticalHeader().hide()
        self.ttf_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.ttf_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.ttf_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        hh = self.ttf_table.horizontalHeader()
        for j, mode in enumerate((QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.Stretch,
                                  QHeaderView.ResizeMode.Stretch, QHeaderView.ResizeMode.ResizeToContents,
                                  QHeaderView.ResizeMode.ResizeToContents)):
            hh.setSectionResizeMode(j, mode)
        self.ttf_table.setMinimumHeight(170)
        self.ttf_table.itemChanged.connect(self._ttf_item_changed)
        self.ttf_table.currentCellChanged.connect(lambda *_: self.update_tasks())
        tl.addWidget(self.ttf_table)
        row = QHBoxLayout()
        self.load_btn = QPushButton("Load TTF file…")
        self.load_btn.clicked.connect(self.choose_ttf_files)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setToolTip("Remove the selected TTF from the list")
        self.remove_btn.clicked.connect(self.remove_selected)
        self.reset_btn = QPushButton("Reset contrasts")
        self.reset_btn.setToolTip("Set every task contrast back to its TTF's measured contrast")
        self.reset_btn.clicked.connect(self.reset_contrasts)
        for b in (self.load_btn, self.remove_btn, self.reset_btn):
            row.addWidget(b)
        tl.addLayout(row)
        lay.addWidget(tbox)

        pbox = QGroupBox("Task")
        pl = QVBoxLayout(pbox)
        self.form = ParamForm(TaskParams)
        self.form.changed.connect(lambda _n: self.update_tasks())
        pl.addWidget(self.form)
        note = QLabel("The task spectrum is evaluated on the NPS frequency grid, chosen in the next step. Until "
                      f"then the plots use a {DISPLAY_PAD}-point grid at each TTF's pixel size.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        pl.addWidget(note)
        lay.addWidget(pbox)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(w)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(420)
        return scroll

    def _build_results(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.banner = QLabel("")
        self.banner.setWordWrap(True)
        self.banner.setMargin(8)
        self.banner.hide()
        lay.addWidget(self.banner)
        top = QHBoxLayout()
        self.image_widget = pg.GraphicsLayoutWidget()
        self.image_view = self.image_widget.addViewBox(lockAspect=True, invertY=True, enableMenu=False)
        self.image_item = pg.ImageItem()
        self.image_view.addItem(self.image_item)
        self.image_title = QLabel("Task image")
        self.image_title.setObjectName("muted")
        left = QVBoxLayout()
        left.addWidget(self.image_title)
        left.addWidget(self.image_widget, 1)
        top.addLayout(left, 2)
        self.plot_tabs = QTabWidget()
        self.plot_tabs.setDocumentMode(True)
        self.profile_plot = ModulePanel._new_plot_widget()
        self.spectrum_plot = ModulePanel._new_plot_widget()
        self.plot_tabs.addTab(self.spectrum_plot, "Task spectrum")
        self.plot_tabs.addTab(self.profile_plot, "Contrast profile")
        top.addWidget(self.plot_tabs, 3)
        lay.addLayout(top, 3)
        self.task_table = QTableWidget(0, 6)
        self.task_table.setObjectName("taskTable")
        self.task_table.setHorizontalHeaderLabels(["Task for TTF", "Contrast (HU)", "Diameter (mm)", "Profile",
                                                   "FWHM (mm)", "T(0) (HU·mm²)"])
        self.task_table.verticalHeader().hide()
        self.task_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.task_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.task_table, 1)
        return w

    # ---------------------------------------------------------------- theme
    def apply_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.image_widget.setBackground(theme.plot_bg)
        for p in (self.profile_plot, self.spectrum_plot):
            p.setBackground(theme.plot_bg)
            pi = p.getPlotItem()
            for name in ("left", "bottom"):
                pi.getAxis(name).setPen(theme.plot_fg)
                pi.getAxis(name).setTextPen(theme.plot_fg)
            pi.legend.setLabelTextColor(theme.plot_fg)
        self.update_tasks()

    # ----------------------------------------------------------------- TTFs
    def _store_changed(self) -> None:
        for e in self.store.ttfs:
            if e.id not in self._choices:
                c = e.ttf.contrast
                self._choices[e.id] = {"use": True, "contrast": float(c) if np.isfinite(c) else 0.0}
            if e.id not in self._colors:
                used = set(self._colors.values())
                self._colors[e.id] = next((c for c in ROI_COLORS if c not in used),
                                          ROI_COLORS[len(self._colors) % len(ROI_COLORS)])
        ids = {e.id for e in self.store.ttfs}
        self._choices = {k: v for k, v in self._choices.items() if k in ids}
        self._colors = {k: v for k, v in self._colors.items() if k in ids}
        self._rebuild_ttf_table()
        self.update_tasks()

    def _rebuild_ttf_table(self) -> None:
        t = self.ttf_table
        current = self.selected_entry()
        self._rebuilding = True
        t.setRowCount(len(self.store.ttfs))
        for i, e in enumerate(self.store.ttfs):
            ch = self._choices[e.id]
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            use.setCheckState(Qt.CheckState.Checked if ch["use"] else Qt.CheckState.Unchecked)
            use.setData(Qt.ItemDataRole.UserRole, e.id)
            t.setItem(i, 0, use)
            name = QTableWidgetItem(e.name)
            name.setForeground(pg.mkColor(self._colors[e.id]))
            name.setToolTip(e.label)
            t.setItem(i, 1, name)
            src = QTableWidgetItem(e.detail if e.source == "measured" else Path(e.detail).name)
            src.setToolTip(e.detail)
            t.setItem(i, 2, src)
            meas = QTableWidgetItem(f"{e.ttf.contrast:.1f} HU" if np.isfinite(e.ttf.contrast) else "unknown")
            meas.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            t.setItem(i, 3, meas)
            spin = QDoubleSpinBox()
            spin.setRange(-5000, 5000)
            spin.setDecimals(1)
            spin.setSuffix(" HU")
            spin.setKeyboardTracking(False)
            spin.setValue(ch["contrast"])
            spin.setEnabled(ch["use"])
            spin.setObjectName(f"contrast_{e.id}")
            spin.valueChanged.connect(lambda v, k=e.id: self._contrast_edited(k, v))
            t.setCellWidget(i, 4, spin)
        self._rebuilding = False
        row = next((i for i, e in enumerate(self.store.ttfs) if current and e.id == current.id), 0)
        if self.store.ttfs:
            t.setCurrentCell(row, 1)
        self.remove_btn.setEnabled(bool(self.store.ttfs))
        self.reset_btn.setEnabled(bool(self.store.ttfs))

    def _ttf_item_changed(self, item: QTableWidgetItem) -> None:
        if self._rebuilding or item.column() != 0:
            return
        k = item.data(Qt.ItemDataRole.UserRole)
        self._choices[k]["use"] = item.checkState() == Qt.CheckState.Checked
        spin = self.ttf_table.cellWidget(item.row(), 4)
        if spin is not None:
            spin.setEnabled(self._choices[k]["use"])
        self.update_tasks()

    def _contrast_edited(self, k: int, value: float) -> None:
        self._choices[k]["contrast"] = float(value)
        self.update_tasks()

    def set_used(self, entry_id: int, use: bool) -> None:
        for i, e in enumerate(self.store.ttfs):
            if e.id == entry_id:
                self.ttf_table.item(i, 0).setCheckState(Qt.CheckState.Checked if use else Qt.CheckState.Unchecked)

    def set_contrast(self, entry_id: int, value: float) -> None:
        for i, e in enumerate(self.store.ttfs):
            if e.id == entry_id:
                self.ttf_table.cellWidget(i, 4).setValue(value)

    def reset_contrasts(self) -> None:
        """Back to each TTF's measured contrast, at full precision (the box shows it rounded)."""
        for i, e in enumerate(self.store.ttfs):
            if np.isfinite(e.ttf.contrast):
                self._choices[e.id]["contrast"] = float(e.ttf.contrast)
                spin = self.ttf_table.cellWidget(i, 4)
                spin.blockSignals(True)
                spin.setValue(float(e.ttf.contrast))
                spin.blockSignals(False)
        self.update_tasks()

    def selected_entry(self) -> TTFEntry | None:
        row = self.ttf_table.currentRow()
        return self.store.ttfs[row] if 0 <= row < len(self.store.ttfs) else None

    def remove_selected(self) -> None:
        e = self.selected_entry()
        if e is not None:
            self.store.remove(e.id)

    def choose_ttf_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Load saved TTFs", self.start_dir, "TTF files (*.npz)")
        for p in paths:
            self.load_ttf_file(p)

    def load_ttf_file(self, path: str) -> bool:
        try:
            self.store.load_ttf(path)
        except Exception as exc:                          # noqa: BLE001 - show any load failure
            self._show_banner(f"Could not load {Path(path).name}: {exc}", "error")
            return False
        self.message.emit(f"Loaded TTF {Path(path).name}")
        return True

    # ----------------------------------------------------------------- tasks
    def task_params(self) -> TaskParams:
        return self.form.model()

    def tasks(self) -> list[tuple[TTFEntry, TaskSpec]]:
        """One task per ticked TTF, with that TTF's task contrast (raises ValueError / ValidationError)."""
        params = self.task_params()
        return [(e, params.task(self._choices[e.id]["contrast"])) for e in self.store.ttfs
                if self._choices.get(e.id, {}).get("use")]

    def update_tasks(self) -> None:
        if not hasattr(self, "task_table"):
            return
        try:
            tasks = self.tasks()
        except (ValueError, ValidationError) as exc:
            self._show_banner(_error_text(exc), "error")
            self._clear_plots()
            return
        self._hide_banner()
        if not tasks:
            self._clear_plots()
            self.task_table.setRowCount(0)
            if not self.store.ttfs:
                self._show_banner("No TTFs yet: measure one on the TTF tab, or load a saved TTF file.", "info")
            else:
                self._show_banner("Tick at least one TTF.", "info")
            self.tasksChanged.emit()
            return
        self._draw(tasks)
        self.tasksChanged.emit()

    def _draw(self, tasks) -> None:
        th = self.theme
        sp = self.spectrum_plot.getPlotItem()
        pp = self.profile_plot.getPlotItem()
        for pi in (sp, pp):
            pi.clear()
            pi.legend.clear()
        sp.setTitle("Task spectrum |T(f)| and after the TTF, |T(f)|·TTF(f)", color=th.plot_fg)
        sp.setLabel("bottom", "Spatial frequency (mm⁻¹)", color=th.plot_fg)
        sp.setLabel("left", "HU·mm²", color=th.plot_fg)
        pp.setTitle("Contrast profile c(r)", color=th.plot_fg)
        pp.setLabel("bottom", "Distance from task centre (mm)", color=th.plot_fg)
        pp.setLabel("left", "Contrast (HU)", color=th.plot_fg)
        self.task_table.setRowCount(len(tasks))
        f_max = 0.0
        for i, (e, task) in enumerate(tasks):
            color = self._colors[e.id]
            ps = e.ttf.psize if np.isfinite(e.ttf.psize) and e.ttf.psize > 0 else 0.5
            nyq = 1 / (2 * ps)
            f = np.arange(0, nyq + 1e-12, 1 / (DISPLAY_PAD * ps))
            T = np.abs(task.radial_spectrum(f))
            ttf = np.interp(f, e.ttf.f, e.ttf.ttf, left=0.0, right=0.0)
            sp.plot(f, T, pen=pg.mkPen(color, width=2.5), name=e.name)
            sp.plot(f, T * ttf, pen=pg.mkPen(color, width=1.6, style=Qt.PenStyle.DashLine))
            f_max = max(f_max, nyq)
            r = np.linspace(0, task.diameter * 0.75, 400)
            pp.plot(r, task.profile_at(r), pen=pg.mkPen(color, width=2.5), name=e.name)
            vals = (e.name, f"{task.contrast:.1f}", f"{task.diameter:g}",
                    task.profile + (f" (n = {task.n:g})" if task.profile == "designer" else ""),
                    f"{task.fwhm:.2f}", f"{abs(T[0]):.1f}")
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if j == 0:
                    item.setForeground(pg.mkColor(color))
                self.task_table.setItem(i, j, item)
        sp.setXRange(0, f_max, padding=0.01)
        # task image of the selected TTF's task (or the first)
        sel = self.selected_entry()
        e, task = next(((e, t) for e, t in tasks if sel is not None and e.id == sel.id), tasks[0])
        x, img = task.image()
        width = x[-1] - x[0] + task.pixel_size
        self.image_item.setImage(img, autoLevels=False)
        lo, hi = sorted((0.0, task.contrast))
        self.image_item.setLevels((lo, hi) if hi > lo else (lo - 1, hi + 1))
        self.image_item.setRect(QRectF(x[0] - task.pixel_size / 2, x[0] - task.pixel_size / 2, width, width))
        self.image_view.autoRange(padding=0.02)
        self.image_title.setText(f"Task image: {e.name}, {task.contrast:.1f} HU, {task.diameter:g} mm "
                                 f"{task.profile}, {task.pixel_size:g} mm pixels")

    def _clear_plots(self) -> None:
        for p in (self.spectrum_plot, self.profile_plot):
            p.getPlotItem().clear()
            p.getPlotItem().legend.clear()
        self.image_item.clear()
        self.image_title.setText("Task image")

    # ------------------------------------------------------------- messages
    def _show_banner(self, text: str, level: str) -> None:
        bg = {"error": self.theme.error_bg, "warning": self.theme.warning_bg}.get(level, self.theme.alt_base)
        fg = "#ffffff" if self.theme.name == "dark" else "#1f2328"
        icon = {"error": "✖ ", "warning": "⚠ "}.get(level, "")
        self.banner.setText(icon + text)
        self.banner.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:5px;")
        self.banner.show()
        self._banner_level = level

    def _hide_banner(self) -> None:
        self.banner.hide()


def _error_text(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
    return str(exc)
