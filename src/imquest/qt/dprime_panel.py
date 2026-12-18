"""The d′ tab: TTFs, NPSs, task function, observer model and the resulting d′ values."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pydantic import ValidationError
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..dprime import EYE_PRESETS, DprimeResult, ObserverParams, TaskParams, dprime
from ..task import TaskSpec
from .panel import ROI_COLORS, ModulePanel
from .paramform import ParamForm
from .session import Entry, SessionStore, TTFEntry
from .theme import DARK, Theme


class DprimePanel(QWidget):
    message = Signal(str)
    tasksChanged = Signal()
    resultsChanged = Signal()

    COLS = ("", "TTF", "Source", "Measured contrast", "Task contrast")
    NPS_COLS = ("", "NPS", "Source", "Noise", "Pixel size", "Grid")
    RESULT_COLS = ("TTF", "NPS", "Contrast (HU)", "Task", "Observer", "d′")

    def __init__(self, store: SessionStore, theme: Theme = DARK, parent=None):
        super().__init__(parent)
        self.store = store
        self.theme = theme
        self.start_dir = ""
        # per TTF entry id: {"use": bool, "contrast": float}
        self._choices: dict[int, dict] = {}
        self._colors: dict[int, str] = {}
        self._nps_use: dict[int, bool] = {}
        self._rebuilding = False
        self.results: list[tuple[Entry, Entry, TaskSpec, DprimeResult | str]] = []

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
        store.npssChanged.connect(self._nps_store_changed)
        self.apply_theme(theme)
        self._store_changed()
        self._nps_store_changed()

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

        nbox = QGroupBox("NPSs")
        nl = QVBoxLayout(nbox)
        hint = QLabel("NPSs measured on the NPS tab appear here automatically (double-click a name to rename "
                      "it); saved NPS files (.npz) can be loaded. d′ is computed for every ticked TTF with every "
                      "ticked NPS, on the NPS's measured 2-D grid.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        nl.addWidget(hint)
        self.nps_table = QTableWidget(0, len(self.NPS_COLS))
        self.nps_table.setObjectName("npsTable")
        self.nps_table.setHorizontalHeaderLabels(self.NPS_COLS)
        self.nps_table.verticalHeader().hide()
        self.nps_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.nps_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.nps_table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked)
        hh = self.nps_table.horizontalHeader()
        for j in range(len(self.NPS_COLS)):
            hh.setSectionResizeMode(j, QHeaderView.ResizeMode.Stretch if j in (1, 2)
                                    else QHeaderView.ResizeMode.ResizeToContents)
        self.nps_table.setMinimumHeight(130)
        self.nps_table.itemChanged.connect(self._nps_item_changed)
        nl.addWidget(self.nps_table)
        row = QHBoxLayout()
        self.load_nps_btn = QPushButton("Load NPS file…")
        self.load_nps_btn.clicked.connect(self.choose_nps_files)
        self.remove_nps_btn = QPushButton("Remove")
        self.remove_nps_btn.setToolTip("Remove the selected NPS from the list")
        self.remove_nps_btn.clicked.connect(self.remove_selected_nps)
        row.addWidget(self.load_nps_btn)
        row.addWidget(self.remove_nps_btn)
        row.addStretch(1)
        nl.addLayout(row)
        lay.addWidget(nbox)

        pbox = QGroupBox("Task")
        pl = QVBoxLayout(pbox)
        self.form = ParamForm(TaskParams)
        self.form.changed.connect(lambda _n: self.update_tasks())
        pl.addWidget(self.form)
        note = QLabel("The task spectrum is evaluated on each NPS's frequency grid.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        pl.addWidget(note)
        lay.addWidget(pbox)
        lay.addWidget(self._build_observer())
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(w)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(420)
        return scroll

    def _build_observer(self) -> QGroupBox:
        box = QGroupBox("Observer")
        form = QFormLayout(box)
        self.observer_combo = QComboBox()
        self.observer_combo.setObjectName("observer")
        for key, text in (("NPW", "NPW: non-prewhitening matched filter"),
                          ("NPWE", "NPWE: NPW with an eye filter")):
            self.observer_combo.addItem(text, key)
        form.addRow("Model", self.observer_combo)

        self.eye_box = QWidget()
        ef = QFormLayout(self.eye_box)
        ef.setContentsMargins(0, 0, 0, 0)
        self.eye_combo = QComboBox()
        self.eye_combo.setObjectName("eyeModel")
        for key, p in EYE_PRESETS.items():
            self.eye_combo.addItem(p["label"], key)
            self.eye_combo.setItemData(self.eye_combo.count() - 1, p["note"], Qt.ItemDataRole.ToolTipRole)
        ef.addRow("Eye filter", self.eye_combo)
        self.equation = QLabel()
        self.equation.setObjectName("equation")
        self.equation.setTextFormat(Qt.TextFormat.RichText)
        self.equation.setWordWrap(True)
        ef.addRow(self.equation)
        self.eye_spins: dict[str, QDoubleSpinBox] = {}
        for name, tip, dec in (("n", "Low-frequency exponent: larger n suppresses low frequencies more", 3),
                               ("c", "High-frequency fall-off constant (ρ in cycles/degree)", 4),
                               ("a", "High-frequency fall-off exponent", 3)):
            sp = QDoubleSpinBox()
            sp.setObjectName(f"eye_{name}")
            sp.setDecimals(dec)
            sp.setRange(0.0001, 100)
            sp.setSingleStep(0.01)
            sp.setKeyboardTracking(False)
            sp.setToolTip(tip + ". Editable with the Custom eye filter")
            self.eye_spins[name] = sp
            ef.addRow(name, sp)
        self.view_spins: dict[str, QDoubleSpinBox] = {}
        for name, label, unit, val, dec, tip in (
                ("pixel_pitch", "Display pixel pitch", "mm", 0.2, 3, "Size of one display pixel"),
                ("zoom", "Zoom", "×", 3.0, 2, "Display pixels per image pixel"),
                ("distance", "Viewing distance", "mm", 500.0, 0, "Eye-to-screen distance")):
            sp = QDoubleSpinBox()
            sp.setObjectName(name)
            sp.setDecimals(dec)
            sp.setRange(10.0 ** -dec, 5000)
            sp.setValue(val)
            sp.setSuffix(f" {unit}")
            sp.setKeyboardTracking(False)
            sp.setToolTip(tip)
            self.view_spins[name] = sp
            ef.addRow(label, sp)
        self.peak_label = QLabel()
        self.peak_label.setObjectName("muted")
        self.peak_label.setWordWrap(True)
        ef.addRow(self.peak_label)
        form.addRow(self.eye_box)

        self._building_observer = True
        self.observer_combo.currentIndexChanged.connect(lambda _i: self._observer_changed())
        self.eye_combo.currentIndexChanged.connect(lambda _i: self._eye_model_changed())
        for sp in list(self.eye_spins.values()) + list(self.view_spins.values()):
            sp.valueChanged.connect(lambda _v: self._observer_changed())
        self._eye_model_changed()
        self._building_observer = False
        return box

    def _eye_model_changed(self) -> None:
        key = self.eye_combo.currentData()
        custom = key == "custom"
        p = EYE_PRESETS[key]
        if not custom:                                     # display the preset's constants
            for name, sp in self.eye_spins.items():
                sp.blockSignals(True)
                sp.setValue(p[name])
                sp.blockSignals(False)
        for sp in self.eye_spins.values():
            sp.setEnabled(custom)                          # shown greyed out unless Custom
        self.eye_combo.setToolTip(p["note"])
        self._observer_changed()

    def observer_params(self) -> ObserverParams:
        return ObserverParams(observer=self.observer_combo.currentData(), eye_model=self.eye_combo.currentData(),
                              **{k: sp.value() for k, sp in self.eye_spins.items()},
                              **{k: sp.value() for k, sp in self.view_spins.items()})

    def set_observer(self, observer: str | None = None, eye_model: str | None = None, **values) -> None:
        """Set observer settings (for tests and scripts)."""
        if observer is not None:
            self.observer_combo.setCurrentIndex(self.observer_combo.findData(observer))
        if eye_model is not None:
            self.eye_combo.setCurrentIndex(self.eye_combo.findData(eye_model))
        for k, v in values.items():
            (self.eye_spins.get(k) or self.view_spins[k]).setValue(v)

    def _observer_changed(self) -> None:
        npwe = self.observer_combo.currentData() == "NPWE"
        self.eye_box.setVisible(npwe)
        self._refresh_eye_text()
        if not getattr(self, "_building_observer", False):
            self.update_tasks()

    def _refresh_eye_text(self) -> None:
        if not hasattr(self, "peak_label"):
            return
        o = self.observer_params()
        n, c, a = o.constants()
        self.equation.setText(
            "E(ρ) = ρ<sup>n</sup> · exp(−c · ρ<sup>a</sup>)"
            f" = ρ<sup>{n:g}</sup> · exp(−{c:.4g} · ρ<sup>{a:g}</sup>)<br>"
            "ρ = f · R · π / (180 · M),  M = pitch × zoom / image pixel size<br>"
            "<small>ρ in cycles/degree, f in mm⁻¹, R = viewing distance (mm). "
            "Normalised to a peak of 1; d′ uses E² in the signal term and E⁴ in the noise term.</small>")
        text = f"Peak at {o.peak_cpd():.2f} cycles/degree"
        npss = self.used_npss() if hasattr(self, "nps_table") else []
        if npss:
            ps = float(npss[0].nps.psize[0])
            text += (f" = {o.peak_mm(ps):.3f} mm⁻¹ for {npss[0].name} ({ps:.3g} mm pixels, display "
                     f"magnification {o.magnification(ps):.2f}, Nyquist {0.5 / ps:.3f} mm⁻¹)")
        self.peak_label.setText(text + ".")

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
        self.profile_plot = ModulePanel._new_plot_widget()
        top.addWidget(self.profile_plot, 3)
        lay.addLayout(top, 3)
        self.result_table = QTableWidget(0, len(self.RESULT_COLS))
        self.result_table.setObjectName("resultTable")
        self.result_table.setHorizontalHeaderLabels(self.RESULT_COLS)
        self.result_table.verticalHeader().hide()
        self.result_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.task_table = QTableWidget(0, 6)
        self.task_table.setObjectName("taskTable")
        self.task_table.setHorizontalHeaderLabels(["Task for TTF", "Contrast (HU)", "Diameter (mm)", "Profile",
                                                   "FWHM (mm)", "T(0) (HU·mm²)"])
        self.task_table.verticalHeader().hide()
        self.task_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.task_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_tabs = QTabWidget()
        self.table_tabs.setDocumentMode(True)
        self.table_tabs.addTab(self.result_table, "d′")
        self.table_tabs.addTab(self.task_table, "Tasks")
        bottom = QVBoxLayout()
        bottom.addWidget(self.table_tabs, 1)
        row = QHBoxLayout()
        self.summary = QLabel("")
        self.summary.setObjectName("muted")
        self.summary.setWordWrap(True)
        row.addWidget(self.summary, 1)
        self.export_btn = QPushButton("Export d′ results…")
        self.export_btn.clicked.connect(self.export)
        row.addWidget(self.export_btn)
        bottom.addLayout(row)
        lay.addLayout(bottom, 2)
        return w

    # ---------------------------------------------------------------- theme
    def apply_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.image_widget.setBackground(theme.plot_bg)
        for p in (self.profile_plot,):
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
            self._new_color(e.id)
        ids = {e.id for e in self.store.ttfs}
        self._choices = {k: v for k, v in self._choices.items() if k in ids}
        self._prune_colors()
        self._rebuild_ttf_table()
        self.update_tasks()

    def _new_color(self, k: int) -> None:
        if k not in self._colors:
            used = set(self._colors.values())
            self._colors[k] = next((c for c in ROI_COLORS if c not in used),
                                   ROI_COLORS[len(self._colors) % len(ROI_COLORS)])

    def _prune_colors(self) -> None:
        ids = {e.id for e in self.store.ttfs + self.store.npss}
        self._colors = {k: v for k, v in self._colors.items() if k in ids}

    # ----------------------------------------------------------------- NPSs
    def _nps_store_changed(self) -> None:
        for e in self.store.npss:
            self._nps_use.setdefault(e.id, True)
            self._new_color(e.id)
        ids = {e.id for e in self.store.npss}
        self._nps_use = {k: v for k, v in self._nps_use.items() if k in ids}
        self._prune_colors()
        self._rebuild_nps_table()
        self.update_tasks()

    def _rebuild_nps_table(self) -> None:
        t = self.nps_table
        self._rebuilding = True
        t.setRowCount(len(self.store.npss))
        ro = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        for i, e in enumerate(self.store.npss):
            n = e.nps
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemFlag.ItemIsUserCheckable | ro)
            use.setCheckState(Qt.CheckState.Checked if self._nps_use[e.id] else Qt.CheckState.Unchecked)
            use.setData(Qt.ItemDataRole.UserRole, e.id)
            t.setItem(i, 0, use)
            name = QTableWidgetItem(e.name)
            name.setFlags(ro | Qt.ItemFlag.ItemIsEditable)
            name.setForeground(pg.mkColor(self._colors[e.id]))
            name.setToolTip(e.label)
            name.setData(Qt.ItemDataRole.UserRole, e.id)
            t.setItem(i, 1, name)
            grid = "—" if n.nps_2d is None else f"{n.nps_2d.shape[1]}×{n.nps_2d.shape[0]}"
            for j, v in ((2, e.detail if e.source == "measured" else Path(e.detail).name),
                         (3, f"{n.noise:.2f} HU"), (4, f"{n.psize[0]:.3g} mm"), (5, grid)):
                item = QTableWidgetItem(v)
                item.setFlags(ro)
                if j == 2:
                    item.setToolTip(e.detail)
                t.setItem(i, j, item)
        self._rebuilding = False
        self.remove_nps_btn.setEnabled(bool(self.store.npss))

    def _nps_item_changed(self, item: QTableWidgetItem) -> None:
        if self._rebuilding:
            return
        k = item.data(Qt.ItemDataRole.UserRole)
        if item.column() == 0:
            self._nps_use[k] = item.checkState() == Qt.CheckState.Checked
            self.update_tasks()
        elif item.column() == 1:
            name = item.text().strip()
            if name:
                self.store.rename(k, name)
            else:
                self._rebuild_nps_table()

    def set_nps_used(self, entry_id: int, use: bool) -> None:
        for i, e in enumerate(self.store.npss):
            if e.id == entry_id:
                self.nps_table.item(i, 0).setCheckState(Qt.CheckState.Checked if use else Qt.CheckState.Unchecked)

    def used_npss(self) -> list[Entry]:
        return [e for e in self.store.npss if self._nps_use.get(e.id)]

    def remove_selected_nps(self) -> None:
        row = self.nps_table.currentRow()
        if 0 <= row < len(self.store.npss):
            self.store.remove(self.store.npss[row].id)

    def choose_nps_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Load saved NPSs", self.start_dir, "NPS files (*.npz)")
        for p in paths:
            self.load_nps_file(p)

    def load_nps_file(self, path: str) -> bool:
        try:
            self.store.load_nps(path)
        except Exception as exc:                          # noqa: BLE001 - show any load failure
            self._show_banner(f"Could not load {Path(path).name}: {exc}", "error")
            return False
        self.message.emit(f"Loaded NPS {Path(path).name}")
        return True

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
        self._refresh_eye_text()
        try:
            tasks = self.tasks()
        except (ValueError, ValidationError) as exc:
            self._show_banner(_error_text(exc), "error")
            self._clear_plots()
            self._set_results([])
            return
        self._hide_banner()
        if not tasks:
            self._clear_plots()
            self.task_table.setRowCount(0)
            if not self.store.ttfs:
                self._show_banner("No TTFs yet: measure one on the TTF tab, or load a saved TTF file.", "info")
            else:
                self._show_banner("Tick at least one TTF.", "info")
            self._set_results([])
            self.tasksChanged.emit()
            return
        self._draw(tasks)
        self.tasksChanged.emit()
        npss = self.used_npss()
        observer = self.observer_params()
        results = []
        for e, task in tasks:
            for n in npss:
                try:
                    results.append((e, n, task, dprime(task, e.ttf, n.nps, observer)))
                except ValueError as exc:
                    results.append((e, n, task, str(exc)))
        self._set_results(results)
        if not npss:
            self._show_banner("No NPS yet: measure one on the NPS tab or load a saved NPS file, then tick it "
                              "to compute d′." if not self.store.npss else "Tick at least one NPS to compute d′.",
                              "info")

    # --------------------------------------------------------------- results
    def _set_results(self, results) -> None:
        self.results = results
        t = self.result_table
        t.setRowCount(len(results))
        for i, (e, n, task, r) in enumerate(results):
            shape = f"{task.diameter:g} mm {task.profile}" + (f" n={task.n:g}" if task.profile == "designer" else "")
            ok = isinstance(r, DprimeResult)
            vals = (e.name, n.name, f"{task.contrast:.1f}", shape, r.observer if ok else "NPW",
                    f"{r.dprime:.2f}" if ok else "error")
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if j in (0, 1):
                    item.setForeground(pg.mkColor(self._colors[(e, n)[j].id]))
                if j == 5:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                    item.setToolTip(_result_tip(r) if ok else r)
                t.setItem(i, j, item)
        errors = [r for *_, r in results if not isinstance(r, DprimeResult)]
        if errors:
            self._show_banner(f"d′ could not be computed for {len(errors)} pair(s): {errors[0]}", "error")
        n_ok = len(results) - len(errors)
        obs = self.observer_params()
        if obs.observer == "NPWE":
            n_, c_, a_ = obs.constants()
            model = (f"NPWE observer ({EYE_PRESETS[obs.eye_model]['label']} eye filter, "
                     f"n = {n_:g}, c = {c_:.4g}, a = {a_:g}), d′² = [∬|T|²TTF²E² df]² / ∬|T|²TTF²E⁴NPS df")
        else:
            model = "NPW observer, d′² = [∬|T|²TTF² df]² / ∬|T|²TTF²NPS df"
        self.summary.setText("" if not results else
                             f"{n_ok} d′ value{'s' if n_ok != 1 else ''}. {model}, over each NPS's 2-D grid; "
                             "TTF rebuilt in 2-D assuming isotropy, zero beyond its measured range.")
        self.export_btn.setEnabled(n_ok > 0)
        self.resultsChanged.emit()

    def dprime_values(self) -> dict[tuple[str, str], float]:
        return {(e.name, n.name): r.dprime for e, n, _, r in self.results if isinstance(r, DprimeResult)}

    def export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export d′ results", self.start_dir, "CSV (*.csv)")
        if path:
            self.export_to(path)

    def export_to(self, path: str) -> bool:
        import csv
        rows = [r for r in self.results if isinstance(r[3], DprimeResult)]
        if not rows:
            return False
        if not path.lower().endswith(".csv"):
            path += ".csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["TTF", "TTF source", "NPS", "NPS source", "observer", "eye filter", "eye n",
                        "eye c (cycles/degree units)", "eye a", "eye peak (cycles/degree)", "eye peak (mm^-1)",
                        "display pixel pitch (mm)", "zoom", "viewing distance (mm)", "task contrast (HU)",
                        "task diameter (mm)", "profile", "n", "FWHM (mm)", "task pixel size (mm)",
                        "task grid", "NPS grid", "NPS pixel size (mm)", "NPS noise (HU)",
                        "signal (HU^2 mm^2)", "noise (HU^4 mm^4)", "d'"])
            for e, n, task, r in rows:
                ob = r.settings.get("observer", {})
                eye = ([ob["eye_model"], *(f"{ob[k]:.6g}" for k in ("n", "c", "a", "peak_cycles_per_degree")),
                        f"{ob['peak_mm']:.4g}",
                        *(f"{ob[k]:g}" for k in ("pixel_pitch_mm", "zoom", "viewing_distance_mm"))]
                       if "eye_model" in ob else [""] * 9)
                w.writerow([e.name, e.detail, n.name, n.detail, r.observer, *eye, f"{task.contrast:.6g}",
                            f"{task.diameter:g}", task.profile, f"{task.n:g}" if task.profile == "designer" else "",
                            f"{task.fwhm:.4g}", f"{task.pixel_size:g}",
                            "match NPS" if task.grid_size is None else task.grid_size,
                            f"{r.grid[1]}x{r.grid[0]}", f"{n.nps.psize[0]:.4g}",
                            f"{n.nps.noise:.4g}", f"{r.signal:.6g}", f"{r.noise:.6g}", f"{r.dprime:.6g}"])
        self.message.emit(f"Exported {len(rows)} d′ value{'s' if len(rows) != 1 else ''} to {Path(path).name}")
        return True

    def _draw(self, tasks) -> None:
        th = self.theme
        pp = self.profile_plot.getPlotItem()
        pp.clear()
        pp.legend.clear()
        pp.setTitle("Contrast profile c(r)", color=th.plot_fg)
        pp.setLabel("bottom", "Distance from task centre (mm)", color=th.plot_fg)
        pp.setLabel("left", "Contrast (HU)", color=th.plot_fg)
        self.task_table.setRowCount(len(tasks))
        for i, (e, task) in enumerate(tasks):
            color = self._colors[e.id]
            r = np.linspace(0, task.diameter * 0.75, 400)
            pp.plot(r, task.profile_at(r), pen=pg.mkPen(color, width=2.5), name=e.name)
            t0 = float(task.radial_spectrum([0.0])[0])
            vals = (e.name, f"{task.contrast:.1f}", f"{task.diameter:g}",
                    task.profile + (f" (n = {task.n:g})" if task.profile == "designer" else ""),
                    f"{task.fwhm:.2f}", f"{abs(t0):.1f}")
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if j == 0:
                    item.setForeground(pg.mkColor(color))
                self.task_table.setItem(i, j, item)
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
        for p in (self.profile_plot,):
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


def _result_tip(r: DprimeResult) -> str:
    ny, nx = r.grid
    return (f"d′ = {r.dprime:.4g}\nsignal ∬|T|²TTF² df = {r.signal:.4g} HU²·mm²\n"
            f"noise ∬|T|²TTF²NPS df = {r.noise:.4g} HU⁴·mm⁴\nNPS grid {nx}×{ny}, df = {r.df:.3g} mm⁻²\n"
            f"TTF measured to {r.ttf_f_max:.3g} mm⁻¹, grid reaches {r.f_max:.3g} mm⁻¹ (corner)")
