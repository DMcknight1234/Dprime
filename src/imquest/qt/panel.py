"""One analysis module's workspace: controls | image with interactive ROIs | results."""
from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pydantic import ValidationError
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QPen
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QListWidget, QListWidgetItem, QProgressDialog, QPushButton,
                               QScrollArea, QSpinBox, QSplitter, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from ..image import LoadedImage, auto_window, compare_series, load_image
from ..io import MultipleSeriesError, SeriesInfo
from ..modules import AnalysisModule, CircleROI, ModuleResult, Plot, ROIKind
from .paramform import ParamForm, compact, with_unit
from .theme import DARK, Theme
from .viewer import VIEW_OFFSET, ImageViewer

DICOM_FILTER = "DICOM images (*.dcm *.DCM *.ima *.IMA);;All files (*)"
_STYLES = {"dash": Qt.PenStyle.DashLine, "dot": Qt.PenStyle.DotLine, "solid": Qt.PenStyle.SolidLine}
# colours of the circle ROIs (and their curves): bright on grey images, readable on light and dark plots
def no_si_prefix(axis) -> None:
    """Never rescale axis values with an SI prefix (pyqtgraph 0.14 ignores enableAutoSIPrefix(False)
    for ranges below 1, so the enable ranges are emptied as well)."""
    if hasattr(axis, "setSIPrefixEnableRanges"):
        axis.setSIPrefixEnableRanges(())
    axis.enableAutoSIPrefix(False)


ROI_COLORS = ("#f2b705", "#1fb5e8", "#ef4f9a", "#3fbf5c", "#ff7f32", "#9a7bff", "#e8453c", "#21c7b4")


class _Circle:
    """A circle ROI on the image with its rod outline, centre mark and name label."""

    def __init__(self, panel: "ModulePanel", cx: float, cy: float, r: float, name: str, color: str):
        self.panel, self.name, self.color = panel, name, color
        pen = pg.mkPen(color, width=2)
        self.roi = pg.CircleROI((cx + VIEW_OFFSET - r, cy + VIEW_OFFSET - r), (2 * r, 2 * r), pen=pen,
                                removable=True, maxBounds=panel._bounds_rect())
        self.inner = pg.QtWidgets.QGraphicsEllipseItem()
        self.inner.setPen(pg.mkPen(color, width=1.5, style=Qt.PenStyle.DashLine))
        self.mark = pg.ScatterPlotItem(symbol="+", size=12, pen=pen, brush=None)
        self.label = pg.TextItem(name, color=color, anchor=(0.5, 1.0))
        for item in (self.roi, self.inner, self.mark, self.label):
            panel.viewer.add_item(item)
        self.roi.sigRegionChanged.connect(lambda *_: self.update())
        self.roi.sigRemoveRequested.connect(lambda *_: panel.remove_circle(self))
        self.update()

    def geometry(self) -> tuple[float, float, float]:
        p, s = self.roi.pos(), self.roi.size()
        return p.x() + s.x() / 2 - VIEW_OFFSET, p.y() + s.y() / 2 - VIEW_OFFSET, s.x() / 2

    def to_roi(self) -> CircleROI:
        return CircleROI(*self.geometry(), self.name)

    def move(self, cx: float, cy: float, r: float | None = None) -> None:
        r = self.geometry()[2] if r is None else r
        self.roi.setPos((cx + VIEW_OFFSET - r, cy + VIEW_OFFSET - r), update=False)
        self.roi.setSize((2 * r, 2 * r))

    def set_name(self, name: str) -> None:
        self.name = name
        self.label.setText(name)

    def set_selected(self, on: bool) -> None:
        self.roi.setPen(pg.mkPen(self.color, width=3.5 if on else 2))

    def update(self) -> None:
        cx, cy, r = self.geometry()
        vals = self.panel.form.values()
        img = self.panel.image
        if "rod_diameter" in vals and img is not None:
            ri = vals["rod_diameter"] / 2 / img.psize[0]             # nominal rod edge
        else:
            ri = r * float(vals.get("inner_ratio", 0.5))
        vx, vy = cx + VIEW_OFFSET, cy + VIEW_OFFSET
        self.inner.setRect(QRectF(vx - ri, vy - ri, 2 * ri, 2 * ri))
        self.mark.setData([vx], [vy])
        self.label.setPos(vx, vy - r)

    def remove(self) -> None:
        for item in (self.roi, self.inner, self.mark, self.label):
            self.panel.viewer.remove_item(item)


class LoadCancelled(Exception):
    pass


class SeriesChooser(QDialog):
    """Pick one or more of the series found in a folder."""

    def __init__(self, series: list[SeriesInfo], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Choose series")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("These images contain several series. All are ticked; untick any you don't want. "
                             "Their slices are pooled, e.g. repeated scans of the same phantom."))
        self.list = QListWidget()
        for k, s in enumerate(series):
            item = QListWidgetItem(s.label())
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)            # all series selected by default
            item.setData(Qt.ItemDataRole.UserRole, s.uid)
            self.list.addItem(item)
        lay.addWidget(self.list)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.resize(560, 320)

    def uids(self) -> list[str]:
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.CheckState.Checked]


class _LoadProgress:
    """Progress dialog for loading; only appears for larger series. Cancelling raises LoadCancelled."""

    def __init__(self, parent: QWidget):
        self.parent = parent
        self.dlg: QProgressDialog | None = None

    def __call__(self, done: int, total: int, stage: str) -> None:
        if self.dlg is None and total >= 20:
            self.dlg = QProgressDialog(stage, "Cancel", 0, total, self.parent)
            self.dlg.setWindowTitle("Loading")
            self.dlg.setWindowModality(Qt.WindowModality.WindowModal)
            self.dlg.setMinimumDuration(400)
        if self.dlg is not None:
            self.dlg.setLabelText(stage)
            self.dlg.setMaximum(max(total, 1))
            self.dlg.setValue(done)
            QApplication.processEvents()
            if self.dlg.wasCanceled():
                raise LoadCancelled()

    def close(self) -> None:
        if self.dlg is not None:
            self.dlg.close()
            self.dlg.deleteLater()
            self.dlg = None


class ModulePanel(QWidget):
    message = Signal(str)                    # status-bar text
    hovered = Signal(str)                    # cursor read-out
    fileLoaded = Signal(str)
    measured = Signal(object)                # ModuleResult of a successful measurement

    def __init__(self, module: AnalysisModule, theme: Theme = DARK, parent=None):
        super().__init__(parent)
        self.module = module
        self.theme = theme
        self.image: LoadedImage | None = None
        self.result: ModuleResult | None = None
        self.start_dir = ""
        self._rects: list[pg.RectROI] = []
        self._circles: list[_Circle] = []
        self._syncing = False
        self.setAcceptDrops(True)

        split = QSplitter(Qt.Orientation.Horizontal, self)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(split)
        split.addWidget(self._build_controls())
        split.addWidget(self._build_viewer())
        split.addWidget(self._build_results())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 3)
        split.setStretchFactor(2, 2)
        split.setSizes([300, 720, 440])
        split.setChildrenCollapsible(False)
        self.apply_theme(theme)

    # ------------------------------------------------------------------ UI
    def _build_controls(self) -> QWidget:
        w = QWidget()
        w.setMinimumWidth(270)
        w.setMaximumWidth(340)
        lay = QVBoxLayout(w)
        open_row = QHBoxLayout()
        self.open_btn = QPushButton("Open images…")
        self.open_btn.setToolTip("Open one or more DICOM files. Choosing one file loads the rest of its series "
                                 "from the same folder.")
        self.open_btn.clicked.connect(self.choose_files)
        self.open_dir_btn = QPushButton("Open folder…")
        self.open_dir_btn.setToolTip("Open a folder (and its subfolders) of DICOM images")
        self.open_dir_btn.clicked.connect(self.choose_folder)
        open_row.addWidget(self.open_btn)
        open_row.addWidget(self.open_dir_btn)
        lay.addLayout(open_row)
        add_row = QHBoxLayout()
        self.add_btn = QPushButton("Add images…")
        self.add_btn.setToolTip("Add another series (e.g. a repeat scan of the phantom). Its slices are pooled "
                                "with the loaded ones; the ROIs are kept.")
        self.add_btn.clicked.connect(self.choose_files_to_add)
        self.add_dir_btn = QPushButton("Add folder…")
        self.add_dir_btn.setToolTip("Add the series in a folder to the loaded images")
        self.add_dir_btn.clicked.connect(self.choose_folder_to_add)
        for b in (self.add_btn, self.add_dir_btn):
            b.setEnabled(False)
            add_row.addWidget(b)
        lay.addLayout(add_row)
        self.file_label = QLabel("No image loaded")
        self.file_label.setObjectName("muted")
        self.file_label.setWordWrap(True)
        lay.addWidget(self.file_label)
        help_lbl = QLabel(self.module.roi_help)
        help_lbl.setWordWrap(True)
        lay.addWidget(help_lbl)

        disp = QGroupBox("Display window")
        f = QFormLayout(disp)
        self.level = QDoubleSpinBox()
        self.width = QDoubleSpinBox()
        for sp, lo, init in ((self.level, -10000, 0), (self.width, 1, 400)):
            sp.setRange(lo, 20000)
            sp.setDecimals(0)
            sp.setKeyboardTracking(False)
            sp.setValue(init)
            sp.valueChanged.connect(self._window_edited)      # connect after the initial value is set
        f.addRow("Level:", with_unit(self.level, "HU"))
        f.addRow("Width:", with_unit(self.width, "HU"))
        row = QHBoxLayout()
        auto = QPushButton("Auto")
        auto.clicked.connect(self.auto_window)
        fit = QPushButton("Fit view")
        fit.clicked.connect(lambda: self.viewer.fit())
        row.addWidget(auto)
        row.addWidget(fit)
        f.addRow(row)
        lay.addWidget(disp)

        box = QGroupBox("Parameters")
        pl = QVBoxLayout(box)
        self.form = ParamForm(self.module.Params)
        self.form.changed.connect(self._param_changed)
        pl.addWidget(self.form)
        lay.addWidget(box)

        sbox = QGroupBox("Series and slices to measure")
        sg = QGridLayout(sbox)
        self.series_list = QListWidget()
        self.series_list.setObjectName("seriesList")
        self.series_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.series_list.setMaximumHeight(118)
        self.series_list.setWordWrap(True)
        self.series_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.series_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.series_list.setToolTip("Tick the series to include. Select one to edit its slice range.")
        self.series_list.itemChanged.connect(self._series_item_changed)
        self.series_list.currentRowChanged.connect(self._series_selected)
        sg.addWidget(self.series_list, 0, 0, 1, 4)
        self.remove_series_btn = QPushButton("Remove series")
        self.remove_series_btn.setToolTip("Remove the selected series from the loaded images")
        self.remove_series_btn.clicked.connect(lambda: self.remove_series(self.current_series()))
        self.same_range_btn = QPushButton("Same range in all")
        self.same_range_btn.setToolTip("Use the selected series' slice range in every series "
                                       "(repeated scans at the same table position)")
        self.same_range_btn.clicked.connect(self.apply_range_to_all_series)
        sg.addWidget(self.remove_series_btn, 1, 0, 1, 2)
        sg.addWidget(self.same_range_btn, 1, 2, 1, 2)
        self.range_title = QLabel("Slices")
        sg.addWidget(self.range_title, 2, 0, 1, 4)
        self.first_spin, self.last_spin = QSpinBox(), QSpinBox()
        for sp in (self.first_spin, self.last_spin):
            sp.setRange(1, 1)
            sp.setKeyboardTracking(False)
            sp.valueChanged.connect(self._range_edited)
            compact(sp, "0000")
        self.first_spin.setObjectName("firstSlice")
        self.last_spin.setObjectName("lastSlice")
        sg.addWidget(QLabel("From"), 3, 0)
        sg.addWidget(self.first_spin, 3, 1)
        sg.addWidget(QLabel("to"), 3, 2)
        sg.addWidget(self.last_spin, 3, 3)
        buttons = (("All", self.select_all_slices, "Use every slice of this series"),
                   ("Current", self.select_current_slice, "Use only the displayed slice of this series"),
                   ("First = current", lambda: self.set_slice_range(self._local(self.viewer.current_slice), None),
                    "Start this series' range at the displayed slice"),
                   ("Last = current", lambda: self.set_slice_range(None, self._local(self.viewer.current_slice)),
                    "End this series' range at the displayed slice"))
        for k, (text, slot, tip) in enumerate(buttons):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, f=slot: f())
            sg.addWidget(b, 4 + k // 2, 2 * (k % 2), 1, 2)
        self.range_label = QLabel("")
        self.range_label.setObjectName("muted")
        self.range_label.setWordWrap(True)
        sg.addWidget(self.range_label, 6, 0, 1, 4)
        self.slice_box = sbox
        self._ranges: list[list] = []            # per series: [included, first, last] (0-based, within series)
        sbox.setEnabled(False)
        lay.addWidget(sbox)

        rbox = QGroupBox("ROIs")
        rl = QVBoxLayout(rbox)
        self.roi_count = QLabel("")
        rl.addWidget(self.roi_count)
        self.roi_list = QListWidget()
        self.roi_list.setObjectName("roiList")
        self.roi_list.setMaximumHeight(110)
        self.roi_list.setToolTip("Double-click a name to rename the ROI")
        self.roi_list.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                      | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.roi_list.itemChanged.connect(self._roi_renamed)
        self.roi_list.currentRowChanged.connect(self._roi_selected)
        self.roi_list.setVisible(self.module.roi_kind is ROIKind.CIRCLES)
        rl.addWidget(self.roi_list)
        row = QHBoxLayout()
        self.remove_roi_btn = QPushButton("Remove ROI")
        self.remove_roi_btn.clicked.connect(self.remove_selected_circle)
        self.remove_roi_btn.setVisible(self.module.roi_kind is ROIKind.CIRCLES)
        self.clear_btn = QPushButton("Clear ROIs")
        self.clear_btn.clicked.connect(self.clear_rois)
        row.addWidget(self.remove_roi_btn)
        row.addWidget(self.clear_btn)
        rl.addLayout(row)
        lay.addWidget(rbox)

        self.run_btn = QPushButton(f"Measure {self.module.title}")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.run)
        lay.addWidget(self.run_btn)
        lay.addStretch(1)
        self._update_roi_count()
        w.setMaximumWidth(16777215)
        scroll = QScrollArea()                      # the controls scroll on short screens
        scroll.setWidget(w)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(290)
        scroll.setMaximumWidth(360)
        return scroll

    def _build_viewer(self) -> QWidget:
        self.viewer = ImageViewer()
        self.viewer.doubleClicked.connect(self._double_clicked)
        self.viewer.levelsChanged.connect(self._levels_from_histogram)
        self.viewer.hovered.connect(self._hover)
        self.viewer.sliceChanged.connect(self._slice_changed)
        return self.viewer

    def _slice_changed(self, _i: int) -> None:
        if self.image is not None and self._ranges:
            self._sync_series_controls()             # the range boxes follow the displayed series
        self.update_overlay()

    # -------------------------------------------------------------- overlay
    def overlay_text(self) -> dict[str, str]:
        """DICOM information for the four image corners (no patient information is read or shown)."""
        img = self.image
        if img is None:
            return {}
        i = self.viewer.current_slice
        k = img.series_of(i)
        seg = img.segments[k]
        acq = seg.acquisition

        def num(key, fmt="g"):
            v = img.slice_meta.get(key, [np.nan] * img.n_slices)[i] if key in ("ma", "mas", "ctdivol") else np.nan
            if not np.isfinite(v):
                v = acq.get(key, np.nan)
            try:
                return format(float(v), fmt) if np.isfinite(float(v)) else None
            except (TypeError, ValueError):
                return None

        tl = [seg.description or "(no description)"]
        number = acq.get("series_number")
        head = f"Series {number}" if number else ""
        if img.n_series > 1:
            head += f" ({k + 1} of {img.n_series})"
        tl += [x for x in (head.strip(), acq.get("protocol")) if x]
        date = str(acq.get("study_date", ""))
        if len(date) == 8 and date.isdigit():
            tl.append(f"{date[:4]}-{date[4:6]}-{date[6:]}")

        tr = [" ".join(x for x in (acq.get("manufacturer"), acq.get("model")) if x)]
        tech = [f"{v} kV" if (v := num("kvp")) else None, f"{v} mA" if (v := num("ma")) else None,
                f"{v} mAs" if (v := num("mas")) else None]
        tr.append(" · ".join(x for x in tech if x))
        if (v := num("ctdivol", ".2f")):
            tr.append(f"CTDIvol {v} mGy")
        extra = [f"Kernel {acq['kernel']}" if acq.get("kernel") else None,
                 f"Pitch {v}" if (v := num("pitch")) else None]
        tr.append(" · ".join(x for x in extra if x))

        ny, nx = img.shape
        local = i - seg.start
        bl = [f"Slice {local + 1} / {seg.n} · z {img.positions[i]:.2f} mm"]
        if np.isfinite(seg.slice_thickness):
            bl.append(f"Thickness {seg.slice_thickness:g} mm")
        fov = f" · FOV {v} mm" if (v := num("recon_diameter")) else ""
        bl.append(f"{nx}×{ny} · pixel {img.psize[0]:.3f} mm{fov}")
        lvl, wid = self.viewer.window()
        br = [f"W {wid:.0f}  L {lvl:.0f}"]
        join = lambda lines: "\n".join(x for x in lines if x)          # noqa: E731
        return {"tl": join(tl), "tr": join(tr), "bl": join(bl), "br": join(br)}

    def update_overlay(self) -> None:
        self.viewer.set_overlay(**self.overlay_text())

    def _build_results(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.banner = QLabel("")
        self.banner.setWordWrap(True)
        self.banner.setMargin(8)
        self.banner.hide()
        lay.addWidget(self.banner)
        self.plot_tabs = QTabWidget()
        self.plot_tabs.setTabBarAutoHide(True)                  # tabs appear only for extra plots (ESF, LSF)
        self.plot_tabs.setDocumentMode(True)
        self.plot_widget = self._new_plot_widget()
        self.plot_item = self.plot_widget.getPlotItem()
        self.plot_item.setTitle("No measurement yet")
        self.plot_tabs.addTab(self.plot_widget, self.module.title)
        self._extra_plot_widgets: list[pg.PlotWidget] = []
        lay.addWidget(self.plot_tabs, 5)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Quantity", "Value", "Unit"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)     # names always readable
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)              # long values wrap
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setWordWrap(True)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(self.table, 4)
        row = QHBoxLayout()
        self.copy_btn = QPushButton("Copy values")
        self.copy_btn.clicked.connect(self.copy_values)
        self.export_btn = QPushButton("Export…")
        self.export_btn.clicked.connect(self.export)
        row.addStretch(1)
        row.addWidget(self.copy_btn)
        row.addWidget(self.export_btn)
        lay.addLayout(row)
        return w

    @staticmethod
    def _new_plot_widget() -> pg.PlotWidget:
        w = pg.PlotWidget()
        pi = w.getPlotItem()
        pi.showGrid(x=True, y=True, alpha=0.25)
        for name in ("left", "bottom"):
            no_si_prefix(pi.getAxis(name))                      # show 0.5, not "500 (x0.001)"
        pi.addLegend(offset=(-8, 8))
        return w

    def _theme_plot_widget(self, w: pg.PlotWidget) -> None:
        th = self.theme
        w.setBackground(th.plot_bg)
        pi = w.getPlotItem()
        for name in ("left", "bottom"):
            ax = pi.getAxis(name)
            ax.setPen(th.plot_fg)
            ax.setTextPen(th.plot_fg)
        pi.legend.setLabelTextColor(th.plot_fg)

    # ---------------------------------------------------------------- theme
    def apply_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.viewer.set_theme(theme.plot_bg, theme.plot_fg)
        for w in [self.plot_widget, *self._extra_plot_widgets]:
            self._theme_plot_widget(w)
        pen = pg.mkPen(theme.roi, width=2)
        for r in self._rects:
            r.setPen(pen)
        if self.result is not None and self.result.plot is not None:
            self._draw_plots(self.result)
        else:
            self.plot_item.setTitle("No measurement yet", color=theme.plot_fg)
        self._style_banner()

    def _inner_pen(self) -> QPen:
        return pg.mkPen(self.theme.roi, width=1.5, style=Qt.PenStyle.DashLine)

    # -------------------------------------------------------------- loading
    def choose_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, f"Open images for {self.module.title}", self.start_dir,
                                                DICOM_FILTER)
        if paths:
            self.load_paths(paths)

    choose_file = choose_files                               # backwards-compatible name

    def choose_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, f"Open a folder of images for {self.module.title}",
                                             self.start_dir)
        if d:
            self.load_paths([d])

    def choose_files_to_add(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add a series", self.start_dir, DICOM_FILTER)
        if paths:
            self.load_paths(paths, append=True)

    def choose_folder_to_add(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Add the series in a folder", self.start_dir)
        if d:
            self.load_paths([d], append=True)

    def choose_series(self, series: list[SeriesInfo]) -> list[str] | None:
        """Ask which series to load; ``None`` if cancelled (tests replace this method)."""
        dlg = SeriesChooser(series, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return dlg.uids() or None

    def load_path(self, path: str) -> bool:
        return self.load_paths([path])

    def load_paths(self, paths: list[str], series_uid=None, append: bool = False) -> bool:
        """Load a folder, one file (plus the rest of its series) or several files.

        With ``append`` the new series are added to the loaded ones (ROIs and settings are kept).
        """
        paths = [str(p) for p in paths]
        if append and self.image is None:
            append = False
        single = len(paths) == 1
        source = paths[0] if single else paths
        progress = _LoadProgress(self)
        try:
            img = load_image(source, series_uid, whole_series=single, progress=progress)
            warnings = compare_series(img.segments)
            if append:
                img, warnings = self.image.append(img)
        except MultipleSeriesError as exc:
            progress.close()
            uids = self.choose_series(exc.series)
            if not uids:
                return False
            uids = [uids] if isinstance(uids, str) else list(uids)
            return self.load_paths(paths, uids if len(uids) > 1 else uids[0], append)
        except LoadCancelled:
            self.message.emit("Loading cancelled")
            return False
        except Exception as exc:                            # noqa: BLE001 - report any load failure
            what = paths[0] if single else f"{len(paths)} files"
            self._show_banner(f"Could not {'add' if append else 'load'} {what}: {exc}", "error")
            self.message.emit("Could not load the images")
            return False
        finally:
            progress.close()
        self.set_image(img, paths[0], keep=append)
        if warnings:
            self._show_banner("; ".join(warnings), "warning")
        return True

    def set_image(self, img: LoadedImage, origin: str = "", keep: bool = False) -> None:
        """Show a new stack. With ``keep`` (series added or removed) the ROIs, parameters, window and the
        slice ranges of series that are still loaded are kept."""
        old = self.image
        old_ranges = {s.uid: r for s, r in zip(old.segments, self._ranges)} if (keep and old) else {}
        current_uid = old.segments[old.series_of(self.viewer.current_slice)].uid if (keep and old) else None
        if not keep:
            self.clear_rois()
            self.form.set_values(**self.module.default_params(img).model_dump())
        self._clear_result()
        self.image = img
        self._ranges = [list(old_ranges.get(s.uid, [True, 0, s.n - 1])) for s in img.segments]
        self.file_label.setText(self._describe(img, origin))
        for b in (self.add_btn, self.add_dir_btn):
            b.setEnabled(True)
        if keep and old is not None:
            uids = [s.uid for s in img.segments]
            k = uids.index(current_uid) if current_uid in uids else len(uids) - 1
            start = img.segments[k].start + img.segments[k].n // 2
            self.viewer.set_volume(img.volume, self.viewer.window(), start)
        else:
            start = img.segments[0].n // 2
            lvl, wid = auto_window(img.slice(start), img.window)
            self.viewer.set_volume(img.volume, (lvl, wid), start)   # before the ranges: labels read the slider
            self._set_window_boxes(lvl, wid)
        self._rebuild_series_list()
        self.update_overlay()
        self._hide_banner()
        n = img.n_slices
        what = f"{img.n_series} series, {n} slices" if img.n_series > 1 else f"{n} slice{'s' if n != 1 else ''}"
        self.message.emit(f"{self.module.title}: {what} loaded")
        if origin:
            self.fileLoaded.emit(origin)

    @staticmethod
    def _describe(img: LoadedImage, origin: str) -> str:
        ny, nx = img.shape
        n = img.n_slices
        if img.n_series > 1:
            lines = [f"{img.n_series} series · {n} slices", f"{nx}×{ny} px · pixel {img.psize[0]:.3f}×"
                                                            f"{img.psize[1]:.3f} mm"]
            return "\n".join(lines)
        name = Path(origin).name if origin else Path(img.path).name
        lines = [name or img.path, f"{n} slice{'s' if n != 1 else ''} · {nx}×{ny} px · "
                                   f"pixel {img.psize[0]:.3f}×{img.psize[1]:.3f} mm"]
        if np.isfinite(img.slice_thickness):
            spacing = f", spacing {img.slice_spacing:.2f} mm" if n > 1 and np.isfinite(img.slice_spacing) else ""
            lines.append(f"thickness {img.slice_thickness:.2f} mm{spacing}")
        if img.description:
            lines.append(img.description)
        return "\n".join(lines)

    def remove_series(self, k: int) -> None:
        if self.image is None or self.image.n_series < 2:
            return
        self.set_image(self.image.without_series(k), keep=True)

    # --------------------------------------------------------------- series
    def current_series(self) -> int:
        """Index of the series containing the displayed slice."""
        return self.image.series_of(self.viewer.current_slice) if self.image is not None else 0

    def _local(self, i: int) -> int:
        """Index of global slice ``i`` within its series."""
        return i - self.image.segments[self.image.series_of(i)].start

    def _rebuild_series_list(self) -> None:
        img = self.image
        lst = self.series_list
        lst.blockSignals(True)
        lst.clear()
        for k, seg in enumerate(img.segments):
            item = QListWidgetItem()
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if self._ranges[k][0] else Qt.CheckState.Unchecked)
            tip = [seg.uid] + [f"{key}: {v}" for key, v in seg.acquisition.items()]
            item.setToolTip("\n".join(tip))
            lst.addItem(item)
        lst.blockSignals(False)
        multi = img.n_series > 1
        self.slice_box.setEnabled(img.n_slices > 1 or multi)
        self.remove_series_btn.setEnabled(multi)
        self.same_range_btn.setEnabled(multi)
        self._sync_series_controls()

    def _series_item_text(self, k: int) -> str:
        seg = self.image.segments[k]
        inc, a, b = self._ranges[k]
        used = (f"slices {a + 1}–{b + 1} of {seg.n}" if b > a else f"slice {a + 1} of {seg.n}") if inc else "not used"
        kernel = seg.acquisition.get("kernel")
        return f"{k + 1}. {seg.description or '(no description)'}\n    {used}" + (f" · {kernel}" if kernel else "")

    def _sync_series_controls(self) -> None:
        """Update the list texts, the selection and the range boxes for the displayed slice's series."""
        img = self.image
        if img is None:
            return
        k = self.current_series()
        seg = img.segments[k]
        lst = self.series_list
        lst.blockSignals(True)
        for j in range(lst.count()):
            lst.item(j).setText(self._series_item_text(j))
        lst.setCurrentRow(k)
        lst.blockSignals(False)
        self.range_title.setText(f"Slices of series {k + 1}" if img.n_series > 1 else "Slices")
        _, a, b = self._ranges[k]
        for sp, v in ((self.first_spin, a), (self.last_spin, b)):
            sp.blockSignals(True)
            sp.setRange(1, seg.n)
            sp.setValue(v + 1)
            sp.blockSignals(False)
        self._update_slice_text()

    def _series_item_changed(self, item: QListWidgetItem) -> None:
        k = self.series_list.row(item)
        self._ranges[k][0] = item.checkState() == Qt.CheckState.Checked
        self._sync_series_controls()

    def _series_selected(self, k: int) -> None:
        """Selecting a series in the list shows the middle of its slice range."""
        if self.image is None or k < 0 or k == self.current_series():
            return
        _, a, b = self._ranges[k]
        self.viewer.set_slice(self.image.segments[k].start + (a + b) // 2)

    def set_series_included(self, k: int, included: bool) -> None:
        self.series_list.item(k).setCheckState(Qt.CheckState.Checked if included else Qt.CheckState.Unchecked)

    def apply_range_to_all_series(self) -> None:
        _, a, b = self._ranges[self.current_series()]
        for k, seg in enumerate(self.image.segments):
            lo = min(a, seg.n - 1)
            self._ranges[k][1:] = [lo, max(lo, min(b, seg.n - 1))]
        self._sync_series_controls()

    # --------------------------------------------------------------- slices
    def slice_range(self) -> tuple[int, int]:
        """Inclusive, 0-based (first, last) range within the displayed slice's series."""
        _, a, b = self._ranges[self.current_series()] if self._ranges else (True, 0, 0)
        return a, b

    def set_slice_range(self, first: int | None, last: int | None) -> None:
        """Set the displayed series' range (0-based, within the series); ``None`` keeps that end."""
        if self.image is None:
            return
        k = self.current_series()
        _, cur_first, cur_last = self._ranges[k]
        first = cur_first if first is None else first
        last = cur_last if last is None else last
        if first > last:                                     # keep the range valid
            first, last = (first, first) if first != cur_first else (last, last)
        n = self.image.segments[k].n
        self._ranges[k][1:] = [int(np.clip(first, 0, n - 1)), int(np.clip(last, 0, n - 1))]
        self._sync_series_controls()

    def slice_selection(self) -> np.ndarray:
        """Global indices of every slice to measure (all included series, each with its own range)."""
        if self.image is None:
            return np.zeros(0, int)
        parts = [np.arange(seg.start + a, seg.start + b + 1)
                 for seg, (inc, a, b) in zip(self.image.segments, self._ranges) if inc]
        return np.concatenate(parts) if parts else np.zeros(0, int)

    def select_all_slices(self) -> None:
        if self.image is not None:
            self.set_slice_range(0, self.image.segments[self.current_series()].n - 1)

    def select_current_slice(self) -> None:
        i = self._local(self.viewer.current_slice)
        self.set_slice_range(i, i)

    def _range_edited(self) -> None:
        first, last = self.first_spin.value() - 1, self.last_spin.value() - 1
        if self.sender() is self.first_spin and first > last:
            last = first
        elif self.sender() is self.last_spin and last < first:
            first = last
        self.set_slice_range(first, last)

    def _update_slice_text(self) -> None:
        img = self.image
        if img is None:
            return
        sel = self.slice_selection()
        used = sum(1 for r in self._ranges if r[0])
        text = f"{sel.size} of {img.n_slices} slice{'s' if img.n_slices != 1 else ''} selected"
        if img.n_series > 1:
            text += f" from {used} of {img.n_series} series"
        elif img.n_slices > 1 and sel.size:
            text += f" · z {img.positions[sel].min():.2f} to {img.positions[sel].max():.2f} mm"
        self.range_label.setText(text)
        i = self.viewer.current_slice
        k = img.series_of(i)
        seg = img.segments[k]
        inc, a, b = self._ranges[k]
        local = i - seg.start
        inside = inc and a <= local <= b
        head = f"series {k + 1}/{img.n_series} · " if img.n_series > 1 else ""
        self.viewer.set_slice_text(f"{head}{local + 1} / {seg.n} · z = {img.positions[i]:.2f} mm"
                                   + ("" if inside else " · not measured"))

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.load_paths(paths)

    # -------------------------------------------------------- display window
    def _set_window_boxes(self, level: float, width: float) -> None:
        for sp, v in ((self.level, level), (self.width, width)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)

    def _window_edited(self) -> None:
        self.viewer.set_window(self.level.value(), self.width.value())
        self.update_overlay()

    def _levels_from_histogram(self, lo: float, hi: float) -> None:
        self._set_window_boxes((lo + hi) / 2, hi - lo)
        self.update_overlay()

    def auto_window(self) -> None:
        if self.image is not None:
            lvl, wid = auto_window(self.viewer.pixels, self.image.window)
            self.viewer.set_window(lvl, wid)
            self._set_window_boxes(lvl, wid)

    def _hover(self, x: int, y: int, value) -> None:
        self.hovered.emit("" if value is None else f"x = {x}   y = {y}   {value:.1f} HU")

    # ------------------------------------------------------------------ ROIs
    def _bounds_rect(self) -> QRectF:
        ny, nx = self.image.shape
        return QRectF(0, 0, nx, ny)

    def _double_clicked(self, x: float, y: float) -> None:
        if self.image is None:
            return
        try:
            params = self.form.model()
        except ValidationError as exc:
            self._show_banner(_validation_text(exc), "error")
            return
        roi = self.module.new_roi(self.image, params, x, y)
        if roi is None:
            self.message.emit("The ROI does not fit there - double-click further from the image edge")
            return
        if self.module.roi_kind is ROIKind.RECTS:
            self.add_rect(*roi)
        else:
            self.add_circle(*roi[:3])

    # -- rectangles
    def add_rect(self, x: int, y: int, w: int, h: int) -> pg.RectROI:
        roi = pg.RectROI((x, y), (w, h), pen=pg.mkPen(self.theme.roi, width=2), removable=True,
                         aspectLocked=True, maxBounds=self._bounds_rect(), translateSnap=True, scaleSnap=True)
        roi.sigRegionChangeFinished.connect(self._rect_changed)
        roi.sigRemoveRequested.connect(self._remove_rect)
        label = pg.TextItem("", color=self.theme.roi, anchor=(0, 1))
        label.setParentItem(roi)
        roi._label = label                                  # type: ignore[attr-defined]
        self.viewer.add_item(roi)
        self._rects.append(roi)
        self._renumber()
        self._update_roi_count()
        return roi

    def _renumber(self) -> None:
        for i, r in enumerate(self._rects, 1):
            r._label.setText(str(i))                         # type: ignore[attr-defined]

    def _remove_rect(self, roi) -> None:
        if roi in self._rects:
            self._rects.remove(roi)
            self.viewer.remove_item(roi)
            self._renumber()
            self._update_roi_count()

    def _rect_changed(self, roi) -> None:
        if self._syncing:
            return
        s = int(round(max(roi.size().x(), roi.size().y())))
        self.form.set_values(roi_size=s)
        self._resize_rects(s, source=roi)

    def _resize_rects(self, s: int, source=None) -> None:
        """Give every rectangle the same side length ``s``, keeping centres and staying inside the image."""
        if self.image is None:
            return
        ny, nx = self.image.shape
        s = int(min(s, nx, ny))
        self._syncing = True
        try:
            for r in self._rects:
                cx = r.pos().x() + r.size().x() / 2
                cy = r.pos().y() + r.size().y() / 2
                if r is source:
                    cx, cy = r.pos().x() + s / 2, r.pos().y() + s / 2    # source scales about its top-left
                x0 = int(np.clip(round(cx - s / 2), 0, nx - s))
                y0 = int(np.clip(round(cy - s / 2), 0, ny - s))
                r.setPos((x0, y0))
                r.setSize((s, s))
        finally:
            self._syncing = False

    # -- circles
    def add_circle(self, cx: float, cy: float, r: float, name: str | None = None) -> _Circle:
        """Add a circle ROI (a single-circle module replaces its circle) with a default name and colour."""
        if self.module.roi_kind is ROIKind.CIRCLE and self._circles:
            self._remove_circle_items(self._circles[0])
        used = {c.color for c in self._circles}
        color = next((c for c in ROI_COLORS if c not in used), ROI_COLORS[len(self._circles) % len(ROI_COLORS)])
        if not name:
            names = {c.name for c in self._circles}
            name = next(f"Rod {k}" for k in range(1, 1000) if f"Rod {k}" not in names)
        circle = _Circle(self, cx, cy, r, name, color)
        self._circles.append(circle)
        self._rebuild_roi_list(select=len(self._circles) - 1)
        return circle

    def set_circle(self, cx: float, cy: float, r: float) -> None:
        """Move the selected (or first) circle ROI, creating one if there is none."""
        c = self._selected_circle()
        if c is None:
            self.add_circle(cx, cy, r)
        else:
            c.move(cx, cy, r)

    def circles(self) -> list[CircleROI]:
        return [c.to_roi() for c in self._circles]

    def circle_geometry(self):
        """(cx, cy, radius) of the selected (or first) circle ROI, or None."""
        c = self._selected_circle()
        return None if c is None else c.geometry()

    def _selected_circle(self) -> _Circle | None:
        if not self._circles:
            return None
        k = self.roi_list.currentRow()
        return self._circles[k] if 0 <= k < len(self._circles) else self._circles[0]

    def remove_circle(self, circle: _Circle) -> None:
        if circle in self._circles:
            self._remove_circle_items(circle)
            self._clear_result()                       # result columns no longer match the ROIs
            self._rebuild_roi_list()

    def remove_selected_circle(self) -> None:
        c = self._selected_circle()
        if c is not None:
            self.remove_circle(c)

    def _remove_circle_items(self, circle: _Circle) -> None:
        circle.remove()
        self._circles.remove(circle)

    def _clear_circle(self) -> None:
        for c in list(self._circles):
            self._remove_circle_items(c)
        self._rebuild_roi_list()

    def _rebuild_roi_list(self, select: int | None = None) -> None:
        lst = self.roi_list
        lst.blockSignals(True)
        lst.clear()
        for c in self._circles:
            item = QListWidgetItem(c.name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            item.setForeground(pg.mkColor(c.color))
            lst.addItem(item)
        if self._circles:
            lst.setCurrentRow(len(self._circles) - 1 if select is None else select)
        lst.blockSignals(False)
        self._roi_selected(lst.currentRow())
        self._update_roi_count()

    def _roi_renamed(self, item: QListWidgetItem) -> None:
        k = self.roi_list.row(item)
        name = item.text().strip()
        if not name:                                   # keep the old name rather than an empty one
            self.roi_list.blockSignals(True)
            item.setText(self._circles[k].name)
            self.roi_list.blockSignals(False)
            return
        self._circles[k].set_name(name)
        if self.result is not None:                    # table, legend and export use the new name
            for g in self.result.groups:
                if g.roi_index == k:
                    g.name = name
            if isinstance(self.result.rois, list) and k < len(self.result.rois):
                r = self.result.rois[k]
                if isinstance(r, CircleROI):
                    self.result.rois[k] = CircleROI(r.cx, r.cy, r.r, name)
            self._render_result(self.result)

    def rename_circle(self, k: int, name: str) -> None:
        self.roi_list.item(k).setText(name)

    def _roi_selected(self, k: int) -> None:
        for j, c in enumerate(self._circles):
            c.set_selected(j == k and len(self._circles) > 1)
        self.remove_roi_btn.setEnabled(0 <= k < len(self._circles))

    def _update_inner(self) -> None:
        for c in self._circles:
            c.update()

    # -- common
    def rois(self):
        if self.module.roi_kind is ROIKind.RECTS:
            return [(int(round(r.pos().x())), int(round(r.pos().y())),
                     int(round(r.size().x())), int(round(r.size().y()))) for r in self._rects]
        if self.module.roi_kind is ROIKind.CIRCLES:
            return self.circles()
        return self.circle_geometry()

    def clear_rois(self) -> None:
        for r in list(self._rects):
            self._remove_rect(r)
        self._clear_circle()
        self._update_roi_count()

    def _update_roi_count(self) -> None:
        if self.module.roi_kind is ROIKind.RECTS:
            n = len(self._rects)
            self.roi_count.setText(f"{n} ROI{'s' if n != 1 else ''} placed")
        elif self.module.roi_kind is ROIKind.CIRCLES:
            n = len(self._circles)
            self.roi_count.setText(f"{n} ROI{'s' if n != 1 else ''} placed" if n else "No ROIs yet")
        else:
            self.roi_count.setText("ROI circle placed" if self._circles else "No ROI circle yet")
        self.clear_btn.setEnabled(bool(self._rects) or bool(self._circles))

    def _param_changed(self, name: str) -> None:
        if name == "roi_size" and self._rects:
            self._resize_rects(self.form.values()["roi_size"])
        elif name in ("inner_ratio", "rod_diameter"):
            self._update_inner()

    # ------------------------------------------------------------- running
    def run(self) -> ModuleResult | None:
        if self.image is None:
            self._show_banner("Open an image first.", "error")
            return None
        try:
            params = self.form.model()
        except ValidationError as exc:
            self._show_banner(_validation_text(exc), "error")
            return None
        try:
            sel = self.slice_selection()
            if sel.size == 0:
                raise ValueError("no slices are selected: tick at least one series")
            result = self.module.run(self.image, self.rois(), params, sel)
        except ValueError as exc:                            # user-correctable
            self._show_banner(str(exc), "error")
            self.message.emit(f"Cannot measure {self.module.title}: {exc}")
            return None
        except Exception as exc:                             # noqa: BLE001 - never crash the GUI
            traceback.print_exc()
            self._show_banner(f"Unexpected error: {exc}", "error")
            return None
        self.result = result
        self._show_result(result)
        self.measured.emit(result)
        return result

    def _clear_result(self) -> None:
        self.result = None
        self.table.clearSpans()
        self.table.setRowCount(0)
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Quantity", "Value", "Unit"])
        self.plot_item.clear()
        self.plot_item.legend.clear()
        self.plot_item.setTitle("No measurement yet", color=self.theme.plot_fg)
        while self.plot_tabs.count() > 1:
            self.plot_tabs.removeTab(1)
        self.plot_tabs.setCurrentIndex(0)

    def _show_result(self, result: ModuleResult) -> None:
        self._render_result(result)
        if result.rois is not None and self.module.roi_kind in (ROIKind.CIRCLE, ROIKind.CIRCLES):
            # ROIs move to the centres found on the displayed slice (or the mean centres)
            rois = (result.slice_rois or {}).get(self.viewer.current_slice, result.rois)
            if self.module.roi_kind is ROIKind.CIRCLE:
                rois = [rois]
            for c, roi in zip(self._circles, rois):
                cx, cy, r = (roi.cx, roi.cy, roi.r) if isinstance(roi, CircleROI) else roi[:3]
                c.move(cx, cy, r)
        if result.warnings:
            self._show_banner("; ".join(result.warnings), "warning")
        else:
            self._hide_banner()
        self.message.emit(f"{self.module.title} measured")

    def _group_name(self, roi_index: int, fallback: str) -> str:
        return self._circles[roi_index].name if 0 <= roi_index < len(self._circles) else fallback

    def _group_color(self, roi_index: int) -> str:
        if 0 <= roi_index < len(self._circles):
            return self._circles[roi_index].color
        return ROI_COLORS[roi_index % len(ROI_COLORS)]

    def _table_rows(self, result: ModuleResult):
        """(header, rows) where each row is (label, [texts...], unit, shared)."""
        if not result.groups:
            return ["Quantity", "Value", "Unit"], [(v.label, [v.text()], v.unit, False) for v in result.values]
        names = [self._group_name(g.roi_index, g.name) for g in result.groups]
        labels: list[str] = []
        units: dict[str, str] = {}
        for g in result.groups:
            for v in g.values:
                if v.label not in units:
                    labels.append(v.label)
                    units[v.label] = v.unit
        rows = []
        for label in labels:
            texts = [next((v.text() for v in g.values if v.label == label), "") for g in result.groups]
            rows.append((label, texts, units[label], False))
        rows += [(v.label, [v.text()], v.unit, True) for v in result.values]
        return ["Quantity", *names, "Unit"], rows

    def _render_result(self, result: ModuleResult) -> None:
        header, rows = self._table_rows(result)
        ncols = len(header)
        t = self.table
        t.clearSpans()
        t.setColumnCount(ncols)
        t.setHorizontalHeaderLabels(header)
        for j, g in enumerate(result.groups, 1):
            t.horizontalHeaderItem(j).setForeground(pg.mkColor(self._group_color(g.roi_index)))
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        mode = QHeaderView.ResizeMode.Stretch if ncols == 3 else QHeaderView.ResizeMode.ResizeToContents
        for j in range(1, ncols - 1):
            hh.setSectionResizeMode(j, mode)                 # several ROIs: each column fits its name
        hh.setSectionResizeMode(ncols - 1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setStretchLastSection(ncols > 3)
        t.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded if ncols > 3
                                       else Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        t.setRowCount(len(rows))
        for i, (label, texts, unit, shared) in enumerate(rows):
            t.setItem(i, 0, QTableWidgetItem(label))
            for j, text in enumerate(texts, 1):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                t.setItem(i, j, item)
            if shared and ncols > 3:
                t.setSpan(i, 1, 1, ncols - 2)          # a shared value spans the ROI columns
            t.setItem(i, ncols - 1, QTableWidgetItem(unit))
        t.resizeRowsToContents()
        if result.plot is not None:
            self._draw_plots(result)

    def _draw_plots(self, result: ModuleResult) -> None:
        """Main plot in the first tab, extra plots (e.g. ESF, LSF) in further tabs."""
        current = self.plot_tabs.currentIndex()
        self._draw_plot(result.plot, self.plot_item)
        self.plot_tabs.setTabText(0, result.plot.name or self.module.title)
        while len(self._extra_plot_widgets) < len(result.extra_plots):
            w = self._new_plot_widget()
            self._theme_plot_widget(w)
            self._extra_plot_widgets.append(w)
        while self.plot_tabs.count() > 1:
            self.plot_tabs.removeTab(1)
        for plot, w in zip(result.extra_plots, self._extra_plot_widgets):
            self._draw_plot(plot, w.getPlotItem())
            self.plot_tabs.addTab(w, plot.name or plot.title)
        self.plot_tabs.setCurrentIndex(current if current < self.plot_tabs.count() else 0)

    def _draw_plot(self, plot: Plot, pi=None) -> None:
        pi = self.plot_item if pi is None else pi
        th = self.theme
        pi.clear()
        pi.legend.clear()
        pi.legend.setLabelTextColor(th.plot_fg)
        pi.setTitle(plot.title, color=th.plot_fg)
        pi.setLabel("bottom", plot.xlabel, color=th.plot_fg)
        pi.setLabel("left", plot.ylabel, color=th.plot_fg)
        k = 0
        ymax = 0.0
        for s in plot.series:
            label = s.label
            if s.group is not None:
                color = self._group_color(s.group)
                if label is not None:
                    label = self._group_name(s.group, label)
            else:
                color = th.accents[k % len(th.accents)]
                k += 1
            x, y = np.asarray(s.x, float), np.asarray(s.y, float)
            ymax = max(ymax, float(np.nanmax(y)))
            if s.kind == "points":
                pi.plot(x, y, pen=None, symbol="o", symbolSize=9, symbolBrush=color, symbolPen=None, name=label)
            else:
                pi.plot(x, y, pen=pg.mkPen(color, width=2.5), name=label)
        for m in plot.markers:
            color = th.accents[k % len(th.accents)] if m.label else th.muted
            pen = pg.mkPen(color, width=1.4, style=_STYLES.get(m.style, Qt.PenStyle.DashLine))
            pi.addItem(pg.InfiniteLine(pos=m.value, angle=90 if m.orientation == "v" else 0, pen=pen))
            if m.label:
                pi.legend.addItem(pg.PlotDataItem(pen=pen), m.label)
                k += 1
        if plot.xlim is not None:
            hi = plot.xlim[1]
            pi.setXRange(plot.xlim[0], hi if hi is not None else plot.xlim[0] + 1, padding=0.01)
        if plot.ylim is not None:
            hi = plot.ylim[1] if plot.ylim[1] is not None else ymax * 1.08
            pi.setYRange(plot.ylim[0], hi, padding=0.0)

    # ------------------------------------------------------------- messages
    def _show_banner(self, text: str, level: str) -> None:
        self._banner_level = level
        self.banner.setText(("⚠ " if level == "warning" else "✖ ") + text)
        self._style_banner()
        self.banner.show()

    def _style_banner(self) -> None:
        level = getattr(self, "_banner_level", "warning")
        bg = self.theme.error_bg if level == "error" else self.theme.warning_bg
        fg = "#ffffff" if self.theme.name == "dark" else "#1f2328"
        self.banner.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:5px;")

    def _hide_banner(self) -> None:
        self.banner.hide()

    # --------------------------------------------------------------- export
    def copy_values(self) -> None:
        if self.result is None:
            return
        header, rows = self._table_rows(self.result)
        lines = ["\t".join(header)] if self.result.groups else []
        lines += ["\t".join([label, *texts, unit]) for label, texts, unit, _ in rows]
        text = "\n".join(lines)
        QApplication.clipboard().setText(text)
        self.message.emit("Values copied to the clipboard")

    def export(self) -> None:
        if self.result is None:
            self._show_banner(f"Measure the {self.module.title} first.", "error")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export results", f"{self.module.name}.csv",
                                              "CSV (*.csv);;NumPy archive (*.npz)")
        if path:
            self.export_to(path)

    def export_to(self, path: str) -> bool:
        try:
            written = self.module.export(self.result, path) or [path]
        except Exception as exc:                            # noqa: BLE001
            self._show_banner(f"Export failed: {exc}", "error")
            return False
        self.message.emit("Saved " + ", ".join(written))
        return True


def _validation_text(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
