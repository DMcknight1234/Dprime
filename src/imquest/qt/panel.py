"""One analysis module's workspace: controls | image with interactive ROIs | results."""
from __future__ import annotations

import traceback

import numpy as np
import pyqtgraph as pg
from pydantic import ValidationError
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QPen
from PySide6.QtWidgets import (QApplication, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..image import LoadedImage, auto_window, load_single_image
from ..modules import AnalysisModule, ModuleResult, Plot, ROIKind
from .paramform import ParamForm
from .theme import DARK, Theme
from .viewer import VIEW_OFFSET, ImageViewer

DICOM_FILTER = "DICOM images (*.dcm *.DCM *.ima *.IMA);;All files (*)"
_STYLES = {"dash": Qt.PenStyle.DashLine, "dot": Qt.PenStyle.DotLine, "solid": Qt.PenStyle.SolidLine}


class ModulePanel(QWidget):
    message = Signal(str)                    # status-bar text
    hovered = Signal(str)                    # cursor read-out
    fileLoaded = Signal(str)

    def __init__(self, module: AnalysisModule, theme: Theme = DARK, parent=None):
        super().__init__(parent)
        self.module = module
        self.theme = theme
        self.image: LoadedImage | None = None
        self.result: ModuleResult | None = None
        self.start_dir = ""
        self._rects: list[pg.RectROI] = []
        self._circle: pg.CircleROI | None = None
        self._inner = None
        self._center_mark = None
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
        self.open_btn = QPushButton("Open image…")
        self.open_btn.clicked.connect(self.choose_file)
        lay.addWidget(self.open_btn)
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
            sp.setSuffix(" HU")
            sp.setKeyboardTracking(False)
            sp.setValue(init)
            sp.valueChanged.connect(self._window_edited)      # connect after the initial value is set
        f.addRow("Level:", self.level)
        f.addRow("Width:", self.width)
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

        rbox = QGroupBox("ROIs")
        rl = QVBoxLayout(rbox)
        self.roi_count = QLabel("")
        rl.addWidget(self.roi_count)
        self.clear_btn = QPushButton("Clear ROIs")
        self.clear_btn.clicked.connect(self.clear_rois)
        rl.addWidget(self.clear_btn)
        lay.addWidget(rbox)

        self.run_btn = QPushButton(f"Measure {self.module.title}")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.run)
        lay.addWidget(self.run_btn)
        lay.addStretch(1)
        self._update_roi_count()
        return w

    def _build_viewer(self) -> QWidget:
        self.viewer = ImageViewer()
        self.viewer.doubleClicked.connect(self._double_clicked)
        self.viewer.levelsChanged.connect(self._levels_from_histogram)
        self.viewer.hovered.connect(self._hover)
        return self.viewer

    def _build_results(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.banner = QLabel("")
        self.banner.setWordWrap(True)
        self.banner.setMargin(8)
        self.banner.hide()
        lay.addWidget(self.banner)
        self.plot_widget = pg.PlotWidget()
        self.plot_item = self.plot_widget.getPlotItem()
        self.plot_item.showGrid(x=True, y=True, alpha=0.25)
        for name in ("left", "bottom"):
            self.plot_item.getAxis(name).enableAutoSIPrefix(False)      # show 0.5, not "500 (x0.001)"
        self.plot_item.addLegend(offset=(-8, 8))
        self.plot_item.setTitle("No measurement yet")
        lay.addWidget(self.plot_widget, 5)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Quantity", "Value", "Unit"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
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

    # ---------------------------------------------------------------- theme
    def apply_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.viewer.set_theme(theme.plot_bg, theme.plot_fg)
        self.plot_widget.setBackground(theme.plot_bg)
        for name in ("left", "bottom"):
            ax = self.plot_item.getAxis(name)
            ax.setPen(theme.plot_fg)
            ax.setTextPen(theme.plot_fg)
        self.plot_item.legend.setLabelTextColor(theme.plot_fg)
        pen = pg.mkPen(theme.roi, width=2)
        for r in self._rects:
            r.setPen(pen)
        if self._circle is not None:
            self._circle.setPen(pen)
            self._inner.setPen(self._inner_pen())
            self._center_mark.setPen(pen)
        if self.result is not None and self.result.plot is not None:
            self._draw_plot(self.result.plot)
        else:
            self.plot_item.setTitle("No measurement yet", color=theme.plot_fg)
        self._style_banner()

    def _inner_pen(self) -> QPen:
        return pg.mkPen(self.theme.roi, width=1.5, style=Qt.PenStyle.DashLine)

    # -------------------------------------------------------------- loading
    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, f"Open image for {self.module.title}", self.start_dir,
                                              DICOM_FILTER)
        if path:
            self.load_path(path)

    def load_path(self, path: str) -> bool:
        try:
            img = load_single_image(path)
        except Exception as exc:                            # noqa: BLE001 - report any load failure
            self._show_banner(f"Could not load {path}: {exc}", "error")
            self.message.emit(f"Could not load {path}")
            return False
        self.clear_rois()
        self._clear_result()
        self.image = img
        self.form.set_values(**self.module.default_params(img).model_dump())
        ny, nx = img.shape
        name = path.replace("\\", "/").split("/")[-1]
        self.file_label.setText(f"{name}\n{nx}×{ny} px · pixel {img.psize[0]:.3f}×{img.psize[1]:.3f} mm"
                                + (f"\n{img.description}" if img.description else ""))
        lvl, wid = auto_window(img.pixels, img.window)
        self.viewer.set_image(img.pixels, (lvl, wid))
        self._set_window_boxes(lvl, wid)
        self._hide_banner()
        self.message.emit(f"{self.module.title}: loaded {path}")
        self.fileLoaded.emit(path)
        return True

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        for url in e.mimeData().urls():
            if url.isLocalFile():
                self.load_path(url.toLocalFile())
                break

    # -------------------------------------------------------- display window
    def _set_window_boxes(self, level: float, width: float) -> None:
        for sp, v in ((self.level, level), (self.width, width)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)

    def _window_edited(self) -> None:
        self.viewer.set_window(self.level.value(), self.width.value())

    def _levels_from_histogram(self, lo: float, hi: float) -> None:
        self._set_window_boxes((lo + hi) / 2, hi - lo)

    def auto_window(self) -> None:
        if self.image is not None:
            lvl, wid = auto_window(self.image.pixels, self.image.window)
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
            self.set_circle(*roi)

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

    # -- circle
    def set_circle(self, cx: float, cy: float, r: float) -> None:
        pen = pg.mkPen(self.theme.roi, width=2)
        if self._circle is None:
            self._circle = pg.CircleROI((0, 0), (1, 1), pen=pen, removable=True, maxBounds=self._bounds_rect())
            self._circle.sigRegionChanged.connect(self._update_inner)
            self._circle.sigRemoveRequested.connect(lambda _r: self._clear_circle())
            self._inner = pg.QtWidgets.QGraphicsEllipseItem()
            self._inner.setPen(self._inner_pen())
            self._center_mark = pg.ScatterPlotItem(symbol="+", size=12, pen=pen, brush=None)
            for item in (self._circle, self._inner, self._center_mark):
                self.viewer.add_item(item)
        self._syncing = True
        self._circle.setPos((cx + VIEW_OFFSET - r, cy + VIEW_OFFSET - r))
        self._circle.setSize((2 * r, 2 * r))
        self._syncing = False
        self._update_inner()
        self._update_roi_count()

    def _clear_circle(self) -> None:
        if self._circle is not None:
            for item in (self._circle, self._inner, self._center_mark):
                self.viewer.remove_item(item)
            self._circle = self._inner = self._center_mark = None
            self._update_roi_count()

    def circle_geometry(self):
        """(cx, cy, radius) in pixel coordinates, or None."""
        if self._circle is None:
            return None
        p, s = self._circle.pos(), self._circle.size()
        return (p.x() + s.x() / 2 - VIEW_OFFSET, p.y() + s.y() / 2 - VIEW_OFFSET, s.x() / 2)

    def _update_inner(self) -> None:
        g = self.circle_geometry()
        if g is None:
            return
        cx, cy, r = g
        try:
            ratio = float(self.form.values().get("inner_ratio", 0.5))
        except Exception:                                   # noqa: BLE001
            ratio = 0.5
        vx, vy, ri = cx + VIEW_OFFSET, cy + VIEW_OFFSET, r * ratio
        self._inner.setRect(QRectF(vx - ri, vy - ri, 2 * ri, 2 * ri))
        self._center_mark.setData([vx], [vy])

    # -- common
    def rois(self):
        if self.module.roi_kind is ROIKind.RECTS:
            return [(int(round(r.pos().x())), int(round(r.pos().y())),
                     int(round(r.size().x())), int(round(r.size().y()))) for r in self._rects]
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
        else:
            self.roi_count.setText("ROI circle placed" if self._circle is not None else "No ROI circle yet")
        self.clear_btn.setEnabled(bool(self._rects) or self._circle is not None)

    def _param_changed(self, name: str) -> None:
        if name == "roi_size" and self._rects:
            self._resize_rects(self.form.values()["roi_size"])
        elif name == "inner_ratio":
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
            result = self.module.run(self.image, self.rois(), params)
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
        return result

    def _clear_result(self) -> None:
        self.result = None
        self.table.setRowCount(0)
        self.plot_item.clear()
        self.plot_item.legend.clear()
        self.plot_item.setTitle("No measurement yet", color=self.theme.plot_fg)

    def _show_result(self, result: ModuleResult) -> None:
        self.table.setRowCount(len(result.values))
        for i, v in enumerate(result.values):
            for j, text in enumerate((v.label, v.text(), v.unit)):
                item = QTableWidgetItem(text)
                if j == 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, j, item)
        if result.plot is not None:
            self._draw_plot(result.plot)
        if result.rois is not None and self.module.roi_kind is ROIKind.CIRCLE:
            self.set_circle(*result.rois)                    # ROI moves to the refined centre
        if result.warnings:
            self._show_banner("; ".join(result.warnings), "warning")
        else:
            self._hide_banner()
        self.message.emit(f"{self.module.title} measured")

    def _draw_plot(self, plot: Plot) -> None:
        pi, th = self.plot_item, self.theme
        pi.clear()
        pi.legend.clear()
        pi.legend.setLabelTextColor(th.plot_fg)
        pi.setTitle(plot.title, color=th.plot_fg)
        pi.setLabel("bottom", plot.xlabel, color=th.plot_fg)
        pi.setLabel("left", plot.ylabel, color=th.plot_fg)
        k = 0
        ymax = 0.0
        for s in plot.series:
            color = th.accents[k % len(th.accents)]
            k += 1
            x, y = np.asarray(s.x, float), np.asarray(s.y, float)
            ymax = max(ymax, float(np.nanmax(y)))
            if s.kind == "points":
                pi.plot(x, y, pen=None, symbol="o", symbolSize=9, symbolBrush=color, symbolPen=None, name=s.label)
            else:
                pi.plot(x, y, pen=pg.mkPen(color, width=2.5), name=s.label)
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
        text = "\n".join(f"{v.label}\t{v.text()}\t{v.unit}" for v in self.result.values)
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
            self.module.export(self.result, path)
        except Exception as exc:                            # noqa: BLE001
            self._show_banner(f"Export failed: {exc}", "error")
            return False
        self.message.emit(f"Saved {path}")
        return True


def _validation_text(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
