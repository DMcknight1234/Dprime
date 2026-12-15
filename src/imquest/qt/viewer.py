"""Image viewer: pyqtgraph view with a window/level histogram.

Coordinate conventions: ``pixels[row, col]`` occupies view coordinates ``[col, col+1) x [row, row+1)``;
the analysis modules use *pixel-centre* coordinates (pixel ``i`` is centred on ``i``), so
``pixel_coord = view_coord - 0.5``.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QWidget

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)

VIEW_OFFSET = 0.5


class ImageViewer(QWidget):
    doubleClicked = Signal(float, float)            # pixel coordinates of a left double-click on the image
    hovered = Signal(int, int, object)              # pixel column, row, HU value (or None when off the image)
    levelsChanged = Signal(float, float)            # window lower and upper bound from the histogram

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pixels: np.ndarray | None = None
        self.glw = pg.GraphicsLayoutWidget()
        self.view = self.glw.addViewBox(row=0, col=0, lockAspect=True, invertY=True, enableMenu=False)
        self.img = pg.ImageItem()
        self.view.addItem(self.img)
        self.hist = pg.HistogramLUTItem(gradientPosition="right")
        self.hist.setImageItem(self.img)
        self.hist.gradient.hide()
        self.hist.setMaximumWidth(110)
        self.glw.addItem(self.hist, row=0, col=1)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.glw)
        self._placeholder = pg.TextItem("Open a DICOM image (File ▸ Open, or drag one here)", anchor=(0.5, 0.5))
        self.view.addItem(self._placeholder)
        self._placeholder.setPos(0.5, 0.5)
        self.view.setRange(QRectF(0, 0, 1, 1), padding=0)
        self.hist.sigLevelsChanged.connect(lambda h: self.levelsChanged.emit(*h.getLevels()))
        scene = self.glw.scene()
        scene.sigMouseClicked.connect(self._clicked)
        scene.sigMouseMoved.connect(self._moved)

    # -- content ----------------------------------------------------------
    def set_image(self, pixels: np.ndarray, window: tuple[float, float]) -> None:
        self.pixels = np.asarray(pixels)
        ny, nx = self.pixels.shape
        self._placeholder.hide()
        self.img.setImage(self.pixels, autoLevels=False)
        self.set_window(*window)
        lo, hi = np.percentile(self.pixels, [0.05, 99.95])
        pad = 0.1 * max(hi - lo, 1.0)
        self.hist.setHistogramRange(lo - pad, hi + pad)
        self.fit()

    def set_window(self, level: float, width: float) -> None:
        self.hist.setLevels(level - width / 2, level + width / 2)

    def window(self) -> tuple[float, float]:
        lo, hi = self.hist.getLevels()
        return (lo + hi) / 2, hi - lo

    def fit(self) -> None:
        if self.pixels is not None:
            ny, nx = self.pixels.shape
            self.view.setRange(QRectF(0, 0, nx, ny), padding=0.02)

    def add_item(self, item) -> None:
        self.view.addItem(item)

    def remove_item(self, item) -> None:
        self.view.removeItem(item)

    def set_theme(self, bg: str, fg: str) -> None:
        self.glw.setBackground(bg)
        for ax in ("left", "right", "top", "bottom"):
            try:
                self.hist.axis.setPen(fg)
                self.hist.axis.setTextPen(fg)
            except Exception:                              # noqa: BLE001 - cosmetic only
                pass
        self._placeholder.setColor(fg)

    # -- mouse ------------------------------------------------------------
    def _inside(self, vx: float, vy: float) -> bool:
        if self.pixels is None:
            return False
        ny, nx = self.pixels.shape
        return 0 <= vx < nx and 0 <= vy < ny

    def _clicked(self, ev) -> None:
        if self.pixels is None or not ev.double() or ev.button() != Qt.MouseButton.LeftButton:
            return
        if not self.view.sceneBoundingRect().contains(ev.scenePos()):
            return
        if any(isinstance(i, pg.ROI) for i in self.glw.scene().items(ev.scenePos())):
            return                                           # double-click on an existing ROI is not "add"
        p = self.view.mapSceneToView(ev.scenePos())
        if self._inside(p.x(), p.y()):
            self.doubleClicked.emit(p.x() - VIEW_OFFSET, p.y() - VIEW_OFFSET)

    def _moved(self, scene_pos) -> None:
        if self.pixels is None:
            return
        if not self.view.sceneBoundingRect().contains(scene_pos):
            self.hovered.emit(-1, -1, None)
            return
        p = self.view.mapSceneToView(scene_pos)
        if self._inside(p.x(), p.y()):
            ix, iy = int(p.x()), int(p.y())
            self.hovered.emit(ix, iy, float(self.pixels[iy, ix]))
        else:
            self.hovered.emit(-1, -1, None)
