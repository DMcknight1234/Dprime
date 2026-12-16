"""Image viewer: pyqtgraph view with a window/level histogram, slice scrolling and a text overlay.

Mouse: the wheel scrolls through the slices, Ctrl + wheel zooms (a single image zooms with the plain
wheel too), dragging pans.

Coordinate conventions: ``pixels[row, col]`` occupies view coordinates ``[col, col+1) x [row, row+1)``;
the analysis modules use *pixel-centre* coordinates (pixel ``i`` is centred on ``i``), so
``pixel_coord = view_coord - 0.5``.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QRectF, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)

VIEW_OFFSET = 0.5
WHEEL_STEP = 120                                    # one wheel notch (finer touchpad deltas are accumulated)


class SliceViewBox(pg.ViewBox):
    """A ViewBox whose plain wheel scrolls slices; Ctrl + wheel (or a single image) zooms."""

    sigScroll = Signal(int)                         # +1 = next slice, -1 = previous

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scroll_slices = False
        self._acc = 0

    def wheelEvent(self, ev, axis=None):
        if not self.scroll_slices or ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(ev, axis)
            return
        self._acc += ev.delta()
        steps = int(self._acc / WHEEL_STEP)
        if steps:
            self._acc -= steps * WHEEL_STEP
            self.sigScroll.emit(-steps)             # wheel towards the user (negative delta) = next slice
        ev.accept()


class _ResizeWatcher(QObject):
    def __init__(self, callback):
        super().__init__()
        self.callback = callback

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize:
            self.callback()
        return False


class ImageViewer(QWidget):
    doubleClicked = Signal(float, float)            # pixel coordinates of a left double-click on the image
    hovered = Signal(int, int, object)              # pixel column, row, HU value (or None when off the image)
    levelsChanged = Signal(float, float)            # window lower and upper bound from the histogram
    sliceChanged = Signal(int)                      # 0-based index of the displayed slice

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pixels: np.ndarray | None = None       # the displayed slice
        self.volume: np.ndarray | None = None
        self.glw = pg.GraphicsLayoutWidget()
        self.view = SliceViewBox(lockAspect=True, invertY=True, enableMenu=False)
        self.glw.addItem(self.view, row=0, col=0)
        self.view.sigScroll.connect(self.step)
        self.img = pg.ImageItem()
        self.view.addItem(self.img)
        self.hist = pg.HistogramLUTItem(gradientPosition="right")
        self.hist.setImageItem(self.img)
        self.hist.gradient.hide()
        self.hist.setMaximumWidth(110)
        self.glw.addItem(self.hist, row=0, col=1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.glw, 1)
        self.slice_bar = QWidget()
        bar = QHBoxLayout(self.slice_bar)
        bar.setContentsMargins(8, 0, 8, 4)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName("sliceSlider")
        self.slider.setPageStep(1)
        self.slider.valueChanged.connect(self._show_slice)
        self.slice_label = QLabel("")
        self.slice_label.setMinimumWidth(260)
        bar.addWidget(QLabel("Slice"))
        bar.addWidget(self.slider, 1)
        bar.addWidget(self.slice_label)
        self.slice_bar.hide()
        lay.addWidget(self.slice_bar)
        self._placeholder = pg.TextItem("Open DICOM images or a folder (File menu, or drag them here)", anchor=(0.5, 0.5))
        self.view.addItem(self._placeholder)
        self._placeholder.setPos(0.5, 0.5)
        self.view.setRange(QRectF(0, 0, 1, 1), padding=0)
        self.hist.sigLevelsChanged.connect(lambda h: self.levelsChanged.emit(*h.getLevels()))
        scene = self.glw.scene()
        scene.sigMouseClicked.connect(self._clicked)
        scene.sigMouseMoved.connect(self._moved)
        # corner text overlay (DICOM information); labels ignore the mouse
        self.overlay: dict[str, QLabel] = {}
        for corner in ("tl", "tr", "bl", "br"):
            lab = QLabel(self.glw.viewport())
            lab.setObjectName(f"overlay_{corner}")
            lab.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            lab.setTextFormat(Qt.TextFormat.PlainText)
            lab.setAlignment(Qt.AlignmentFlag.AlignRight if corner.endswith("r") else Qt.AlignmentFlag.AlignLeft)
            lab.setStyleSheet("color: #f0f0f0; background: rgba(0, 0, 0, 110); padding: 2px 4px; "
                              "border-radius: 3px; font-size: 11px;")
            lab.hide()
            self.overlay[corner] = lab
        self._overlay_on = True
        self._watcher = _ResizeWatcher(self._place_overlay)
        self.glw.viewport().installEventFilter(self._watcher)
        self.view.sigResized.connect(lambda *_: self._place_overlay())

    # -- content ----------------------------------------------------------
    def set_image(self, pixels: np.ndarray, window: tuple[float, float]) -> None:
        self.set_volume(np.asarray(pixels)[None], window)

    def set_volume(self, volume: np.ndarray, window: tuple[float, float], start: int | None = None) -> None:
        """Show a ``(slices, rows, cols)`` stack, starting at ``start`` (default: the middle slice)."""
        self.volume = np.asarray(volume)
        n = self.volume.shape[0]
        start = n // 2 if start is None else int(np.clip(start, 0, n - 1))
        self._placeholder.hide()
        self.slider.blockSignals(True)
        self.slider.setRange(0, n - 1)
        self.slider.setValue(start)
        self.slider.blockSignals(False)
        self.slice_bar.setVisible(n > 1)
        self.view.scroll_slices = n > 1
        self.pixels = self.volume[start]
        self.img.setImage(self.pixels, autoLevels=False)
        self.set_window(*window)
        lo, hi = np.percentile(self.pixels, [0.05, 99.95])
        pad = 0.1 * max(hi - lo, 1.0)
        self.hist.setHistogramRange(lo - pad, hi + pad)
        self.fit()

    @property
    def current_slice(self) -> int:
        return self.slider.value()

    def set_slice(self, i: int) -> None:
        self.slider.setValue(int(i))

    def step(self, delta: int) -> None:
        self.slider.setValue(self.slider.value() + delta)

    def set_slice_text(self, text: str) -> None:
        self.slice_label.setText(text)

    def _show_slice(self, i: int) -> None:
        if self.volume is None:
            return
        self.pixels = self.volume[i]
        self.img.setImage(self.pixels, autoLevels=False)      # keeps the current window levels
        self.sliceChanged.emit(i)

    # -- overlay ------------------------------------------------------------
    def set_overlay(self, tl: str = "", tr: str = "", bl: str = "", br: str = "") -> None:
        """Text for the four corners of the image area (empty hides a corner)."""
        for corner, text in (("tl", tl), ("tr", tr), ("bl", bl), ("br", br)):
            lab = self.overlay[corner]
            lab.setText(text)
            lab.adjustSize()
            lab.setVisible(bool(text) and self._overlay_on)
        self._place_overlay()

    def set_overlay_visible(self, on: bool) -> None:
        self._overlay_on = bool(on)
        for lab in self.overlay.values():
            lab.setVisible(self._overlay_on and bool(lab.text()))

    def _place_overlay(self) -> None:
        """Pin the labels to the corners of the image view (not the histogram)."""
        r = self.glw.mapFromScene(self.view.sceneBoundingRect()).boundingRect()
        m = 6
        for corner, lab in self.overlay.items():
            x = r.left() + m if corner.endswith("l") else r.right() - lab.width() - m
            y = r.top() + m if corner.startswith("t") else r.bottom() - lab.height() - m
            lab.move(int(x), int(y))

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
