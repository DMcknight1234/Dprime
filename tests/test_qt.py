import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtCore import QSettings, QStandardPaths  # noqa: E402
from PySide6.QtWidgets import QApplication, QCheckBox, QDoubleSpinBox, QSpinBox  # noqa: E402

from imquest.demo import write_demo_dicoms  # noqa: E402
from imquest.modules import NPSParams, TTFParams  # noqa: E402
from imquest.qt.main_window import MainWindow  # noqa: E402
from imquest.qt.paramform import ParamForm  # noqa: E402
from imquest.qt.theme import apply_theme  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    QStandardPaths.setTestModeEnabled(True)
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return write_demo_dicoms(tmp_path_factory.mktemp("qtdemo"))


@pytest.fixture
def window(qapp, tmp_path):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    w = MainWindow(settings=settings)
    apply_theme(qapp, w.theme)
    w.resize(1440, 840)
    w.show()
    yield w
    w.close()


def test_paramform_is_built_from_the_schema(qapp):
    f = ParamForm(NPSParams)
    size = f.widget("roi_size")
    assert isinstance(size, QSpinBox) and (size.minimum(), size.maximum(), size.value()) == (8, 1024, 64)
    assert size.suffix() == " px"
    px = f.widget("pixel_size_x")
    assert isinstance(px, QDoubleSpinBox) and px.minimum() > 0 and px.suffix() == " mm"
    tf = ParamForm(TTFParams)
    assert isinstance(tf.widget("smooth_esf"), QCheckBox)
    combo = tf.widget("center_mode")                            # Literal -> combo box
    assert [combo.itemText(i) for i in range(combo.count())] == ["per slice", "linear fit", "mean"]
    combo.setCurrentText("linear fit")
    assert tf.model().center_mode == "linear fit"
    tf.set_values(center_mode="mean")
    assert tf.values()["center_mode"] == "mean"
    seen = []
    f.changed.connect(seen.append)
    size.setValue(96)
    assert seen == ["roi_size"] and f.model().roi_size == 96
    f.set_values(roi_size=32, pixel_size_x=0.5)                 # programmatic updates do not emit
    assert seen == ["roi_size"] and f.values()["pixel_size_x"] == pytest.approx(0.5)
    d = tf.widget("rod_diameter")
    assert d.minimum() > 0 and d.suffix() == " mm"              # exclusive lower bound (gt) respected


def test_main_window_has_a_tab_per_module(window):
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == ["NPS", "TTF"]


def test_nps_workflow(window, demo):
    p = window.panels[0]
    assert p.load_path(str(demo["nps"]))
    assert p.image.n_slices == 8 and p.slice_range() == (0, 7) and p.slice_box.isEnabled()
    assert p.viewer.current_slice == 4 and not p.viewer.slice_bar.isHidden()
    for x, y in [(120, 120), (380, 120), (120, 380), (380, 380)]:
        p._double_clicked(x, y)
    assert p.rois()[0] == (88, 88, 64, 64) and len(p.rois()) == 4
    assert "4 ROIs" in p.roi_count.text()
    # parameter -> ROIs resize together, staying centred
    p.form.widget("roi_size").setValue(80)
    assert {r[2:] for r in p.rois()} == {(80, 80)} and p.rois()[0][:2] == (80, 80)
    p.form.widget("roi_size").setValue(64)
    # removing an ROI renumbers
    p._remove_rect(p._rects[0])
    assert len(p.rois()) == 3
    res = p.run()
    assert res is not None and p.banner.isHidden()
    assert p.table.rowCount() == len(res.values) and p.table.item(0, 0).text() == "Noise (pixel SD)"
    rows = {p.table.item(i, 0).text(): p.table.item(i, 1).text() for i in range(p.table.rowCount())}
    assert rows["ROI samples (ROIs × slices)"] == "24" and rows["Slices used"] == "8 (1–8 of 8)"
    assert float(p.table.item(0, 1).text()) == pytest.approx(15.0, rel=0.1)
    assert p.plot_item.titleLabel.text.startswith("NPS")
    p.clear_rois()
    p.run()                                                       # error path -> banner, no exception
    assert not p.banner.isHidden() and "at least one ROI" in p.banner.text()


def test_ttf_workflow_and_roi_resync(window, demo):
    p = window.panels[1]
    assert p.load_path(str(demo["ttf"]))
    p._double_clicked(258, 249)
    cx, cy, r = p.circle_geometry()
    assert (cx, cy) == pytest.approx((258, 249)) and r == pytest.approx(25.4 / 0.7)   # ROI radius = diameter
    assert p._inner.rect().width() / 2 == pytest.approx(12.7 / 0.7)                  # nominal rod outline
    res = p.run()
    assert p.table.rowCount() == len(res.values) and res.data.stats["n_slices"] == 8
    cx, cy, r = p.circle_geometry()
    assert (cx, cy) == pytest.approx(demo["truth"]["rod_center_px"], abs=0.1)        # moved to the found centre
    assert [p.plot_tabs.tabText(i) for i in range(p.plot_tabs.count())] == ["TTF", "ESF", "LSF"]
    # the rod outline follows the diameter parameter
    p.form.widget("rod_diameter").setValue(20.0)
    assert p._inner.rect().width() / 2 == pytest.approx(10.0 / 0.7)
    # a wrong diameter produces a warning banner; the extra plot tabs survive a re-run
    p.plot_tabs.setCurrentIndex(2)
    p.run()
    assert not p.banner.isHidden() and "rod diameter" in p.banner.text()
    assert p.plot_tabs.currentIndex() == 2
    p.form.widget("rod_diameter").setValue(25.4)
    p.form.widget("center_mode").setCurrentText("linear fit")
    assert p.run() is not None and p.banner.isHidden()


def test_reload_clears_state_without_errors(window, demo):
    p = window.panels[0]
    p.load_path(str(demo["nps"]))
    p._double_clicked(200, 200)
    p.run()
    assert p.result is not None
    assert p.load_path(str(demo["nps"]))                          # regression: overlay removal on reload
    assert p.rois() == [] and p.result is None and p.table.rowCount() == 0
    assert not p.load_path("/no/such/file.dcm") and not p.banner.isHidden()


def test_window_level_sync(window, demo):
    p = window.panels[0]
    p.load_path(str(demo["nps"]))
    assert (p.level.value(), p.width.value()) == (0, 120)         # DICOM header window
    p.level.setValue(10)
    p.width.setValue(200)
    lvl, wid = p.viewer.window()
    assert lvl == pytest.approx(10) and wid == pytest.approx(200)
    p.viewer.set_window(5, 50)                                    # histogram drag -> spin boxes
    assert (p.level.value(), p.width.value()) == (5, 50)
    p.auto_window()
    assert (p.level.value(), p.width.value()) == (0, 120)


def test_theme_switch_and_hover_and_export(window, demo, tmp_path):
    p = window.panels[1]
    p.load_path(str(demo["ttf"]))
    p._double_clicked(258, 249)
    p.run()
    window.set_theme("light")
    assert window.settings.value("theme") == "light" and p.theme.name == "light"
    window.set_theme("dark")
    p.viewer.hovered.emit(10, 20, 3.5)
    assert window.cursor_label.text() == "x = 10   y = 20   3.5 HU"
    assert p.export_to(str(tmp_path / "ttf.csv")) and (tmp_path / "ttf.csv").exists()
    assert p.export_to(str(tmp_path / "ttf.npz"))
    p.copy_values()
    assert "Contrast" in QApplication.clipboard().text()


def test_viewer_double_click_reaches_roi_placement(window, demo):
    """Drive the real scene signal path: scene click -> viewer -> module.new_roi -> ROI item."""
    from PySide6.QtCore import QPointF, Qt
    p = window.panels[0]
    p.load_path(str(demo["nps"]))
    for _ in range(3):
        QApplication.processEvents()
    v = p.viewer
    pt = v.view.mapViewToScene(QPointF(256.7, 256.7))             # pixel coordinates (256.2, 256.2)

    class Click:
        def __init__(self, double): self._d = double
        def double(self): return self._d
        def button(self): return Qt.MouseButton.LeftButton
        def scenePos(self): return pt

    v.glw.scene().sigMouseClicked.emit(Click(False))               # single click: nothing
    assert p.rois() == []
    v.glw.scene().sigMouseClicked.emit(Click(True))
    assert p.rois() == [(225, 225, 64, 64)]                        # 64-px ROI centred on the click
    v.glw.scene().sigMouseClicked.emit(Click(True))                # double-click ON the ROI is not "add"
    assert len(p.rois()) == 1


def test_real_mouse_events_double_click_and_handle_drag(window, demo):
    """Genuine Qt mouse events (as a user produces them), not signal shortcuts."""
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    p = window.panels[0]
    p.load_path(str(demo["nps"]))
    for _ in range(3):
        QApplication.processEvents()
    vpw = p.viewer.glw.viewport()

    def at(vx, vy):
        return p.viewer.glw.mapFromScene(p.viewer.view.mapViewToScene(QPointF(vx, vy)))

    def dclick(pt):                                    # QTest.mouseDClick omits the DblClick event type
        for t, bs in ((QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton),
                      (QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
                      (QEvent.Type.MouseButtonDblClick, Qt.MouseButton.LeftButton),
                      (QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton)):
            QApplication.sendEvent(vpw, QMouseEvent(t, QPointF(pt), QPointF(vpw.mapToGlobal(pt)),
                                                    Qt.MouseButton.LeftButton, bs, Qt.KeyboardModifier.NoModifier))

    pt = at(200.7, 200.7)
    QTest.mouseMove(vpw, pt)
    QApplication.processEvents()
    QTest.mouseMove(vpw, pt + QPoint(1, 1))
    QApplication.processEvents()
    dclick(pt)
    QApplication.processEvents()
    assert len(p.rois()) == 1                           # one ROI even though two click events arrive
    p._double_clicked(380, 380)
    # drag the first ROI's resize handle: every ROI follows and the parameter updates
    r0 = p._rects[0]
    corner = (r0.pos().x() + r0.size().x(), r0.pos().y() + r0.size().y())
    start, end = at(*corner), at(corner[0] + 16, corner[1] + 16)
    QTest.mousePress(vpw, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    for i in range(1, 9):
        QTest.qWait(20)                       # pyqtgraph drops mouse moves < 10 ms apart (mouseRateLimit)
        QTest.mouseMove(vpw, start + (end - start) * i / 8)
        QApplication.processEvents()
    QTest.mouseRelease(vpw, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
    sizes = {r[2:] for r in p.rois()}
    assert len(sizes) == 1 and sizes != {(64, 64)}
    assert p.form.values()["roi_size"] == next(iter(sizes))[0]


def test_slice_navigation_and_range(window, demo):
    p = window.panels[0]
    p.load_path(str(demo["nps"]))
    v = p.viewer
    v.set_slice(0)
    assert np.array_equal(v.pixels, p.image.slice(0)) and v.slice_label.text().startswith("1 / 8")
    v.step(2)
    assert v.current_slice == 2
    p.select_current_slice()
    assert p.slice_range() == (2, 2) and "1 of 8 slices" in p.range_label.text()
    v.set_slice(5)
    assert "not measured" in v.slice_label.text()               # displayed slice outside the range
    p.set_slice_range(None, 5)                                  # "Last = current"
    assert p.slice_range() == (2, 5)
    p.first_spin.setValue(7)                                    # first after last -> last follows
    assert p.slice_range() == (6, 6)
    p.last_spin.setValue(2)                                     # last before first -> first follows
    assert p.slice_range() == (1, 1)
    p.select_all_slices()
    assert p.slice_range() == (0, 7)
    p._double_clicked(200, 200)
    p.set_slice_range(3, 4)
    res = p.run()
    assert res.data.slices == (3, 4) and res.data.stats["n_rois"] == 2
    # ROIs and window survive slice changes
    v.set_window(10, 100)
    v.set_slice(7)
    assert len(p.rois()) == 1 and v.window() == pytest.approx((10, 100))
    from PySide6.QtGui import QAction
    window.tabs.setCurrentWidget(p)
    prev = next(a for a in window.findChildren(QAction) if a.text() == "&Previous slice")
    prev.trigger()                                              # View ▸ Previous slice (PgUp)
    assert v.current_slice == 6


def test_single_file_loads_series_and_multi_series_choice(window, demo, tmp_path):
    from imquest.demo import write_dicom_slice
    p = window.panels[0]
    one = sorted(demo["nps"].iterdir())[2]
    assert p.load_paths([str(one)]) and p.image.n_slices == 8       # whole series from one file
    assert p.load_paths([str(f) for f in sorted(demo["nps"].iterdir())[:3]]) and p.image.n_slices == 3
    for i in range(2):
        write_dicom_slice(tmp_path / f"a{i}.dcm", np.zeros((32, 32)), 1.0, series_uid="1.2.3.1", z=float(i),
                          description="A")
    write_dicom_slice(tmp_path / "b.dcm", np.zeros((32, 32)), 1.0, series_uid="1.2.3.2", description="B")
    seen = []
    p.choose_series = lambda series: (seen.append([s.description for s in series]), None)[1]   # user cancels
    assert not p.load_paths([str(tmp_path)]) and seen == [["A", "B"]] and p.image.n_slices == 3
    p.choose_series = lambda series: series[0].uid
    assert p.load_paths([str(tmp_path)]) and p.image.n_slices == 2 and not p.slice_box.isHidden()
    write_dicom_slice(tmp_path / "solo.dcm", np.zeros((32, 32)), 1.0, series_uid="9.9")
    assert p.load_paths([str(tmp_path / "solo.dcm")]) and p.image.n_slices == 1
    assert not p.slice_box.isEnabled() and p.viewer.slice_bar.isHidden()
