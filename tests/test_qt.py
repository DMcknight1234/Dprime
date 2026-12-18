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
    assert size.suffix() == "" and size.unit_label == "px"
    assert not any("pixel" in name for name in f.values())          # pixel size is not user-editable
    assert f.advanced_toggle.isHidden()                             # NPS has no advanced options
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
    f.set_values(roi_size=32)                                   # programmatic updates do not emit
    assert seen == ["roi_size"] and f.values()["roi_size"] == 32
    d = tf.widget("rod_diameter")
    assert isinstance(d, QDoubleSpinBox) and d.minimum() > 0 and d.suffix() == "" and d.unit_label == "mm"   # unit beside the box
    advanced = {"upsample", "bin_fraction", "smooth_esf", "monotonic_tolerance", "hann_window"}
    assert {n for n in tf.values() if tf.is_advanced(n)} == advanced
    assert not tf.is_advanced("rod_diameter") and not tf.is_advanced("center_mode")
    assert not tf.advanced_toggle.isHidden() and tf.advanced_box.isHidden()      # collapsed by default
    tf.advanced_toggle.click()
    assert not tf.advanced_box.isHidden() and tf.advanced_toggle.isChecked()
    tf.advanced_toggle.click()
    assert tf.advanced_box.isHidden()
    assert tf.model().bin_fraction == pytest.approx(0.1)             # hidden fields still have their values


def test_main_window_has_a_tab_per_module(window):
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == ["NPS", "TTF", "d′"]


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
    assert rows["ROI samples (ROIs × slices)"] == "24 (TG-233 target: 100)" and rows["Slices used"] == "8 (1–8 of 8)"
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
    assert p._circles[0].inner.rect().width() / 2 == pytest.approx(12.7 / 0.7)       # nominal rod outline
    res = p.run()
    assert p.table.rowCount() == len(res.values) and res.data.stats["n_slices"] == 8
    cx, cy, r = p.circle_geometry()
    assert (cx, cy) == pytest.approx(demo["truth"]["rod_center_px"], abs=0.1)        # moved to the found centre
    assert [p.plot_tabs.tabText(i) for i in range(p.plot_tabs.count())] == ["TTF", "ESF", "LSF"]
    # the rod outline follows the diameter parameter
    p.form.widget("rod_diameter").setValue(20.0)
    assert p._circles[0].inner.rect().width() / 2 == pytest.approx(10.0 / 0.7)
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


def test_add_series_pools_slices_and_keeps_rois(window, demo):
    p = window.panels[0]
    assert not p.add_btn.isEnabled()
    p.load_path(str(demo["nps"]))
    assert p.add_btn.isEnabled() and p.series_list.count() == 1 and not p.remove_series_btn.isEnabled()
    for x, y in [(120, 120), (380, 380)]:
        p._double_clicked(x, y)
    p.form.widget("roi_size").setValue(70)                        # a user edit survives adding a series
    assert p.load_paths([str(demo["nps_repeat"])], append=True)
    assert p.image.n_series == 2 and p.image.n_slices == 16 and len(p.rois()) == 2
    assert p.form.values()["roi_size"] == 70
    p.form.widget("roi_size").setValue(64)
    assert p.series_list.count() == 2 and p.remove_series_btn.isEnabled()
    assert "2 series" in p.file_label.text() and "16 of 16 slices selected from 2 of 2 series" in p.range_label.text()
    assert p.slice_selection().tolist() == list(range(16))
    # the slider label names the series; the range boxes follow the displayed series
    p.viewer.set_slice(10)
    assert p.viewer.slice_label.text().startswith("series 2/2 · 3 / 8")
    assert p.series_list.currentRow() == 1 and p.range_title.text() == "Slices of series 2"
    p.set_slice_range(2, 5)                                       # series 2 only
    assert p.slice_selection().tolist() == list(range(8)) + list(range(10, 14))
    assert "slices 3–6" in p.series_list.item(1).text()
    p.apply_range_to_all_series()
    assert p.slice_selection().tolist() == [2, 3, 4, 5, 10, 11, 12, 13]
    p.set_series_included(0, False)                               # untick series 1
    assert p.slice_selection().tolist() == [10, 11, 12, 13] and "not used" in p.series_list.item(0).text()
    p.viewer.set_slice(3)
    assert "not measured" in p.viewer.slice_label.text()
    res = p.run()
    assert res.data.stats["n_rois"] == 2 * 4
    rows = {v.label: v.text() for v in res.values}
    assert rows["Slices used"] == "4 (from 1 series)" and rows["Series 2: demo NPS (uniform) repeat"].startswith("4 (3–6 of 8)")
    p.set_series_included(1, False)
    assert p.run() is None and "no slices are selected" in p.banner.text()
    p.set_series_included(0, True)
    # selecting a series in the list shows it
    p.series_list.setCurrentRow(1)
    assert p.current_series() == 1
    # removing a series keeps the ROIs and the other series' range
    p.remove_series(0)
    assert p.image.n_series == 1 and p.image.n_slices == 8 and len(p.rois()) == 2
    assert p.slice_range() == (2, 5) and p.slice_selection().size == 0       # series 2 was unticked


def test_add_series_errors_and_warnings(window, demo, tmp_path):
    from imquest.demo import write_dicom_slice
    p = window.panels[0]
    p.load_path(str(demo["nps"]))
    small = tmp_path / "small"
    small.mkdir()
    write_dicom_slice(small / "a.dcm", np.zeros((64, 64)), 0.7, series_uid="1.2.9")
    assert not p.load_paths([str(small)], append=True)
    assert "image size" in p.banner.text() and p.image.n_series == 1           # old images kept
    assert not p.load_paths([str(demo["nps"])], append=True) and "already loaded" in p.banner.text()
    other = tmp_path / "kernel"
    other.mkdir()
    for i in range(2):
        write_dicom_slice(other / f"{i}.dcm", np.zeros((512, 512)), 0.7, series_uid="1.2.10", z=float(i),
                          thickness=1.0, extra={"ConvolutionKernel": "B70f"})
    assert p.load_paths([str(other)], append=True) and p.image.n_series == 2
    assert not p.banner.isHidden() and "slice thickness" in p.banner.text()


def test_choose_several_series_from_one_folder(window, demo, tmp_path):
    import shutil
    p = window.panels[0]
    both = tmp_path / "both"
    shutil.copytree(demo["nps"], both / "a")
    shutil.copytree(demo["nps_repeat"], both / "b")
    p.choose_series = lambda series: [s.uid for s in series]
    assert p.load_paths([str(both)]) and p.image.n_series == 2 and p.image.n_slices == 16


def test_ttf_with_a_repositioned_repeat_scan(window, demo):
    p = window.panels[1]
    p.load_path(str(demo["ttf"]))
    p.load_paths([str(demo["ttf_repeat"])], append=True)
    p._double_clicked(258, 249)
    p.viewer.set_slice(12)                                        # a slice of the repeat scan
    res = p.run()
    assert res is not None and p.banner.isHidden()
    cx, cy, _ = p.circle_geometry()                               # ROI moves to that slice's centre
    assert (cx, cy) == pytest.approx(demo["truth"]["rod_center_px_repeat"], abs=0.1)
    assert res.data.f50 == pytest.approx(demo["truth"]["f50_expected"], rel=0.03)



def _wheel(viewer, delta, ctrl=False):
    """Send a real wheel event to the image view."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    vp = viewer.glw.viewport()
    pos = viewer.glw.mapFromScene(viewer.view.sceneBoundingRect().center())
    mods = Qt.KeyboardModifier.ControlModifier if ctrl else Qt.KeyboardModifier.NoModifier
    ev = QWheelEvent(QPointF(pos), QPointF(vp.mapToGlobal(pos)), QPoint(), QPoint(0, delta),
                     Qt.MouseButton.NoButton, mods, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(vp, ev)
    QApplication.processEvents()


def test_wheel_scrolls_slices_and_ctrl_wheel_zooms(window, demo):
    p = window.panels[0]
    p.load_path(str(demo["nps"]))
    for _ in range(3):
        QApplication.processEvents()
    v = p.viewer
    start, rng0 = v.current_slice, v.view.viewRange()
    _wheel(v, -120)                                              # towards the user: next slice
    assert v.current_slice == start + 1 and v.view.viewRange() == rng0
    _wheel(v, 120)
    _wheel(v, 120)
    assert v.current_slice == start - 1
    _wheel(v, 60)                                                # half a notch (touchpad): nothing yet
    assert v.current_slice == start - 1
    _wheel(v, 60)
    assert v.current_slice == start - 2
    _wheel(v, 120, ctrl=True)                                    # Ctrl: zoom, slice unchanged
    rng1 = v.view.viewRange()
    assert v.current_slice == start - 2
    assert (rng1[0][1] - rng1[0][0]) < (rng0[0][1] - rng0[0][0])
    one = sorted(demo["nps"].iterdir())[0]
    from imquest.image import load_image
    p.set_image(load_image(str(one), whole_series=False))       # a single image: the wheel zooms
    for _ in range(2):
        QApplication.processEvents()
    r0 = p.viewer.view.viewRange()
    _wheel(p.viewer, 120)
    assert (p.viewer.view.viewRange()[0][1] - p.viewer.view.viewRange()[0][0]) < (r0[0][1] - r0[0][0])


def test_dicom_overlay(window, demo):
    p = window.panels[0]
    p.load_path(str(demo["nps"]))
    p.load_paths([str(demo["nps_repeat"])], append=True)
    p.viewer.set_slice(2)
    o = {k: lab.text() for k, lab in p.viewer.overlay.items()}
    assert o["tl"].startswith("demo NPS (uniform)") and "Series 1 (1 of 2)" in o["tl"] and "2026-12-16" in o["tl"]
    assert "imquest synthetic demo" in o["tr"] and "120 kV · 220 mA · 110 mAs" in o["tr"]   # slice 3's values
    assert "CTDIvol 8.80 mGy" in o["tr"] and "Kernel STANDARD" in o["tr"]
    assert o["bl"].startswith("Slice 3 / 8 · z -3.75 mm") and "FOV 358.4 mm" in o["bl"]
    assert o["br"] == "W 120  L 0"
    p.level.setValue(40)
    assert p.viewer.overlay["br"].text() == "W 120  L 40"
    p.viewer.set_slice(9)
    assert "Series 3 (2 of 2)" in p.viewer.overlay["tl"].text()           # the repeat's DICOM series number
    assert all(not lab.isHidden() for lab in p.viewer.overlay.values())
    window.overlay_action.setChecked(False)                       # View ▸ Show DICOM information
    assert all(lab.isHidden() for lab in p.viewer.overlay.values()) and window.settings.value("overlay") in (False, "false")
    window.overlay_action.setChecked(True)
    assert not p.viewer.overlay["tl"].isHidden()


def test_several_ttf_rois(window, demo, tmp_path):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_modules import _two_rods
    d, bright, dark = _two_rods(tmp_path)
    p = window.panels[1]
    p.load_path(str(d))
    assert p.roi_list.isVisibleTo(p) and p.module.roi_kind.value == "circles"
    p._double_clicked(bright[0] + 1, bright[1] - 1)
    p._double_clicked(dark[0] - 1, dark[1] + 2)
    assert [c.name for c in p._circles] == ["Rod 1", "Rod 2"] and p._circles[0].color != p._circles[1].color
    assert [p.roi_list.item(i).text() for i in range(2)] == ["Rod 1", "Rod 2"] and "2 ROIs" in p.roi_count.text()
    p.rename_circle(1, "Air")
    assert p._circles[1].name == "Air" and p._circles[1].label.toPlainText() == "Air"
    res = p.run()
    assert res is not None and [g.name for g in res.groups] == ["Rod 1", "Air"]
    t = p.table
    assert t.columnCount() == 4 and [t.horizontalHeaderItem(j).text() for j in range(4)] == ["Quantity", "Rod 1", "Air", "Unit"]
    rows = {t.item(i, 0).text(): i for i in range(t.rowCount())}
    assert float(t.item(rows["Contrast"], 2).text()) == pytest.approx(-1000, rel=0.02)
    assert float(t.item(rows["Contrast"], 1).text()) == pytest.approx(120, rel=0.03)
    assert t.columnSpan(rows["Pixel size"], 1) == 2                 # shared rows span the ROI columns
    assert [(c.geometry()[0], c.geometry()[1]) for c in p._circles] == [pytest.approx(bright, abs=0.1),
                                                                         pytest.approx(dark, abs=0.1)]
    legend = [item[1].text for item in p.plot_item.legend.items]
    assert legend[:2] == ["Rod 1", "Air"]
    curves = [it for it in p.plot_item.listDataItems() if it.opts["pen"] is not None]
    assert curves[1].opts["pen"].color().name() == p._circles[1].color
    p.rename_circle(0, "Polystyrene")                              # renaming updates table and legend
    assert t.horizontalHeaderItem(1).text() == "Polystyrene"
    assert [item[1].text for item in p.plot_item.legend.items][0] == "Polystyrene"
    p.copy_values()
    assert QApplication.clipboard().text().splitlines()[0] == "Quantity\tPolystyrene\tAir\tUnit"
    assert p.export_to(str(tmp_path / "multi.csv"))
    assert (tmp_path / "multi.csv").read_text().splitlines()[0] == "f,Polystyrene,Air"
    p.roi_list.setCurrentRow(1)
    p.remove_selected_circle()                                     # removing an ROI clears the result
    assert len(p._circles) == 1 and p.result is None and t.columnCount() == 3
    p._double_clicked(dark[0], dark[1])
    assert p._circles[1].name == "Rod 1" and p._circles[1].color == "#1fb5e8"       # lowest free name, freed colour
    p.clear_rois()
    assert p._circles == [] and p.roi_list.count() == 0



def test_nps_zero_padding_parameter(window, demo):
    from PySide6.QtWidgets import QSpinBox
    p = window.panels[0]
    p.load_path(str(demo["nps"]))
    w = p.form.widget("zero_pad")
    assert isinstance(w, QSpinBox) and w.value() == 256 and w.unit_label == "px" and not p.form.is_advanced("zero_pad")
    p._double_clicked(200, 200)
    w.setValue(32)                                                # smaller than the 64 px ROI
    assert p.run() is None and "at least the ROI size" in p.banner.text()
    w.setValue(128)
    res = p.run()
    assert res is not None and res.data.nps_2d.shape == (128, 128)



def test_series_chooser_selects_all_by_default(qapp, demo, tmp_path):
    import shutil
    from imquest.io import scan_series
    from imquest.qt.panel import SeriesChooser
    both = tmp_path / "both"
    shutil.copytree(demo["nps"], both / "a")
    shutil.copytree(demo["nps_repeat"], both / "b")
    series = scan_series(both)
    dlg = SeriesChooser(series)
    assert dlg.uids() == [s.uid for s in series]                  # every series ticked
    dlg.list.item(0).setCheckState(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.CheckState.Unchecked)
    assert dlg.uids() == [series[1].uid]


def test_dprime_task_tab(window, demo, tmp_path):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_modules import _two_rods
    from imquest.ttf import TTF
    d, bright, dark = _two_rods(tmp_path)
    dp = window.dprime
    assert window.tabs.widget(window.tabs.count() - 1) is dp
    assert not dp.banner.isHidden() and "No TTFs" in dp.banner.text()
    # menu actions are harmless on the d′ tab
    window.tabs.setCurrentWidget(dp)
    window._on_panel(lambda p: p.run())
    # a TTF measurement with two ROIs adds two TTFs, ticked, with their measured contrasts
    p = window.panels[1]
    p.load_path(str(d))
    p._double_clicked(*bright)
    p._double_clicked(*dark)
    p.rename_circle(1, "Air")
    p.run()
    assert [e.name for e in window.store.ttfs] == ["Rod 1", "Air"]
    assert dp.ttf_table.rowCount() == 2 and "NPS" in dp.banner.text() and not dp.banner.text().startswith("✖")
    tasks = dp.tasks()
    assert [t.contrast for _, t in tasks] == pytest.approx([e.ttf.contrast for e in window.store.ttfs])
    assert tasks[1][1].contrast == pytest.approx(-1000, rel=0.02)
    assert dp.task_table.rowCount() == 2
    # frequency axes read 0–0.7 mm⁻¹, not 0–700 with a hidden "m" prefix
    assert p.plot_item.getAxis("bottom").autoSIPrefixScale == 1.0
    # defaults: 5 mm rect, 0.05 mm pixels, grid matched to the NPS
    t = tasks[0][1]
    assert (t.diameter, t.profile, t.pixel_size, t.grid_size) == (5.0, "rect", 0.05, None)
    assert dp.form.widget("grid_size").specialValueText() == "Match NPS"
    # n is only editable for the designer profile
    assert not dp.form.widget("n").isEnabled()
    dp.form.widget("profile").setCurrentText("designer")
    assert dp.form.widget("n").isEnabled()
    dp.form.widget("n").setValue(2.0)
    t = dp.tasks()[0][1]
    assert t.profile == "designer" and t.n == 2.0 and t.fwhm == pytest.approx(5 * np.sqrt(1 - 0.5 ** 0.5))
    # contrast override, untick, reset
    a, b = (e.id for e in window.store.ttfs)
    dp.set_contrast(a, 20.0)
    assert dp.tasks()[0][1].contrast == 20.0
    dp.set_used(b, False)
    assert [e.id for e, _ in dp.tasks()] == [a]
    dp.reset_contrasts()
    assert dp.tasks()[0][1].contrast == pytest.approx(window.store.ttfs[0].ttf.contrast)
    # an impossible grid shows an error instead of plots
    dp.form.widget("grid_size").setValue(50)                 # 50 × 0.05 mm = 2.5 mm < 5 mm task
    assert not dp.banner.isHidden() and dp.banner.text().startswith("✖")
    dp.form.widget("grid_size").setValue(0)
    assert not dp.banner.text().startswith("✖")
    # a saved TTF loads from file, keeping its name; a bad file shows an error
    path = tmp_path / "saved.npz"
    window.store.ttfs[0].ttf.save(path)
    assert dp.load_ttf_file(str(path))
    e = window.store.ttfs[-1]
    assert e.source == "file" and e.name == "Rod 1" and isinstance(e.ttf, TTF)
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip")
    assert not dp.load_ttf_file(str(bad)) and "Could not load" in dp.banner.text()
    # remove
    dp.ttf_table.setCurrentCell(2, 1)
    dp.remove_selected()
    assert len(window.store.ttfs) == 2 and dp.ttf_table.rowCount() == 2


def test_dprime_with_nps(window, demo, tmp_path):
    from imquest.dprime import dprime
    dp = window.dprime
    n = window.panels[0]
    assert n.load_path(str(demo["nps"]))
    n._double_clicked(256, 256)
    n.run()
    assert [e.name for e in window.store.npss] == ["NPS 1"] and dp.nps_table.rowCount() == 1
    t = window.panels[1]
    t.load_path(str(demo["ttf"]))
    t._double_clicked(258, 249)
    t.run()
    assert dp.result_table.rowCount() == 1 and dp.banner.isHidden()
    e, ne, task, r = dp.results[0]
    assert r.dprime == pytest.approx(dprime(task, e.ttf, ne.nps).dprime)
    assert float(dp.result_table.item(0, 5).text()) == pytest.approx(r.dprime, abs=0.006)
    assert r.grid == ne.nps.nps_2d.shape
    # d′ scales with contrast and roughly with task diameter
    d0 = r.dprime
    dp.set_contrast(e.id, 2 * task.contrast)
    assert dp.results[0][3].dprime == pytest.approx(2 * d0, rel=1e-3)   # box rounds to 0.1 HU
    dp.reset_contrasts()
    dp.form.widget("diameter").setValue(10.0)
    assert dp.results[0][3].dprime > 1.5 * d0
    dp.form.widget("diameter").setValue(5.0)
    assert not hasattr(dp, "spectrum_plot") and not hasattr(dp, "nps_plot")
    # every TTF × NPS: a second NPS (renamed) gives two rows
    n.run()
    assert len(window.store.npss) == 2
    dp.nps_table.item(1, 1).setText("Repeat")
    assert window.store.npss[1].name == "Repeat"
    assert [(a.name, b.name) for a, b, *_ in dp.results] == [(e.name, "NPS 1"), (e.name, "Repeat")]
    dp.set_nps_used(window.store.npss[0].id, False)
    assert dp.result_table.rowCount() == 1
    # export, then save/load an NPS file round trip into the list
    assert dp.export_to(str(tmp_path / "d.csv"))
    lines = (tmp_path / "d.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[0].endswith("d'")
    ne.nps.save(tmp_path / "n.npz")
    assert dp.load_nps_file(str(tmp_path / "n.npz"))
    assert window.store.npss[-1].source == "file" and dp.result_table.rowCount() == 2
    dp.nps_table.setCurrentCell(2, 1)
    dp.remove_selected_nps()
    assert len(window.store.npss) == 2


def test_dprime_observer_controls(window, demo, tmp_path):
    dp = window.dprime
    n = window.panels[0]
    n.load_path(str(demo["nps"]))
    n._double_clicked(256, 256)
    n.run()
    t = window.panels[1]
    t.load_path(str(demo["ttf"]))
    t._double_clicked(258, 249)
    t.run()
    npw = dp.results[0][3].dprime
    assert dp.results[0][3].observer == "NPW" and dp.eye_box.isHidden()
    dp.set_observer("NPWE")
    assert not dp.eye_box.isHidden()
    assert dp.eye_combo.currentData() == "eckstein"
    # preset constants are shown read-only
    assert [dp.eye_spins[k].value() for k in "nca"] == [1.5, 0.98, 0.68]
    assert not any(sp.isEnabled() for sp in dp.eye_spins.values())
    assert "NPWE observer (Eckstein 2003" in dp.summary.text()
    assert "ρ<sup>1.5</sup>" in dp.equation.text() and "0.98" in dp.equation.text()
    assert dp.peak_label.text() == "Peak: 3.30 cycles/degree"
    assert all(sp.suffix() == "" for sp in dp.view_spins.values()) and dp.view_spins["distance"].unit_label == "mm"
    r = dp.results[0][3]
    assert r.observer == "NPWE" and r.dprime < npw and dp.result_table.item(0, 4).text() == "NPWE"
    # switching preset updates the displayed constants and d′
    dp.set_observer(eye_model="saunders")
    assert dp.eye_spins["c"].value() == pytest.approx(0.8590, abs=1e-4)
    assert "4.00 cycles/degree" in dp.peak_label.text()
    assert dp.results[0][3].dprime != pytest.approx(r.dprime)
    # custom unlocks n, c, a and keeps the current values as a starting point
    dp.set_observer(eye_model="custom")
    assert all(sp.isEnabled() for sp in dp.eye_spins.values())
    assert dp.eye_spins["c"].value() == pytest.approx(0.8590, abs=1e-4)
    dp.set_observer(n=2.0, c=1.0, a=1.0)
    assert dp.observer_params().constants() == (2.0, 1.0, 1.0)
    assert "2.00 cycles/degree" in dp.peak_label.text()
    # back to a preset restores its constants; viewing settings change d′
    dp.set_observer(eye_model="eckstein")
    assert dp.eye_spins["n"].value() == 1.5 and not dp.eye_spins["n"].isEnabled()
    before = dp.results[0][3].dprime
    dp.set_observer(distance=1000.0)
    assert dp.results[0][3].dprime != pytest.approx(before)
    # export carries the eye-filter settings
    assert dp.export_to(str(tmp_path / "d.csv"))
    head, row = (tmp_path / "d.csv").read_text(encoding="utf-8").splitlines()
    assert "eye filter" in head and "Eckstein 2003" in row and ",1000," in row


def test_no_units_inside_entry_boxes(window):
    """Units are labels beside entry boxes; numeric boxes are compact."""
    from PySide6.QtWidgets import QAbstractSpinBox
    window.show()
    boxes = window.findChildren(QAbstractSpinBox)
    assert boxes
    for b in boxes:
        assert not getattr(b, "suffix", lambda: "")(), b.objectName()
        assert b.maximumWidth() <= 200, (b.objectName(), b.maximumWidth())
