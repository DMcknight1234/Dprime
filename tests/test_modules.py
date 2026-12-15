import json

import numpy as np
import pytest
from pydantic import ValidationError

from imquest.demo import write_demo_dicoms
from imquest.image import LoadedImage, auto_window, load_image, load_single_image
from imquest.io import MultipleSeriesError, load_ct_series, scan_series
from imquest.modules import AnalysisModule, ROIKind, discover, get
from imquest.modules.base import ModuleResult, Value


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return write_demo_dicoms(tmp_path_factory.mktemp("demo"))


def first_file(folder):
    return sorted(folder.iterdir())[0]


def test_load_series_and_single_image(demo):
    img = load_image(str(demo["nps"]))                    # a folder
    assert img.n_slices == 8 and img.shape == (512, 512) and img.psize == (0.7, 0.7)
    assert np.all(np.diff(img.positions) > 0) and img.slice_spacing == pytest.approx(2.5)
    assert load_image(str(first_file(demo["nps"]))).n_slices == 8        # one file -> its whole series
    one = load_image(str(first_file(demo["nps"])), whole_series=False)
    assert one.n_slices == 1
    files = sorted(demo["nps"].iterdir())[:3]
    assert load_image([str(f) for f in files]).n_slices == 3           # an explicit file list
    img = load_single_image(str(first_file(demo["nps"])))
    assert img.window == (0.0, 120.0)
    assert auto_window(img.slice(0), img.window) == (0.0, 120.0)
    lvl, wid = auto_window(img.slice(0))                 # percentile fallback
    assert wid > 0 and abs(lvl) < 30


def test_multiple_series_are_reported_and_selectable(tmp_path, demo):
    from imquest.demo import write_dicom_slice
    for i in range(3):
        write_dicom_slice(tmp_path / f"a{i}.dcm", np.full((8, 8), 10.0), 1.0, series_uid="1.2.3.1", z=float(i),
                          description="series A")
    write_dicom_slice(tmp_path / "b0.dcm", np.zeros((16, 16)), 1.0, series_uid="1.2.3.2", description="series B")
    (tmp_path / "notes.txt").write_text("not dicom")
    found = scan_series(tmp_path)
    assert [(s.description, s.n, s.cols) for s in found] == [("series A", 3, 8), ("series B", 1, 16)]
    with pytest.raises(MultipleSeriesError) as exc:
        load_image(str(tmp_path))
    assert len(exc.value.series) == 2
    assert load_image(str(tmp_path), "1.2.3.1").n_slices == 3
    with pytest.raises(ValueError, match="not found"):
        load_image(str(tmp_path), "9.9.9")


def test_mixed_sizes_and_progress(tmp_path):
    from imquest.demo import write_dicom_slice
    write_dicom_slice(tmp_path / "a.dcm", np.zeros((8, 8)), 1.0, series_uid="1.2.3", z=0.0)
    write_dicom_slice(tmp_path / "b.dcm", np.zeros((16, 16)), 1.0, series_uid="1.2.3", z=1.0)
    with pytest.raises(ValueError, match="different sizes"):
        load_ct_series(tmp_path)
    calls = []
    write_dicom_slice(tmp_path / "b.dcm", np.zeros((8, 8)), 1.0, series_uid="1.2.3", z=1.0)
    load_ct_series(tmp_path, progress=lambda d, t, s: calls.append((d, t, s)))
    assert calls[-1] == (2, 2, "Loading images…") and any(s.startswith("Reading") for *_, s in calls)

    class Stop(Exception):
        pass

    def cancel(d, t, s):
        raise Stop
    with pytest.raises(Stop):                               # a progress callback can cancel loading
        load_ct_series(tmp_path, progress=cancel)


def test_slice_range_validation():
    img = LoadedImage(volume=np.zeros((5, 4, 4)), psize=(1, 1), path="", series_uid="", slice_thickness=1)
    assert img.check_range(None) == (0, 4) and img.stack((1, 2)).shape == (2, 4, 4)
    with pytest.raises(ValueError, match="outside"):
        img.check_range((0, 5))
    with pytest.raises(ValueError, match="after"):
        img.check_range((3, 1))
    assert LoadedImage(volume=np.zeros((4, 4)), psize=(1, 1), path="", series_uid="",
                       slice_thickness=1).n_slices == 1


def test_load_single_image_rejects_series(tmp_path):
    from imquest.demo import write_dicom_slice
    for i in range(2):
        write_dicom_slice(tmp_path / f"{i}.dcm", np.zeros((8, 8)), 1.0, series_uid="1.2.3", z=float(i))
    with pytest.raises(ValueError, match="single-frame"):
        load_single_image(str(tmp_path))


def test_registry_discovers_builtin_modules():
    mods = discover()
    assert [m.name for m in mods][:2] == ["nps", "ttf"]
    assert get("ttf").roi_kind is ROIKind.CIRCLE and get("nps").roi_kind is ROIKind.RECTS
    with pytest.raises(KeyError):
        get("nope")


def test_registry_picks_up_entry_point_plugins(monkeypatch):
    class Dummy(AnalysisModule):
        name, title, roi_kind = "dummy", "Dummy", ROIKind.CIRCLE
        Params = get("ttf").Params

        def new_roi(self, image, params, x, y): return None
        def run(self, image, rois, params, slices=None): return ModuleResult(values=[Value("x", 1)])

    class EP:
        name = "dummy"
        def load(self): return Dummy

    class Broken:
        name = "broken"
        def load(self): raise ImportError("boom")

    from imquest.modules import registry
    monkeypatch.setattr(registry, "entry_points", lambda group: [EP(), Broken()])
    with pytest.warns(UserWarning, match="broken"):
        names = [m.name for m in registry.discover()]
    assert names == ["nps", "ttf", "dummy"]


def test_nps_module(demo):
    m, img = get("nps"), load_image(str(demo["nps"]))
    p = m.default_params(img)
    assert (p.pixel_size_x, p.pixel_size_y) == (0.7, 0.7)
    assert m.new_roi(img, p, 120, 120) == (88, 88, 64, 64)               # centred on the click
    assert m.new_roi(img, p, 2, 2) == (0, 0, 64, 64)                     # clamped inside the image
    big = p.model_copy(update={"roi_size": 600})
    assert m.new_roi(img, big, 200, 200) is None
    res = m.run(img, [m.new_roi(img, p, x, y) for x, y in ((120, 120), (380, 120), (120, 380))], p)
    vals = {v.label: v for v in res.values}
    assert vals["Noise (pixel SD)"].value == pytest.approx(demo["truth"]["nps_noise_HU"], rel=0.05)
    assert vals["Number of ROIs"].value == 3
    assert vals["ROI samples (ROIs × slices)"].value == 3 * 8              # all slices by default
    assert vals["Slices used"].value == "8 (1–8 of 8)" and vals["z range"].value == "-8.75 to 8.75"
    one = m.run(img, [m.new_roi(img, p, 120, 120)], p, (2, 2))
    v1 = {v.label: v for v in one.values}
    assert v1["ROI samples (ROIs × slices)"].value == 1 and v1["Slices used"].value == "1 (3–3 of 8)"
    assert one.data.slices == (2, 2)
    with pytest.raises(ValueError, match="outside"):
        m.run(img, [m.new_roi(img, p, 120, 120)], p, (0, 8))
    assert res.plot.markers[0].label.startswith("fpeak")
    json.dumps(res.to_dict())                                            # web-ready
    with pytest.raises(ValueError, match="at least one ROI"):
        m.run(img, [], p)


def test_ttf_module(demo):
    m, img = get("ttf"), load_image(str(demo["ttf"]))
    p = m.default_params(img)
    assert p.rod_diameter == 25.4 and p.center_mode == "per slice"
    assert m.new_roi(img, p, 258, 249)[2] == pytest.approx(25.4 / 0.7)   # ROI radius = rod diameter
    assert m.new_roi(img, p, 30, 256)[2] == 30                           # shrunk to fit the image
    assert m.new_roi(img, p, 15, 256) is None                            # would not surround the rod
    res = m.run(img, m.new_roi(img, p, 258, 249), p)
    v = {x.label: x for x in res.values}
    truth = demo["truth"]
    assert v["Contrast"].value == pytest.approx(truth["rod_contrast_HU"], rel=0.03)
    assert v["Background noise (SD per slice)"].value == pytest.approx(truth["rod_noise_HU"], rel=0.15)
    assert v["f50"].value == pytest.approx(truth["f50_expected"], rel=0.05)    # 8 slices, CNR 20 each
    assert v["Edge radius"].value == pytest.approx(truth["rod_diameter_mm"] / 2, abs=0.1)
    assert v["Slices used"].value == "8 (1–8 of 8)" and res.data.stats["n_slices"] == 8
    assert v["Slices needed for CNR 15"].value == 1 and res.warnings == []
    assert res.rois[:2] == pytest.approx(truth["rod_center_px"], abs=0.1)     # mean refined centre
    assert [pl.name for pl in res.extra_plots] == ["ESF", "LSF"]
    assert any(s.label == "TTF without ESF/LSF denoising" for s in res.plot.series)
    json.dumps(res.to_dict())


def test_ttf_averaging_reduces_scatter(tmp_path):
    from imquest.demo import write_demo_dicoms
    m = get("ttf")
    f50 = {1: [], 8: []}
    for seed in range(4):
        d = write_demo_dicoms(tmp_path / str(seed), size=256, seed=seed)
        img = load_image(str(d["ttf"]))
        p = m.default_params(img)
        cx, cy = d["truth"]["rod_center_px"]
        roi = m.new_roi(img, p, round(cx), round(cy))
        for n, rng in ((1, (3, 3)), (8, None)):
            f50[n].append(m.run(img, roi, p, rng).data.f50)
    assert np.std(f50[8]) < np.std(f50[1])
    assert np.mean(f50[8]) == pytest.approx(d["truth"]["f50_expected"], rel=0.05)


def test_ttf_module_warnings(demo):
    m, img = get("ttf"), load_image(str(demo["ttf"]))
    p = m.default_params(img)
    roi = m.new_roi(img, p, 258, 249)
    wrong = m.run(img, roi, p.model_copy(update={"rod_diameter": 19.0}))      # wrong diameter
    assert any("check the rod diameter" in w for w in wrong.warnings)
    from imquest.image import LoadedImage
    noisy = LoadedImage(volume=img.volume[:1] + np.random.default_rng(0).normal(0, 20, img.shape),
                        psize=img.psize, path="", series_uid="", slice_thickness=2.5)
    low = m.run(noisy, roi, p)                                                  # CNR ~ 5.7 on one slice
    assert any("below 15" in w and "slices" in w for w in low.warnings)


def test_ttf_module_validation(demo):
    m, img = get("ttf"), load_image(str(demo["ttf"]))
    p = m.default_params(img)
    with pytest.raises(ValueError, match="double-click"):
        m.run(img, None, p)
    with pytest.raises(ValueError, match="inside the image"):
        m.run(img, (30.0, 256.0, 36.0), p)
    with pytest.raises(ValueError, match="ROI radius"):
        m.run(img, (258.0, 249.0, 20.0), p)
    with pytest.raises(ValidationError):
        m.Params(rod_diameter=0)
    with pytest.raises(ValidationError):
        m.Params(center_mode="median")
    with pytest.raises(ValidationError):
        m.Params(pixel_size=0)


def test_module_export(demo, tmp_path):
    m, img = get("nps"), load_image(str(demo["nps"]))
    p = m.default_params(img)
    res = m.run(img, [m.new_roi(img, p, 200, 200)], p)
    m.export(res, tmp_path / "n.csv")
    m.export(res, tmp_path / "n.npz")
    assert (tmp_path / "n.csv").read_text().startswith("f,NPS")
    with pytest.raises(ValueError):
        m.export(ModuleResult(values=[]), tmp_path / "x.csv")
