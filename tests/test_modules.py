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
    assert get("ttf").roi_kind is ROIKind.CIRCLES and get("nps").roi_kind is ROIKind.RECTS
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
    assert not any("pixel" in f for f in m.Params.model_fields)          # pixel size comes from the header
    assert m.new_roi(img, p, 120, 120) == (88, 88, 64, 64)               # centred on the click
    assert m.new_roi(img, p, 2, 2) == (0, 0, 64, 64)                     # clamped inside the image
    big = p.model_copy(update={"roi_size": 600})
    assert m.new_roi(img, big, 200, 200) is None
    res = m.run(img, [m.new_roi(img, p, x, y) for x, y in ((120, 120), (380, 120), (120, 380))], p)
    vals = {v.label: v for v in res.values}
    assert vals["Noise (pixel SD)"].value == pytest.approx(demo["truth"]["nps_noise_HU"], rel=0.05)
    assert vals["Number of ROIs"].value == 3
    assert vals["ROI samples (ROIs × slices)"].value == "24 (TG-233 target: 100)"   # all slices by default
    assert vals["Slices used"].value == "8 (1–8 of 8)" and vals["z range"].value == "-8.75 to 8.75"
    one = m.run(img, [m.new_roi(img, p, 120, 120)], p, (2, 2))
    v1 = {v.label: v for v in one.values}
    assert v1["ROI samples (ROIs × slices)"].value == "1 (TG-233 target: 100)"
    assert v1["Slices used"].value == "1 (3 of 8)" and one.data.slices == (2,)
    two = m.run(img, [m.new_roi(img, p, 120, 120)], p, [0, 1, 2, 6])         # an explicit index list
    assert {v.label: v for v in two.values}["Slices used"].value == "4 of 8 (1–3, 7)"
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
    assert (res.rois[0].cx, res.rois[0].cy) == pytest.approx(truth["rod_center_px"], abs=0.1)   # refined centre
    assert res.rois[0].name == "Rod 1" and res.groups == []                   # one ROI: a plain table
    assert v["Rod mean"].value == pytest.approx(120, abs=3) and v["Background mean"].value == pytest.approx(0, abs=2)
    assert [pl.name for pl in res.extra_plots] == ["ESF", "LSF"]
    assert [s.label for s in res.plot.series if s.kind == "line"] == ["TTF"]  # no undenoised curve
    assert "ttf_unsmoothed" not in res.data.stats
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
    assert not any("pixel" in f for f in m.Params.model_fields)


def test_module_export(demo, tmp_path):
    m, img = get("nps"), load_image(str(demo["nps"]))
    p = m.default_params(img)
    res = m.run(img, [m.new_roi(img, p, 200, 200)], p)
    m.export(res, tmp_path / "n.csv")
    m.export(res, tmp_path / "n.npz")
    assert (tmp_path / "n.csv").read_text().startswith("f,NPS")
    with pytest.raises(ValueError):
        m.export(ModuleResult(values=[]), tmp_path / "x.csv")



# ------------------------------------------------------------------ several series
def _series(tmp_path, name, n=3, size=32, psize=1.0, value=0.0, thickness=1.0, **extra):
    from imquest.demo import write_dicom_slice
    from pydicom.uid import generate_uid
    d = tmp_path / name
    d.mkdir()
    uid = generate_uid()
    for i in range(n):
        write_dicom_slice(d / f"{i}.dcm", np.full((size, size), value + i), psize, series_uid=uid, z=float(i),
                          description=name, thickness=thickness, extra=extra)
    return d


def test_append_series_and_remove(tmp_path):
    a = load_image(str(_series(tmp_path, "a", ConvolutionKernel="B30f", KVP=120, Exposure=100)))
    b = load_image(str(_series(tmp_path, "b", n=2, value=100, ConvolutionKernel="B30f", KVP=120, Exposure=100)))
    ab, warnings = a.append(b)
    assert warnings == [] and ab.n_series == 2 and ab.n_slices == 5
    assert [(s.start, s.n) for s in ab.segments] == [(0, 3), (3, 2)]
    assert ab.series_labels().tolist() == [0, 0, 0, 1, 1] and ab.series_of(4) == 1
    assert ab.segments[0].acquisition["kernel"] == "B30f" and ab.segments[0].acquisition["kvp"] == 120
    assert ab.slice(3)[0, 0] == pytest.approx(100.0)
    assert ab.resolve([4, 0, 0]).tolist() == [0, 4] and ab.resolve((1, 3)).tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="outside"):
        ab.resolve([5])
    with pytest.raises(ValueError, match="already loaded"):
        ab.append(b)
    only_b = ab.without_series(0)
    assert only_b.n_slices == 2 and only_b.segments[0].start == 0 and only_b.slice(0)[0, 0] == pytest.approx(100)
    with pytest.raises(ValueError, match="only series"):
        only_b.without_series(0)


def test_append_rejects_incompatible_and_warns_on_differences(tmp_path):
    a = load_image(str(_series(tmp_path, "a", ConvolutionKernel="B30f", Exposure=100)))
    with pytest.raises(ValueError, match="image sizes"):
        a.append(load_image(str(_series(tmp_path, "small", size=16))))
    with pytest.raises(ValueError, match="pixel sizes"):
        a.append(load_image(str(_series(tmp_path, "coarse", psize=1.5))))
    other = load_image(str(_series(tmp_path, "c", thickness=2.0, ConvolutionKernel="B70f", Exposure=200)))
    _, warnings = a.append(other)
    text = " ".join(warnings)
    assert "reconstruction kernel" in text and "slice thickness" in text and "exposures" in text


def test_load_several_series_at_once(tmp_path):
    from imquest.io import scan_series
    root = tmp_path / "both"
    root.mkdir()
    _series(root, "a")
    _series(root, "b", n=2)
    uids = [s.uid for s in scan_series(root)]
    img = load_image(str(root), uids)
    assert img.n_series == 2 and img.n_slices == 5


def test_slice_values_for_several_series(tmp_path):
    from imquest.modules.base import slice_values
    a = load_image(str(_series(tmp_path, "a", n=4)))
    ab, _ = a.append(load_image(str(_series(tmp_path, "b", n=3))))
    rows = {v.label: v.text() for v in slice_values(ab, [1, 2, 4, 5, 6])}
    assert rows["Slices used"] == "5 (from 2 series)"
    assert rows["Series 1: a"].startswith("2 (2–3 of 4)") and rows["Series 2: b"].startswith("3 (1–3 of 3)")
    rows = {v.label: v.text() for v in slice_values(ab, [4])}
    assert rows["Slices used"] == "1 (from 1 series)" and "Series 1: a" not in rows


def test_pooling_repeat_scans(demo):
    """Repeat scans pool in NPS and TTF; the TTF finds the rod again after the phantom was moved."""
    nps_m, ttf_m = get("nps"), get("ttf")
    n, _ = load_image(str(demo["nps"])).append(load_image(str(demo["nps_repeat"])))
    p = nps_m.default_params(n)
    rois = [nps_m.new_roi(n, p, x, y) for x, y in ((120, 120), (380, 120), (120, 380), (380, 380))]
    res = nps_m.run(n, rois, p)
    assert res.data.stats["n_rois"] == 4 * 16
    assert res.data.noise == pytest.approx(demo["truth"]["nps_noise_HU"], rel=0.03)
    assert nps_m.run(n, rois, p, list(range(8, 16))).data.stats["n_rois"] == 32       # repeat scan only

    t, _ = load_image(str(demo["ttf"])).append(load_image(str(demo["ttf_repeat"])))
    p = ttf_m.default_params(t)
    res = ttf_m.run(t, ttf_m.new_roi(t, p, 258, 249), p)
    st, truth = res.data.stats, demo["truth"]
    centres = np.array(st["centers"])
    assert centres[:8] == pytest.approx(np.tile(truth["rod_center_px"], (8, 1)), abs=0.1)
    assert centres[8:] == pytest.approx(np.tile(truth["rod_center_px_repeat"], (8, 1)), abs=0.1)
    assert st["center_jitter_px"] < 0.1 and res.warnings == []          # variation measured within each scan
    assert res.data.f50 == pytest.approx(truth["f50_expected"], rel=0.03)
    assert (res.slice_rois[12][0].cx, res.slice_rois[12][0].cy) == pytest.approx(truth["rod_center_px_repeat"],
                                                                                abs=0.1)
    mean = ttf_m.run(t, ttf_m.new_roi(t, p, 258, 249), p.model_copy(update={"center_mode": "mean"}))
    assert len({tuple(np.round(c, 6)) for c in mean.data.stats["centers"]}) == 2     # one centre per series
    assert mean.data.f50 == pytest.approx(truth["f50_expected"], rel=0.03)



# ------------------------------------------------------------------ several TTF ROIs
def _two_rods(tmp_path, n=3):
    """A water background with a bright rod (+120 HU) and a dark rod (-1000 HU, air)."""
    from imquest.demo import _rod_patch, write_dicom_slice
    rng = np.random.default_rng(5)
    d = tmp_path / "rods"
    d.mkdir()
    bright, dark = (150.3, 160.6), (350.2, 340.7)
    for i in range(n):
        img = rng.normal(0, 5, (512, 512))
        for (cx, cy), c in ((bright, 120.0), (dark, -1000.0)):
            patch, x0, y0 = _rod_patch(cx, cy, 0.7, 12.7, 0.6, c)
            img[y0:y0 + patch.shape[0], x0:x0 + patch.shape[1]] += patch
        write_dicom_slice(d / f"{i}.dcm", img, 0.7, series_uid="1.2.77", z=float(i), description="two rods")
    return d, bright, dark


def test_ttf_negative_contrast_for_a_dark_rod(tmp_path):
    from imquest.modules import CircleROI
    d, bright, dark = _two_rods(tmp_path)
    img, m = load_image(str(d)), get("ttf")
    p = m.default_params(img)
    res = m.run(img, [CircleROI(dark[0] - 2, dark[1] + 2, 36.3, "Air")], p)
    v = {x.label: x.value for x in res.values}
    assert v["Contrast"] == pytest.approx(-1000, rel=0.02) and res.data.contrast < 0
    assert v["Rod mean"] == pytest.approx(-1000, abs=20)
    assert v["f50"] == pytest.approx(np.sqrt(np.log(2) / (2 * np.pi**2)) / 0.6, rel=0.03)
    assert v["CNR (per slice)"] > 0 and res.warnings == []


def test_ttf_several_rois(tmp_path):
    from imquest.modules import CircleROI
    d, bright, dark = _two_rods(tmp_path)
    img, m = load_image(str(d)), get("ttf")
    p = m.default_params(img)
    rois = [CircleROI(bright[0] + 1, bright[1] - 2, 36.3, "Poly"), (dark[0], dark[1], 36.3)]
    res = m.run(img, rois, p)
    assert [g.name for g in res.groups] == ["Poly", "Rod 2"] and [g.roi_index for g in res.groups] == [0, 1]
    contrast = [{v.label: v.value for v in g.values}["Contrast"] for g in res.groups]
    assert contrast[0] == pytest.approx(120, rel=0.03) and contrast[1] == pytest.approx(-1000, rel=0.02)
    assert res.data is res.groups[0].data
    assert {v.label for v in res.values} >= {"Rod diameter (nominal)", "Pixel size", "Slices used"}
    assert [s.group for s in res.plot.series if s.kind == "line"] == [0, 1]
    assert [s.label for s in res.plot.series if s.kind == "line"] == ["Poly", "Rod 2"]
    assert [(r.cx, r.cy) for r in res.rois] == [pytest.approx(bright, abs=0.1), pytest.approx(dark, abs=0.1)]
    json.dumps(res.to_dict())
    # export: a CSV with a column per ROI, or one npz per ROI
    out = m.export(res, tmp_path / "ttf.csv")
    assert (tmp_path / "ttf.csv").read_text().splitlines()[0] == "f,Poly,Rod 2" and len(out) == 1
    files = m.export(res, tmp_path / "ttf.npz")
    assert sorted(f.rsplit("/", 1)[-1] for f in files) == ["ttf_Poly.npz", "ttf_Rod_2.npz"]
    from imquest import TTF
    assert TTF.load(files[1]).contrast == pytest.approx(-1000, rel=0.02)
    # one bad ROI does not stop the others; warnings name the ROI
    bad = m.run(img, rois + [CircleROI(10, 10, 36.3, "Edge")], p)
    assert [g.name for g in bad.groups] == ["Poly", "Rod 2"] and bad.warnings[0].startswith("Edge:")
    nothing = m.run(img, rois + [CircleROI(256, 80, 36.3, "Water")], p)
    assert any(w.startswith("Water: No rod was found") for w in nothing.warnings)
    with pytest.raises(ValueError, match="inside the image"):
        m.run(img, [CircleROI(10, 10, 36.3, "Edge")], p)


def test_pixel_size_comes_from_the_dicom_header(tmp_path):
    """Both modules use the image's pixel spacing; it is not a parameter."""
    from imquest.demo import write_dicom_slice
    d = tmp_path / "fine"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i in range(4):
        write_dicom_slice(d / f"{i}.dcm", rng.normal(0, 10, (128, 128)), 0.5, series_uid="1.2.5", z=float(i))
    img = load_image(str(d))
    m = get("nps")
    res = m.run(img, [(0, 0, 64, 64), (64, 64, 64, 64)], m.default_params(img))
    v = {x.label: x.text() for x in res.values}
    assert v["Pixel size"] == "0.5×0.5" and v["Nyquist frequency"] == "1.000"
    assert res.data.nps.mean() == pytest.approx(100 * 0.5 * 0.5, rel=0.1)   # white noise: sigma^2 * px * py



def test_nps_module_zero_padding(demo):
    m, img = get("nps"), load_image(str(demo["nps"]))
    p = m.default_params(img)
    assert p.zero_pad == 256 and "zero_pad" in m.Params.model_fields
    res = m.run(img, [m.new_roi(img, p, 200, 200)], p)
    v = {x.label: x.text() for x in res.values}
    assert v["Zero padding"] == "256×256" and v["Frequency step"] == f"{1 / (256 * 0.7):.4f}"
    assert v["Background removal"] == "2nd-order surface per ROI"
    big = p.model_copy(update={"roi_size": 256})
    same = m.run(img, [m.new_roi(img, big, 256, 256)], big)
    assert {x.label: x.text() for x in same.values}["Zero padding"] == "none (= ROI size)"
    with pytest.raises(ValueError, match="at least the ROI size"):
        m.run(img, [m.new_roi(img, big, 256, 256)], p.model_copy(update={"roi_size": 256, "zero_pad": 128}))
