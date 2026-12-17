import json
import datetime

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from imquest import NPS, TTF, load_ct_series
from imquest.cli import main


def write_series(folder, n=4, size=16, spacing=(0.7, 0.8), thickness=2.0):
    folder.mkdir(parents=True, exist_ok=True)
    study, series = generate_uid(), generate_uid()
    for i in range(n):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study, series
        ds.Modality, ds.SeriesDescription = "CT", "synthetic"
        ds.Rows = ds.Columns = size
        ds.PixelSpacing = list(spacing)                       # row spacing, column spacing
        ds.SliceThickness = thickness
        ds.ImagePositionPatient = [0, 0, -2.0 * i]            # written in reverse z order
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.InstanceNumber = i + 1
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation, ds.SamplesPerPixel = 1, 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        raw = np.full((size, size), 1024 + 10 * i, dtype=np.int16)
        ds.PixelData = raw.tobytes()
        ds.save_as(folder / f"s{i:03d}.dcm", enforce_file_format=True)
    return series


def test_load_ct_series(tmp_path):
    uid = write_series(tmp_path / "ct")
    ct = load_ct_series(tmp_path / "ct")
    assert ct.volume.shape == (4, 16, 16)
    assert ct.series_uid == uid
    assert ct.psize == (0.8, 0.7)                  # (column spacing, row spacing)
    assert ct.slice_thickness == 2.0 and ct.slice_spacing == pytest.approx(2.0)
    assert np.all(np.diff(ct.positions) > 0)       # sorted by z
    # slice at z=-6 (written first) must be the lowest z -> HU 0 + 30
    assert ct.volume[0, 0, 0] == pytest.approx(30.0)
    vol, rng = ct.slice_range(-4, 0)
    assert rng == (1, 3) and vol.shape[0] == 3
    with pytest.raises(ValueError):
        ct.slice_range(100, 200)


def test_load_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ct_series(tmp_path)


def test_save_load_roundtrip(tmp_path):
    f = np.linspace(0, 2, 50)
    ttf = TTF(f=f, ttf=np.exp(-f), contrast=90.0, psize=0.5, slice_thickness=1.0,
              series_uid="1.2.3", stats={"f10": 1.0, "noise": 3.0})
    ttf.save(tmp_path / "t.npz")
    t2 = TTF.load(tmp_path / "t.npz")
    np.testing.assert_allclose(t2.ttf, ttf.ttf)
    assert t2.series_uid == "1.2.3" and t2.noise == 3.0 and t2.contrast == 90.0

    nps = NPS.from_radial(f, f * np.exp(-f), psize=0.5, series_uid="1.2.3")
    nps.save(tmp_path / "n.npz")
    n2 = NPS.load(tmp_path / "n.npz")
    assert n2.noise == pytest.approx(nps.noise) and n2.nps_2d is None
    nps.to_csv(tmp_path / "n.csv"); ttf.to_csv(tmp_path / "t.csv")
    assert TTF.from_csv(tmp_path / "t.csv").f[-1] == pytest.approx(2.0)


def test_cli_end_to_end(tmp_path, capsys):
    f = np.linspace(0, 4, 200)
    TTF(f=f, ttf=np.exp(-(f / 1.5) ** 2), contrast=100, psize=0.5).save(tmp_path / "t.npz")
    NPS.from_radial(f, np.exp(-f), psize=0.5).save(tmp_path / "n.npz")
    assert main(["dprime", "--ttf", str(tmp_path / "t.npz"), "--nps", str(tmp_path / "n.npz"),
                 "--model", "NPWE"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["model"] == "NPWE" and out["dprime"] > 0


def test_cli_nps_and_ttf_from_dicom(tmp_path, capsys):
    write_series(tmp_path / "ct", n=3, size=64)
    assert main(["nps", str(tmp_path / "ct"), "--roi", "0,0,32,32", "--out", str(tmp_path / "n.npz")]) == 0
    assert "noise_HU" in json.loads(capsys.readouterr().out)


def test_cli_pools_several_folders(tmp_path, capsys):
    from imquest.demo import write_demo_dicoms
    d = write_demo_dicoms(tmp_path / "demo", size=256)
    rois = ["--roi", "20,20,64,64", "--roi", "160,160,64,64"]
    assert main(["nps", str(d["nps"]), str(d["nps_repeat"]), *rois, "--z-range=-5,5",
                 "--out", str(tmp_path / "n.npz")]) == 0
    assert json.loads(capsys.readouterr().out)["roi_samples"] == 2 * 4 * 2       # ROIs x slices in range x scans
    from imquest import NPS
    assert NPS.load(tmp_path / "n.npz").nps_2d.shape == (256, 256)                # default zero padding
    assert main(["nps", str(d["nps"]), *rois, "--zero-pad", "64", "--out", str(tmp_path / "m.npz")]) == 0
    assert NPS.load(tmp_path / "m.npz").nps_2d.shape == (64, 64)
    capsys.readouterr()
    cx, cy = d["truth"]["rod_center_px"]
    assert main(["ttf", str(d["ttf"]), str(d["ttf_repeat"]), "--center", f"{cx:.0f},{cy:.0f}",
                 "--rod-diameter", "25.4", "--out", str(tmp_path / "t.npz")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["f50"] == pytest.approx(d["truth"]["f50_expected"], rel=0.05)
