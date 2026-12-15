"""DICOM CT series loading."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom


@dataclass
class CTVolume:
    """A CT series as a ``(slices, rows, cols)`` HU volume."""

    volume: np.ndarray
    pixel_spacing: tuple[float, float]   # (px, py) = (column spacing, row spacing) in mm
    slice_thickness: float               # mm, from the DICOM header
    slice_spacing: float                 # mm, from slice positions (nan for one slice)
    series_uid: str
    positions: np.ndarray                # z position of each slice (mm)
    series_description: str = ""

    @property
    def psize(self) -> tuple[float, float]:
        return self.pixel_spacing

    def slice_range(self, start: float, stop: float) -> tuple[np.ndarray, tuple[int, int]]:
        """Sub-volume of slices whose z position lies in [start, stop] (mm)."""
        lo, hi = min(start, stop), max(start, stop)
        idx = np.nonzero((self.positions >= lo) & (self.positions <= hi))[0]
        if idx.size == 0:
            raise ValueError(f"no slices with z in [{lo}, {hi}] mm")
        return self.volume[idx], (int(idx[0]), int(idx[-1]))


def load_ct_series(path: str | Path, series_uid: str | None = None) -> CTVolume:
    """Read a directory (or list of files) of axial CT DICOM slices into HU."""
    path = Path(path)
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    datasets = []
    for f in files:
        try:
            ds = pydicom.dcmread(f, force=False)
        except Exception:
            continue
        if "PixelData" in ds:
            datasets.append(ds)
    if not datasets:
        raise FileNotFoundError(f"no DICOM images found under {path}")

    if series_uid is None:
        uids = {ds.SeriesInstanceUID for ds in datasets}
        if len(uids) > 1:
            raise ValueError(f"{len(uids)} series found; pass series_uid=... (one of {sorted(uids)})")
        series_uid = next(iter(uids))
    datasets = [ds for ds in datasets if ds.SeriesInstanceUID == series_uid]

    def z_of(ds) -> float:
        if "ImagePositionPatient" in ds:
            ipp = np.array(ds.ImagePositionPatient, float)
            if "ImageOrientationPatient" in ds:
                iop = np.array(ds.ImageOrientationPatient, float)
                return float(ipp @ np.cross(iop[:3], iop[3:]))
            return float(ipp[2])
        return float(getattr(ds, "InstanceNumber", 0))

    datasets.sort(key=z_of)
    positions = np.array([z_of(ds) for ds in datasets])
    slope = [float(getattr(ds, "RescaleSlope", 1.0)) for ds in datasets]
    icpt = [float(getattr(ds, "RescaleIntercept", 0.0)) for ds in datasets]
    vol = np.stack([ds.pixel_array.astype(np.float32) * s + b
                    for ds, s, b in zip(datasets, slope, icpt)])

    ds0 = datasets[0]
    py, px = (float(v) for v in ds0.PixelSpacing)     # DICOM order: row spacing, column spacing
    spacing = float(np.median(np.diff(positions))) if len(positions) > 1 else np.nan
    return CTVolume(volume=vol, pixel_spacing=(px, py),
                    slice_thickness=float(getattr(ds0, "SliceThickness", np.nan)),
                    slice_spacing=abs(spacing), series_uid=str(series_uid), positions=positions,
                    series_description=str(getattr(ds0, "SeriesDescription", "")))
