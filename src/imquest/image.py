"""A single 2-D CT image with the metadata the analysis modules need."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pydicom

from .io import load_ct_series


@dataclass
class LoadedImage:
    pixels: np.ndarray                 # 2-D, HU
    psize: tuple[float, float]         # (px, py) mm
    path: str
    series_uid: str
    slice_thickness: float
    description: str = ""
    window: tuple[float, float] | None = None      # (level, width) from the DICOM header, if present

    @property
    def shape(self) -> tuple[int, int]:
        return self.pixels.shape


def load_single_image(path: str) -> LoadedImage:
    """Load one single-frame DICOM image."""
    ct = load_ct_series(path)
    if ct.volume.ndim != 3 or ct.volume.shape[0] != 1:
        raise ValueError("expected a single-frame DICOM image")
    return LoadedImage(pixels=ct.volume[0].astype(float), psize=ct.psize, path=str(path),
                       series_uid=ct.series_uid, slice_thickness=ct.slice_thickness,
                       description=ct.series_description, window=_header_window(path))


def _header_window(path: str) -> tuple[float, float] | None:
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        first = lambda v: float(v[0] if isinstance(v, (list, tuple, pydicom.multival.MultiValue)) else v)  # noqa: E731
        lvl, wid = first(ds.WindowCenter), first(ds.WindowWidth)
        return (lvl, wid) if wid > 0 else None
    except Exception:                                   # noqa: BLE001 - tags are optional
        return None


def auto_window(pixels: np.ndarray, header: tuple[float, float] | None = None) -> tuple[float, float]:
    """(level, width): the DICOM header window if given, else the 0.5th-99.95th percentile range."""
    if header is not None:
        return float(header[0]), float(header[1])
    lo, hi = np.percentile(pixels, [0.5, 99.95])
    return float((lo + hi) / 2), float(max(hi - lo, 1.0) * 1.2)
