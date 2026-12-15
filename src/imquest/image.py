"""A CT image or image stack with the metadata the analysis modules need."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom

from .io import Progress, Source, load_ct_series


@dataclass
class LoadedImage:
    """One series as a ``(slices, rows, cols)`` HU stack (a single image has one slice)."""

    volume: np.ndarray                 # float32 HU, sorted by z
    psize: tuple[float, float]         # (px, py) mm
    path: str
    series_uid: str
    slice_thickness: float
    description: str = ""
    window: tuple[float, float] | None = None      # (level, width) from the DICOM header, if present
    positions: np.ndarray = field(default_factory=lambda: np.zeros(1))
    slice_spacing: float = np.nan

    def __post_init__(self) -> None:
        self.volume = np.asarray(self.volume)
        if self.volume.ndim == 2:
            self.volume = self.volume[None]
        if self.volume.ndim != 3:
            raise ValueError("expected a 2-D image or a (slices, rows, cols) stack")
        if len(self.positions) != self.n_slices:
            self.positions = np.arange(self.n_slices, dtype=float)

    @property
    def n_slices(self) -> int:
        return self.volume.shape[0]

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, cols) of one slice."""
        return self.volume.shape[1:]

    def slice(self, i: int) -> np.ndarray:
        return self.volume[i]

    def check_range(self, slices: tuple[int, int] | None) -> tuple[int, int]:
        """Validate an inclusive, 0-based (first, last) slice range; ``None`` means all slices."""
        n = self.n_slices
        if slices is None:
            return 0, n - 1
        first, last = int(slices[0]), int(slices[1])
        if first > last:
            raise ValueError(f"the first slice ({first + 1}) is after the last slice ({last + 1})")
        if first < 0 or last >= n:
            raise ValueError(f"slice range {first + 1}–{last + 1} is outside the series (1–{n})")
        return first, last

    def stack(self, slices: tuple[int, int] | None = None) -> np.ndarray:
        first, last = self.check_range(slices)
        return self.volume[first:last + 1].astype(float)


def load_image(source: Source, series_uid: str | None = None, *, whole_series: bool = True,
               progress: Progress | None = None) -> LoadedImage:
    """Load a CT series.

    ``source`` is a folder, a file or a list of files. When it is a single file and ``whole_series`` is
    true, the other images of that file's series in the same folder are loaded too.
    """
    src = source
    if whole_series and isinstance(source, (str, Path)) and Path(source).is_file():
        try:
            uid = str(pydicom.dcmread(source, stop_before_pixels=True).SeriesInstanceUID)
        except Exception as exc:                          # noqa: BLE001
            raise ValueError(f"{Path(source).name} is not a readable DICOM image: {exc}") from exc
        series_uid = series_uid or uid
        src = sorted(p for p in Path(source).parent.iterdir() if p.is_file())
    ct = load_ct_series(src, series_uid, progress)
    return LoadedImage(volume=ct.volume, psize=ct.psize, path=str(source if isinstance(source, (str, Path))
                                                                   else ct.files[0]),
                       series_uid=ct.series_uid, slice_thickness=ct.slice_thickness,
                       description=ct.series_description, window=ct.window, positions=ct.positions,
                       slice_spacing=ct.slice_spacing)


def load_single_image(path: str | Path) -> LoadedImage:
    """Load exactly one single-frame DICOM image."""
    img = load_image(path, whole_series=False)
    if img.n_slices != 1:
        raise ValueError("expected a single-frame DICOM image")
    return img


def auto_window(pixels: np.ndarray, header: tuple[float, float] | None = None) -> tuple[float, float]:
    """(level, width): the DICOM header window if given, else the 0.5th-99.95th percentile range."""
    if header is not None:
        return float(header[0]), float(header[1])
    lo, hi = np.percentile(pixels, [0.5, 99.95])
    return float((lo + hi) / 2), float(max(hi - lo, 1.0) * 1.2)
