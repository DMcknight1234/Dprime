"""CT image stacks (one or more series) with the metadata the analysis modules need."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence, Union

import numpy as np
import pydicom

from .io import Progress, Source, load_ct_series

# A slice selection: None (all slices), an inclusive (first, last) *tuple*, or a list/array of indices.
SliceSelection = Union[None, tuple, Sequence[int], np.ndarray]

PIXEL_TOLERANCE = 0.01          # combined series must have pixel sizes equal within 1 %


@dataclass
class SeriesSegment:
    """One series inside a :class:`LoadedImage` stack: slices ``start`` .. ``start + n - 1``."""

    uid: str
    description: str
    start: int
    n: int
    slice_thickness: float
    slice_spacing: float
    acquisition: dict = field(default_factory=dict)
    path: str = ""

    @property
    def stop(self) -> int:
        """One past the last slice."""
        return self.start + self.n

    def label(self, k: int | None = None) -> str:
        head = f"{k}. " if k is not None else ""
        kernel = self.acquisition.get("kernel")
        return (f"{head}{self.description or '(no description)'}"
                + (f" · {kernel}" if kernel else "") + f" · {self.n} slice{'s' if self.n != 1 else ''}")


@dataclass
class LoadedImage:
    """A ``(slices, rows, cols)`` HU stack made of one or more series (a single image has one slice).

    Slices are ordered by series (in the order they were added), then by z within each series.
    ``segments`` says which slices belong to which series.
    """

    volume: np.ndarray                 # float32 HU
    psize: tuple[float, float]         # (px, py) mm
    path: str
    series_uid: str
    slice_thickness: float
    description: str = ""
    window: tuple[float, float] | None = None      # (level, width) from the DICOM header, if present
    positions: np.ndarray = field(default_factory=lambda: np.zeros(1))
    slice_spacing: float = np.nan
    segments: list[SeriesSegment] = field(default_factory=list)
    slice_meta: dict = field(default_factory=dict)  # per-slice arrays: "ma", "mas", "ctdivol" (NaN if absent)

    def __post_init__(self) -> None:
        self.volume = np.asarray(self.volume)
        if self.volume.ndim == 2:
            self.volume = self.volume[None]
        if self.volume.ndim != 3:
            raise ValueError("expected a 2-D image or a (slices, rows, cols) stack")
        if len(self.positions) != self.n_slices:
            self.positions = np.arange(self.n_slices, dtype=float)
        if not self.segments:
            self.segments = [SeriesSegment(self.series_uid, self.description, 0, self.n_slices,
                                           self.slice_thickness, self.slice_spacing, path=self.path)]
        if sum(s.n for s in self.segments) != self.n_slices:
            raise ValueError("the series segments do not add up to the number of slices")
        for key in ("ma", "mas", "ctdivol"):
            v = np.asarray(self.slice_meta.get(key, np.full(self.n_slices, np.nan)), dtype=float)
            self.slice_meta[key] = v if v.shape == (self.n_slices,) else np.full(self.n_slices, np.nan)

    # -- geometry -----------------------------------------------------------
    @property
    def n_slices(self) -> int:
        return self.volume.shape[0]

    @property
    def n_series(self) -> int:
        return len(self.segments)

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, cols) of one slice."""
        return self.volume.shape[1:]

    def slice(self, i: int) -> np.ndarray:
        return self.volume[i]

    def series_of(self, i: int) -> int:
        """Index of the series that slice ``i`` belongs to."""
        for k, s in enumerate(self.segments):
            if s.start <= i < s.stop:
                return k
        raise IndexError(f"slice {i} is outside the stack (0–{self.n_slices - 1})")

    def series_labels(self) -> np.ndarray:
        """Series index of every slice."""
        return np.concatenate([np.full(s.n, k) for k, s in enumerate(self.segments)])

    # -- slice selection ----------------------------------------------------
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

    def resolve(self, slices: SliceSelection = None) -> np.ndarray:
        """Sorted, unique slice indices for a selection (see :data:`SliceSelection`)."""
        if slices is None or isinstance(slices, tuple):
            first, last = self.check_range(slices)
            return np.arange(first, last + 1)
        idx = np.unique(np.asarray(slices, dtype=int))
        if idx.size == 0:
            raise ValueError("no slices are selected")
        if idx[0] < 0 or idx[-1] >= self.n_slices:
            raise ValueError(f"slice {int(idx[-1] if idx[-1] >= self.n_slices else idx[0]) + 1} is outside "
                             f"the stack (1–{self.n_slices})")
        return idx

    def stack(self, slices: SliceSelection = None) -> np.ndarray:
        return self.volume[self.resolve(slices)].astype(float)

    # -- combining series ---------------------------------------------------
    def append(self, other: "LoadedImage") -> tuple["LoadedImage", list[str]]:
        """A new stack with ``other``'s series after this one's, and warnings about differences.

        Raises ``ValueError`` if the matrix or pixel size differ (the ROIs and the NPS normalisation would
        not be valid for both).
        """
        name = f"'{other.segments[0].description or other.segments[0].uid}'"
        if other.shape != self.shape:
            raise ValueError(f"cannot add series {name}: its image size ({other.shape[1]}×{other.shape[0]} px) "
                             f"differs from the loaded series ({self.shape[1]}×{self.shape[0]} px)")
        for a, b in zip(self.psize, other.psize):
            if abs(a - b) > PIXEL_TOLERANCE * max(a, b):
                raise ValueError(f"cannot add series {name}: its pixel size ({other.psize[0]:.3f} mm) differs "
                                 f"from the loaded series ({self.psize[0]:.3f} mm)")
        known = {s.uid for s in self.segments}
        dup = [s.uid for s in other.segments if s.uid in known]
        if dup:
            raise ValueError("that series is already loaded")
        warnings = compare_series(self.segments + other.segments)
        offset = self.n_slices
        segments = self.segments + [replace(s, start=s.start + offset) for s in other.segments]
        combined = LoadedImage(volume=np.concatenate([self.volume, other.volume]), psize=self.psize,
                               path=self.path, series_uid=self.series_uid, slice_thickness=self.slice_thickness,
                               description=self.description, window=self.window,
                               positions=np.concatenate([self.positions, other.positions]),
                               slice_spacing=self.slice_spacing, segments=segments,
                               slice_meta={k: np.concatenate([self.slice_meta[k], other.slice_meta[k]])
                                           for k in self.slice_meta})
        return combined, warnings

    def without_series(self, k: int) -> "LoadedImage":
        """A new stack without series ``k`` (there must be at least two)."""
        if self.n_series < 2:
            raise ValueError("cannot remove the only series")
        keep = [s for j, s in enumerate(self.segments) if j != k]
        idx = np.concatenate([np.arange(s.start, s.stop) for s in keep])
        segments, start = [], 0
        for s in keep:
            segments.append(replace(s, start=start))
            start += s.n
        first = segments[0]
        return LoadedImage(volume=self.volume[idx], psize=self.psize, path=first.path or self.path,
                           series_uid=first.uid, slice_thickness=first.slice_thickness,
                           description=first.description, window=self.window, positions=self.positions[idx],
                           slice_spacing=first.slice_spacing, segments=segments,
                           slice_meta={k: v[idx] for k, v in self.slice_meta.items()})


def compare_series(segments: list[SeriesSegment]) -> list[str]:
    """Warnings for acquisition settings that differ between series that are about to be pooled."""
    out = []
    checks = (("kernel", "reconstruction kernel"), ("kvp", "kVp"), ("recon_diameter", "reconstruction FOV"),
              ("model", "scanner model"))
    for key, name in checks:
        vals = {s.acquisition[key] for s in segments if key in s.acquisition}
        if len(vals) > 1:
            out.append(f"The series have different {name}s ({', '.join(str(v) for v in sorted(vals, key=str))})")
    thick = {round(s.slice_thickness, 3) for s in segments if np.isfinite(s.slice_thickness)}
    if len(thick) > 1:
        out.append(f"The series have different slice thicknesses ({', '.join(f'{t:g}' for t in sorted(thick))} mm)")
    mas = {s.acquisition["mas"] for s in segments if "mas" in s.acquisition}
    if len(mas) > 1 and max(mas) > 1.05 * min(mas):
        out.append(f"The series have different exposures ({', '.join(f'{m:g}' for m in sorted(mas))} mAs); "
                   "the noise level will differ between them")
    return out


def _segment_from_ct(ct, path: str) -> SeriesSegment:
    return SeriesSegment(ct.series_uid, ct.series_description, 0, ct.volume.shape[0], ct.slice_thickness,
                         ct.slice_spacing, dict(ct.acquisition), path)


def load_image(source: Source, series_uid: str | Sequence[str] | None = None, *, whole_series: bool = True,
               progress: Progress | None = None) -> LoadedImage:
    """Load one or more CT series.

    ``source`` is a folder, a file or a list of files. When it is a single file and ``whole_series`` is
    true, the other images of that file's series in the same folder are loaded too. ``series_uid`` may be
    a list, in which case those series are loaded one after another into one stack.
    """
    if series_uid is not None and not isinstance(series_uid, str):
        uids = list(series_uid)
        if not uids:
            raise ValueError("no series selected")
        img = load_image(source, uids[0], whole_series=whole_series, progress=progress)
        for uid in uids[1:]:
            img, _ = img.append(load_image(source, uid, whole_series=whole_series, progress=progress))
        return img
    src = source
    if whole_series and isinstance(source, (str, Path)) and Path(source).is_file():
        try:
            uid = str(pydicom.dcmread(source, stop_before_pixels=True).SeriesInstanceUID)
        except Exception as exc:                          # noqa: BLE001
            raise ValueError(f"{Path(source).name} is not a readable DICOM image: {exc}") from exc
        series_uid = series_uid or uid
        src = sorted(p for p in Path(source).parent.iterdir() if p.is_file())
    ct = load_ct_series(src, series_uid, progress)
    path = str(source if isinstance(source, (str, Path)) else ct.files[0])
    return LoadedImage(volume=ct.volume, psize=ct.psize, path=path, series_uid=ct.series_uid,
                       slice_thickness=ct.slice_thickness, description=ct.series_description, window=ct.window,
                       positions=ct.positions, slice_spacing=ct.slice_spacing,
                       segments=[_segment_from_ct(ct, path)], slice_meta=dict(ct.slice_meta))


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
