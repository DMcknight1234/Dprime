"""DICOM CT series loading."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Union

import numpy as np
import pydicom

Source = Union[str, Path, Iterable[Union[str, Path]]]
# progress(done, total, stage); it may raise (e.g. to cancel) and the exception propagates to the caller
Progress = Callable[[int, int, str], None]


@dataclass
class CTVolume:
    """A CT series as a ``(slices, rows, cols)`` HU volume, sorted by z."""

    volume: np.ndarray
    pixel_spacing: tuple[float, float]   # (px, py) = (column spacing, row spacing) in mm
    slice_thickness: float               # mm, from the DICOM header
    slice_spacing: float                 # mm, from slice positions (nan for one slice)
    series_uid: str
    positions: np.ndarray                # z position of each slice (mm)
    series_description: str = ""
    window: tuple[float, float] | None = None    # (level, width) from the first image's header
    files: list[Path] = field(default_factory=list)
    acquisition: dict = field(default_factory=dict)   # kernel, kVp, mAs, ... (see ACQUISITION_TAGS)
    slice_meta: dict = field(default_factory=dict)    # per-slice arrays (see SLICE_TAGS)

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


@dataclass
class SeriesInfo:
    """One series found while scanning files (headers only)."""

    uid: str
    description: str
    rows: int
    cols: int
    files: list[Path] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.files)

    def label(self) -> str:
        return (f"{self.description or '(no description)'} — {self.n} image{'s' if self.n != 1 else ''}, "
                f"{self.cols}×{self.rows}")


# DICOM attributes shown for each series and compared when series are combined
ACQUISITION_TAGS = {
    "kernel": "ConvolutionKernel",
    "kvp": "KVP",
    "mas": "Exposure",
    "ctdivol": "CTDIvol",
    "recon_diameter": "ReconstructionDiameter",
    "manufacturer": "Manufacturer",
    "model": "ManufacturerModelName",
    "study_date": "StudyDate",
    "series_number": "SeriesNumber",
    "protocol": "ProtocolName",
    "pitch": "SpiralPitchFactor",
}
NUMERIC_TAGS = ("kvp", "mas", "ctdivol", "recon_diameter", "pitch")

# DICOM attributes that may change from slice to slice (tube current modulation)
SLICE_TAGS = {"ma": "XRayTubeCurrent", "mas": "Exposure", "ctdivol": "CTDIvol"}


def _num(ds, tag) -> float:
    try:
        return float(getattr(ds, tag))
    except (AttributeError, TypeError, ValueError):
        return float("nan")


def acquisition_info(ds) -> dict:
    out = {}
    for key, tag in ACQUISITION_TAGS.items():
        v = getattr(ds, tag, None)
        if v is None or v == "":
            continue
        if isinstance(v, pydicom.multival.MultiValue):
            v = "\\".join(str(x) for x in v)
        try:
            out[key] = float(v) if key in NUMERIC_TAGS else str(v)
        except (TypeError, ValueError):
            out[key] = str(v)
    return out


class MultipleSeriesError(ValueError):
    """The source holds several series; ``.series`` lists them so the caller can choose one."""

    def __init__(self, series: list[SeriesInfo]):
        self.series = series
        super().__init__(f"{len(series)} series found; pass series_uid=... to choose one: "
                         + "; ".join(f"{s.label()} [{s.uid}]" for s in series))


def collect_files(source: Source, recursive: bool = True) -> list[Path]:
    """Expand a file, a folder or a list of them into a sorted list of files."""
    items = [source] if isinstance(source, (str, Path)) else list(source)
    files: list[Path] = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            files.extend(sorted(q for q in it if q.is_file()))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"{p} does not exist")
    return files


def scan_series(source: Source, progress: Progress | None = None, recursive: bool = True) -> list[SeriesInfo]:
    """Group the image files in ``source`` by SeriesInstanceUID (reads headers only)."""
    files = collect_files(source, recursive)
    groups: dict[str, SeriesInfo] = {}
    for i, f in enumerate(files):
        if progress:
            progress(i, len(files), "Reading headers…")
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:                                  # noqa: BLE001 - not DICOM: skip
            continue
        if "Rows" not in ds or "SeriesInstanceUID" not in ds:
            continue                                       # DICOMDIR, structured reports, ...
        uid = str(ds.SeriesInstanceUID)
        s = groups.get(uid)
        if s is None:
            s = groups[uid] = SeriesInfo(uid, str(getattr(ds, "SeriesDescription", "")),
                                         int(ds.Rows), int(ds.Columns))
        s.files.append(f)
    if progress and files:
        progress(len(files), len(files), "Reading headers…")
    return sorted(groups.values(), key=lambda s: (s.description, s.uid))


def _first(value) -> float:
    if isinstance(value, (list, tuple, pydicom.multival.MultiValue)):
        value = value[0]
    return float(value)


def load_ct_series(source: Source, series_uid: str | None = None, progress: Progress | None = None,
                   recursive: bool = True) -> CTVolume:
    """Read axial CT DICOM slices (a folder, a file, or a list of them) into a HU volume.

    Raises :class:`MultipleSeriesError` if ``source`` holds several series and ``series_uid`` is not given.
    """
    series = scan_series(source, progress, recursive)
    if not series:
        raise FileNotFoundError(f"no DICOM images found in {source}")
    if series_uid is None:
        if len(series) > 1:
            raise MultipleSeriesError(series)
        chosen = series[0]
    else:
        chosen = next((s for s in series if s.uid == str(series_uid)), None)
        if chosen is None:
            raise ValueError(f"series {series_uid} not found in {source}")

    slices = []
    for i, f in enumerate(chosen.files):
        if progress:
            progress(i, chosen.n, "Loading images…")
        ds = pydicom.dcmread(f)
        if int(getattr(ds, "NumberOfFrames", 1) or 1) > 1:
            raise ValueError(f"{f.name}: multi-frame (enhanced) DICOM is not supported yet")
        arr = ds.pixel_array.astype(np.float32)
        arr = arr * float(getattr(ds, "RescaleSlope", 1.0)) + float(getattr(ds, "RescaleIntercept", 0.0))
        slices.append((_z_of(ds), arr, ds, f))
    if progress:
        progress(chosen.n, chosen.n, "Loading images…")

    shapes = {a.shape for _, a, _, _ in slices}
    if len(shapes) > 1:
        raise ValueError(f"the images in this series have different sizes: {sorted(shapes)}")
    slices.sort(key=lambda t: t[0])
    positions = np.array([z for z, *_ in slices])
    ds0 = slices[0][2]
    py, px = (float(v) for v in ds0.PixelSpacing)     # DICOM order: row spacing, column spacing
    spacing = float(np.median(np.diff(positions))) if len(positions) > 1 else np.nan
    try:
        lvl, wid = _first(ds0.WindowCenter), _first(ds0.WindowWidth)
        window = (lvl, wid) if wid > 0 else None
    except Exception:                                  # noqa: BLE001 - optional tags
        window = None
    return CTVolume(volume=np.stack([a for _, a, _, _ in slices]), pixel_spacing=(px, py),
                    slice_thickness=float(getattr(ds0, "SliceThickness", np.nan) or np.nan),
                    slice_spacing=abs(spacing), series_uid=chosen.uid, positions=positions,
                    series_description=chosen.description, window=window,
                    files=[f for *_, f in slices], acquisition=acquisition_info(ds0),
                    slice_meta={key: np.array([_num(ds, tag) for _, _, ds, _ in slices])
                                for key, tag in SLICE_TAGS.items()})


def _z_of(ds) -> float:
    if "ImagePositionPatient" in ds:
        ipp = np.array(ds.ImagePositionPatient, float)
        if "ImageOrientationPatient" in ds:
            iop = np.array(ds.ImageOrientationPatient, float)
            return float(ipp @ np.cross(iop[:3], iop[3:]))
        return float(ipp[2])
    return float(getattr(ds, "InstanceNumber", 0))
