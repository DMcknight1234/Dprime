"""Task transfer function (TTF) container with resampling and blurring."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from ._fft import as_pair, fft_frequency, freq_grid_2d


@dataclass
class TTF:
    """A measured radial TTF (in-plane ``"XY"`` or longitudinal ``"Z"``)."""

    f: np.ndarray                 # spatial frequency (1/mm)
    ttf: np.ndarray               # TTF values, normalised to 1 at f = 0
    contrast: float = np.nan      # measured object contrast (HU)
    psize: float = np.nan         # in-plane pixel size (mm)
    slice_thickness: float = np.nan
    kind: Literal["XY", "Z"] = "XY"
    slices: tuple[int, int] | None = None
    series_uid: str | None = None
    stats: dict = field(default_factory=dict)      # f10, f50, noise, center, ...
    settings: dict = field(default_factory=dict)
    name: str = ""                                 # e.g. the ROI name ("Rod 1", "Air")

    def __post_init__(self) -> None:
        self.f = np.asarray(self.f, dtype=float)
        self.ttf = np.asarray(self.ttf, dtype=float)
        if self.f.shape != self.ttf.shape or self.f.ndim != 1:
            raise ValueError("f and ttf must be 1-D arrays of equal length")

    # -- summary metrics --------------------------------------------------
    @property
    def f10(self) -> float:
        return self.stats.get("f10", _crossing(self.f, self.ttf, 0.1))

    @property
    def f50(self) -> float:
        return self.stats.get("f50", _crossing(self.f, self.ttf, 0.5))

    @property
    def noise(self) -> float:
        return self.stats.get("noise", np.nan)

    @property
    def ideal(self) -> np.ndarray:
        """TTF of an ideal pixel/slice-thickness aperture (sinc)."""
        width = self.psize if self.kind == "XY" else self.slice_thickness
        return np.sinc(self.f * width)   # numpy sinc is sin(pi x)/(pi x), like MATLAB

    # -- resampling -------------------------------------------------------
    def resampled_1d(self, psize: float, n: int) -> tuple[np.ndarray, np.ndarray]:
        fx = fft_frequency(psize, n)
        return fx, np.interp(np.abs(fx), self.f, self.ttf, left=0.0, right=0.0)

    def resampled_2d(self, psize, n) -> np.ndarray:
        """Radially symmetric 2-D TTF on the FFT grid for ``psize`` and ``n`` = (Nx, Ny)."""
        *_, Fr = freq_grid_2d(psize, n)
        return np.interp(Fr, self.f, self.ttf, left=0.0, right=0.0)

    def blur(self, image: np.ndarray, psize) -> np.ndarray:
        """Blur a 2-D image with this TTF (mean value is preserved)."""
        ny, nx = image.shape
        H = np.fft.ifftshift(self.resampled_2d(psize, (nx, ny)))
        mean = image.mean()
        return np.real(np.fft.ifftn(np.fft.fftn(image - mean) * H)) + mean

    # -- IO ---------------------------------------------------------------
    def to_csv(self, path: str | Path) -> None:
        np.savetxt(path, np.column_stack([self.f, self.ttf]), delimiter=",",
                   header="f,TTF", comments="")

    def save(self, path: str | Path) -> None:
        """Save as ``.npz`` without pickled objects (statistics are stored as JSON)."""
        np.savez(path, kind=self.kind, f=self.f, ttf=self.ttf, contrast=self.contrast,
                 psize=self.psize, slice_thickness=self.slice_thickness, name=self.name,
                 series_uid=self.series_uid or "", stats_json=_stats_json(self.stats))

    @classmethod
    def load(cls, path: str | Path) -> "TTF":
        """Load a TTF saved by :meth:`save`. Never unpickles: statistics stored by older versions as
        pickled objects are skipped."""
        d = np.load(path, allow_pickle=False)
        name = str(d["name"]) if "name" in d.files else ""
        return cls(f=d["f"], ttf=d["ttf"], contrast=float(d["contrast"]),
                   psize=float(d["psize"]), slice_thickness=float(d["slice_thickness"]),
                   kind=str(d["kind"]), series_uid=str(d["series_uid"]) or None,
                   stats=_read_stats(d), name=name or Path(path).stem)

    @classmethod
    def from_csv(cls, path: str | Path, psize: float = np.nan, **kw) -> "TTF":
        data = np.loadtxt(path, delimiter=",", skiprows=1)
        return cls(f=data[:, 0], ttf=data[:, 1], psize=psize, **kw)


def resampled_3d(ttf_x: TTF, ttf_y: TTF, ttf_z: TTF, psize, n):
    """Separable 3-D TTF = Tx * Ty * Tz on the FFT grid.

    ``psize`` and ``n`` are ordered (x, y, z). Returns ``(fx, fy, fz, T)`` with
    ``T`` shaped ``(Ny, Nx, Nz)``.
    """
    fx, tx = ttf_x.resampled_1d(psize[0], n[0])
    fy, ty = ttf_y.resampled_1d(psize[1], n[1])
    fz, tz = ttf_z.resampled_1d(psize[2], n[2])
    Tx, Ty, Tz = np.meshgrid(tx, ty, tz, indexing="xy")
    return fx, fy, fz, Tx * Ty * Tz


def blur_3d(ttf_x: TTF, ttf_y: TTF, ttf_z: TTF, volume: np.ndarray, psize) -> np.ndarray:
    """Blur a ``(rows, cols, slices)`` volume with a separable 3-D TTF."""
    ny, nx, nz = volume.shape
    *_, T = resampled_3d(ttf_x, ttf_y, ttf_z, psize, (nx, ny, nz))
    mean = volume.mean()
    F = np.fft.fftn(volume - mean)
    F.flat[0] = 0.0
    return np.real(np.fft.ifftn(F * np.fft.ifftshift(T))) + mean


def _crossing(f: np.ndarray, y: np.ndarray, level: float) -> float:
    """First frequency at which ``y`` falls to ``level`` (linear interpolation)."""
    below = np.nonzero(y <= level)[0]
    if below.size == 0:
        return np.nan
    i = below[0]
    if i == 0:
        return float(f[0])
    f0, f1, y0, y1 = f[i - 1], f[i], y[i - 1], y[i]
    return float(f0 + (level - y0) * (f1 - f0) / (y1 - y0))


def _stats_json(stats: dict) -> str:
    """JSON for the scalar / list entries of a stats dict (arrays and nested profiles are dropped)."""
    import json
    out = {}
    for k, v in stats.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[k] = v
        elif isinstance(v, (np.integer, np.floating)):
            out[k] = v.item()
        elif isinstance(v, (list, tuple)) and all(np.isscalar(x) or isinstance(x, (list, tuple)) for x in v):
            out[k] = json.loads(json.dumps(v, default=float))
    return json.dumps(out, default=float)


def _read_stats(d) -> dict:
    import json
    if "stats_json" in d.files:
        return json.loads(str(d["stats_json"]))
    return {}                                   # older files stored pickled stats: not loaded
