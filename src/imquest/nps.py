"""Noise power spectrum (NPS) container with resampling and noise synthesis."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ._fft import as_pair, fft_frequency, freq_grid_2d

Mode = Literal["auto", "2d", "radial"]


@dataclass
class NPS:
    """A measured 2-D NPS, summarised by its radial average.

    ``nps_2d`` (with axes ``fx``/``fy``) is optional; without it only
    ``mode="radial"`` resampling is available.
    """

    f: np.ndarray                  # radial frequency (1/mm)
    nps: np.ndarray                # radially averaged NPS (HU^2 mm^2)
    noise: float                   # pixel standard deviation (HU)
    psize: tuple[float, float] = (np.nan, np.nan)
    slice_thickness: float = np.nan
    fx: np.ndarray | None = None
    fy: np.ndarray | None = None
    nps_2d: np.ndarray | None = None   # shape (len(fy), len(fx))
    slices: tuple[int, int] | None = None
    series_uid: str | None = None
    stats: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.f = np.asarray(self.f, dtype=float)
        self.nps = np.asarray(self.nps, dtype=float)
        self.psize = as_pair(self.psize, "psize")
        if self.f.shape != self.nps.shape or self.f.ndim != 1:
            raise ValueError("f and nps must be 1-D arrays of equal length")

    @classmethod
    def from_radial(cls, f, nps, noise: float | None = None, **kw) -> "NPS":
        """Build from a radial NPS only; ``noise`` defaults to sqrt(∫ NPS 2πf df)."""
        f, nps = np.asarray(f, float), np.asarray(nps, float)
        if noise is None:
            noise = float(np.sqrt(np.trapezoid(nps * 2 * np.pi * f, f)))
        return cls(f=f, nps=nps, noise=noise, **kw)

    # -- summary metrics --------------------------------------------------
    @property
    def fpeak(self) -> float:
        return self.stats.get("fpeak", float(self.f[np.argmax(self.nps)]))

    @property
    def fav(self) -> float:
        if "fav" in self.stats:
            return self.stats["fav"]
        total = float(np.sum(self.nps))
        return float(np.sum(self.f * self.nps) / total) if total > 0 else float("nan")

    # -- resampling -------------------------------------------------------
    def resampled_2d(self, psize, n, mode: Mode = "auto") -> np.ndarray:
        """NPS on the FFT grid for ``psize`` and ``n`` = (Nx, Ny), rescaled so that
        its integral equals the measured noise variance."""
        if mode == "auto":
            mode = "2d" if self.nps_2d is not None else "radial"
        fx, fy, Fx, Fy, Fr = freq_grid_2d(psize, n)
        if mode == "radial":
            up = np.interp(Fr, self.f, self.nps, left=0.0, right=0.0)
        elif mode == "2d":
            if self.nps_2d is None:
                raise ValueError("this NPS has no 2-D data; use mode='radial'")
            interp = RegularGridInterpolator((self.fy, self.fx), self.nps_2d,
                                             bounds_error=False, fill_value=0.0)
            up = interp(np.stack([Fy.ravel(), Fx.ravel()], -1)).reshape(Fx.shape)
        else:
            raise ValueError(f"mode must be 'auto', '2d' or 'radial', got {mode!r}")
        dfx, dfy = fx[1] - fx[0], fy[1] - fy[0]
        return up * self.noise**2 / (up.sum() * dfx * dfy)

    def correlated_noise(self, psize, n, mode: Mode = "auto", rng=None) -> np.ndarray:
        """Synthesise a noise image (shape ``(Ny, Nx)``) with this NPS and std = ``noise``."""
        rng = np.random.default_rng(rng)
        nx, ny = (int(v) for v in as_pair(n, "n"))
        amp = np.sqrt(self.resampled_2d(psize, (nx, ny), mode))
        white = rng.standard_normal((ny, nx))
        mean = white.mean()
        F = np.fft.fftn(white - mean)
        F.flat[0] = 0.0
        out = np.real(np.fft.ifftn(F * np.fft.ifftshift(amp))) + mean
        return out * self.noise / out.std(ddof=1)

    # -- IO ---------------------------------------------------------------
    def to_csv(self, path: str | Path) -> None:
        np.savetxt(path, np.column_stack([self.f, self.nps]), delimiter=",",
                   header="f,NPS", comments="")

    def save(self, path: str | Path) -> None:
        np.savez(path, f=self.f, nps=self.nps, noise=self.noise, psize=self.psize,
                 slice_thickness=self.slice_thickness, series_uid=self.series_uid or "",
                 fx=np.array([]) if self.fx is None else self.fx,
                 fy=np.array([]) if self.fy is None else self.fy,
                 nps_2d=np.array([]) if self.nps_2d is None else self.nps_2d,
                 stats=np.array({k: v for k, v in self.stats.items()
                                 if np.isscalar(v)}, dtype=object))

    @classmethod
    def load(cls, path: str | Path) -> "NPS":
        d = np.load(path, allow_pickle=True)
        has2d = d["nps_2d"].size > 0
        return cls(f=d["f"], nps=d["nps"], noise=float(d["noise"]),
                   psize=tuple(d["psize"]), slice_thickness=float(d["slice_thickness"]),
                   fx=d["fx"] if has2d else None, fy=d["fy"] if has2d else None,
                   nps_2d=d["nps_2d"] if has2d else None,
                   series_uid=str(d["series_uid"]) or None, stats=dict(d["stats"].item()))


@dataclass
class NPS3D:
    """A 3-D NPS on a regular ``(fy, fx, fz)`` grid."""

    fx: np.ndarray
    fy: np.ndarray
    fz: np.ndarray
    nps: np.ndarray          # shape (len(fy), len(fx), len(fz))
    noise: float

    def resampled_3d(self, psize, n) -> np.ndarray:
        fx = fft_frequency(psize[0], n[0])
        fy = fft_frequency(psize[1], n[1])
        fz = fft_frequency(psize[2], n[2])
        FY, FX, FZ = np.meshgrid(fy, fx, fz, indexing="ij")
        interp = RegularGridInterpolator((self.fy, self.fx, self.fz), self.nps,
                                         bounds_error=False, fill_value=0.0)
        up = interp(np.stack([FY.ravel(), FX.ravel(), FZ.ravel()], -1)).reshape(FX.shape)
        dv = (fx[1] - fx[0]) * (fy[1] - fy[0]) * (fz[1] - fz[0])
        return up * self.noise**2 / (up.sum() * dv)

    def correlated_noise(self, psize, n, rng=None) -> np.ndarray:
        """Noise volume shaped ``(Ny, Nx, Nz)``."""
        rng = np.random.default_rng(rng)
        amp = np.sqrt(self.resampled_3d(psize, n))
        white = rng.standard_normal((n[1], n[0], n[2]))
        mean = white.mean()
        F = np.fft.fftn(white - mean)
        F.flat[0] = 0.0
        out = np.real(np.fft.ifftn(F * np.fft.ifftshift(amp))) + mean
        return out * self.noise / out.std(ddof=1)
