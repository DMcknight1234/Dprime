"""Task functions (the signal to be detected) for detectability calculations."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
from scipy.special import erf

from ._fft import fft_frequency

Profile = Literal["designer", "gaussian", "flat"]
_PROFILES = ("designer", "gaussian", "flat")


@dataclass(frozen=True)
class TaskFunction:
    """A circularly symmetric nodule on a square grid.

    Parameters
    ----------
    diameter : nodule diameter (mm)
    profile : ``"designer"``, ``"gaussian"`` or ``"flat"``
    n : exponent of the designer nodule / edge-blur factor of the gaussian nodule
        (ignored for flat nodules)
    contrast : peak contrast (HU)
    psize : pixel size of the task image (mm)
    n_pixels : image is ``n_pixels`` x ``n_pixels``
    """

    diameter: float = 5.0
    profile: Profile = "designer"
    n: float = 1.0
    contrast: float = 15.0
    psize: float = 0.05
    n_pixels: int = 300

    def __post_init__(self) -> None:
        p = self.profile.lower()
        if p not in _PROFILES:
            raise ValueError(f"profile must be one of {_PROFILES}, got {self.profile!r}")
        object.__setattr__(self, "profile", p)

    # -- geometry ---------------------------------------------------------
    @property
    def fov(self) -> float:
        return self.psize * self.n_pixels

    @cached_property
    def x(self) -> np.ndarray:
        return np.arange(self.n_pixels) * self.psize - self.fov / 2

    @cached_property
    def radius_grid(self) -> np.ndarray:
        X, Y = np.meshgrid(self.x, self.x)
        return np.hypot(X, Y)

    # -- frequency domain -------------------------------------------------
    @cached_property
    def fx(self) -> np.ndarray:
        return fft_frequency(self.psize, self.n_pixels)

    @property
    def df(self) -> float:
        return 1.0 / (self.psize * self.n_pixels)

    @cached_property
    def freq_radius(self) -> np.ndarray:
        FX, FY = np.meshgrid(self.fx, self.fx)
        return np.hypot(FX, FY)

    # -- image and task function ------------------------------------------
    @cached_property
    def image(self) -> np.ndarray:
        r, R = self.radius_grid, self.diameter / 2
        if self.profile == "designer":
            c = np.where(r > R, 0.0, (1 - (r / R) ** 2) ** self.n)
            return c * self.contrast
        if self.profile == "gaussian":
            return (self.contrast / 2) * (1 - erf((r - R) / self.n))
        return self.contrast * (r <= R).astype(float)

    @cached_property
    def W(self) -> np.ndarray:
        """Task function: |FFT(task)|^2, fftshift-ordered (DC at the center)."""
        return np.fft.fftshift(np.abs(self.psize**2 * np.fft.fftn(self.image)) ** 2)

    def info(self) -> dict:
        return dict(diameter=self.diameter, profile=self.profile, n=self.n,
                    contrast=self.contrast, psize=self.psize, n_pixels=self.n_pixels)


# ----------------------------------------------------------------------------- task specification
TaskProfile = Literal["rect", "designer"]


@dataclass(frozen=True)
class TaskSpec:
    """The signal to be detected, drawn on a fine grid and Fourier transformed (TG-233 Eq. 8).

    Profiles, for a circular task of diameter ``D`` and peak contrast ``C`` (HU):

    * ``"rect"``: c(r) = C for r ≤ D/2, else 0
    * ``"designer"``: c(r) = C·(1 − (2r/D)²)ⁿ for r < D/2, else 0

    The task is drawn with a hard edge on a grid of ``pixel_size`` (mm) centred on a pixel centre. Its
    spectrum T(fx, fy) = Σ c(x, y)·e^(−2πi(fx·x + fy·y))·pixel_size² is evaluated:

    * ``grid_size=None`` (default, "match the NPS"): directly at the requested frequencies, which is the
      same as zero padding the task image to the field of view of the grid those frequencies belong to;
    * ``grid_size=N``: by an FFT of an N × N image (field of view N·pixel_size), linearly interpolated
      onto the requested frequencies (zero outside the FFT's range).
    """

    diameter: float = 5.0
    profile: TaskProfile = "rect"
    n: float = 1.0
    contrast: float = 15.0
    pixel_size: float = 0.05
    grid_size: int | None = None
    shape: Literal["circular"] = "circular"

    def __post_init__(self) -> None:
        if self.profile not in ("rect", "designer"):
            raise ValueError(f"profile must be 'rect' or 'designer', got {self.profile!r}")
        if self.shape != "circular":
            raise ValueError("only circular tasks are supported")
        if self.diameter <= 0 or self.pixel_size <= 0:
            raise ValueError("the task diameter and pixel size must be positive")
        if self.profile == "designer" and self.n <= 0:
            raise ValueError("the designer exponent n must be positive")
        if self.grid_size is not None and self.grid_size * self.pixel_size <= self.diameter:
            raise ValueError(f"the task grid ({self.grid_size} px × {self.pixel_size} mm = "
                             f"{self.grid_size * self.pixel_size:g} mm) must be larger than the task "
                             f"diameter ({self.diameter:g} mm)")

    # -- spatial domain -------------------------------------------------------
    def profile_at(self, r) -> np.ndarray:
        """Contrast c(r) in HU at radial distance(s) r (mm)."""
        r = np.asarray(r, dtype=float)
        R = self.diameter / 2
        if self.profile == "rect":
            return np.where(r <= R, self.contrast, 0.0)
        inside = r < R
        return np.where(inside, self.contrast * np.clip(1 - (r / R) ** 2, 0, None) ** self.n, 0.0)

    @property
    def fwhm(self) -> float:
        """Full width at half maximum (TG-233 Eq. 9 for the designer profile)."""
        return self.diameter if self.profile == "rect" else self.diameter * np.sqrt(1 - 0.5 ** (1 / self.n))

    def _support(self) -> np.ndarray:
        """Pixel-centre coordinates (mm) along one axis covering the task, centred on a pixel."""
        h = int(np.ceil(self.diameter / 2 / self.pixel_size)) + 1
        return np.arange(-h, h + 1) * self.pixel_size

    def image(self, margin: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        """(x, image) for display: the drawn task with a margin of ``margin`` × diameter around it."""
        h = int(np.ceil(self.diameter * (0.5 + margin) / self.pixel_size))
        x = np.arange(-h, h + 1) * self.pixel_size
        X, Y = np.meshgrid(x, x)
        return x, self.profile_at(np.hypot(X, Y))

    # -- frequency domain -----------------------------------------------------
    def spectrum(self, fx, fy) -> np.ndarray:
        """T(fx, fy) in HU·mm² on the grid ``fy`` (rows) × ``fx`` (columns). Real, because the task is
        centred and symmetric."""
        fx, fy = np.atleast_1d(np.asarray(fx, float)), np.atleast_1d(np.asarray(fy, float))
        p = self.pixel_size
        if self.grid_size is None:
            x = self._support()
            X, Y = np.meshgrid(x, x)
            c = self.profile_at(np.hypot(X, Y))
            # separable DFT restricted to the task's support (c is even, so only cosines remain)
            ex = np.cos(2 * np.pi * np.outer(fx, x))
            ey = np.cos(2 * np.pi * np.outer(fy, x))
            return ey @ c @ ex.T * p * p
        N = int(self.grid_size)
        x = (np.arange(N) - N // 2) * p                       # centre on the pixel at index N//2
        X, Y = np.meshgrid(x, x)
        c = self.profile_at(np.hypot(X, Y))
        F = np.real(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(c)))) * p * p
        f = np.fft.fftshift(np.fft.fftfreq(N, p))
        from scipy.interpolate import RegularGridInterpolator
        it = RegularGridInterpolator((f, f), F, bounds_error=False, fill_value=0.0)
        FY, FX = np.meshgrid(fy, fx, indexing="ij")
        return it(np.stack([FY.ravel(), FX.ravel()], -1)).reshape(FY.shape)

    def W(self, fx, fy) -> np.ndarray:
        """Task function |T(fx, fy)|² (HU² mm⁴)."""
        return self.spectrum(fx, fy) ** 2

    def radial_spectrum(self, f) -> np.ndarray:
        """T along the fx axis (fy = 0) at radial frequencies ``f``; the task is circular."""
        return self.spectrum(f, [0.0])[0]

    def info(self) -> dict:
        return {"diameter": self.diameter, "shape": self.shape, "profile": self.profile,
                "n": self.n if self.profile == "designer" else None, "contrast": self.contrast,
                "pixel_size": self.pixel_size, "grid_size": self.grid_size or "match NPS", "fwhm": self.fwhm}
