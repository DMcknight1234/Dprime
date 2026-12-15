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
