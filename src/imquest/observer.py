"""Model-observer detectability index (d') for CT, following AAPM TG-233.

Supported models (as in the MATLAB tool): NPW, NPWE (adds an eye filter),
NPWi (adds internal noise) and NPWEi (both).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cached_property

import numpy as np
from scipy.stats import norm

from .nps import NPS, Mode
from .task import TaskFunction
from .ttf import TTF


class Model(str, Enum):
    NPW = "NPW"
    NPWE = "NPWE"
    NPWI = "NPWi"
    NPWEI = "NPWEi"

    @classmethod
    def parse(cls, value: "str | Model") -> "Model":
        if isinstance(value, cls):
            return value
        for m in cls:
            if m.value.lower() == str(value).lower():
                return m
        raise ValueError(f"unknown model {value!r}; choose from {[m.value for m in cls]}")

    @property
    def uses_eye_filter(self) -> bool:
        return self in (Model.NPWE, Model.NPWEI)

    @property
    def adds_internal_noise(self) -> bool:
        return self in (Model.NPWI, Model.NPWEI)


def visual_response(fr: np.ndarray, fov: float, displayed_size: float,
                    viewing_distance: float, mode: str = "saunders") -> np.ndarray:
    """Human visual response ("eye filter") on a grid of image frequencies.

    ``fr`` is radial frequency in cycles/mm of the *image*; it is converted to
    cycles/degree at the observer using the display magnification
    (``displayed_size / fov``) and ``viewing_distance`` (mm).

    NOTE: the MATLAB implementation of this function lives in the ``ImageQuality``
    submodule, which was not part of the source archive. This is the standard
    ``E(f) = f^1.3 exp(-c f^2)`` form with ``c = 0.04`` (peak near 4 cycles/deg),
    normalised to a peak of 1. Please verify against the original.
    """
    if mode.lower() != "saunders":
        raise NotImplementedError(
            f"eye filter mode {mode!r} is not implemented; only 'saunders' is available")
    c = 0.04
    f_display = fr * fov / displayed_size                      # cycles/mm on the display
    f_deg = f_display * viewing_distance * np.pi / 180.0       # cycles/degree
    f_peak = np.sqrt(1.3 / (2 * c))
    peak = f_peak**1.3 * np.exp(-c * f_peak**2)
    return f_deg**1.3 * np.exp(-c * f_deg**2) / peak


@dataclass(frozen=True)
class Detectability:
    """Detectability index for a task, TTF, NPS and observer model.

    Parameters mirror ``imquest_Dprime``: ``pixel_pitch`` (mm) and ``zoom`` describe
    the display, ``viewing_distance`` is in mm, ``alpha`` scales internal noise.
    """

    task: TaskFunction
    ttf: TTF
    nps: NPS
    model: Model | str = Model.NPW
    noise_mode: Mode = "auto"
    pixel_pitch: float = 0.2
    zoom: float = 3.0
    viewing_distance: float = 500.0
    eye_filter_mode: str = "saunders"
    alpha: float = 5.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", Model.parse(self.model))

    # -- pieces -----------------------------------------------------------
    @property
    def displayed_image_size(self) -> float:
        return self.zoom * self.task.n_pixels * self.pixel_pitch

    @cached_property
    def eye_filter(self) -> np.ndarray:
        if not self.model.uses_eye_filter:
            return np.ones((self.task.n_pixels,) * 2)
        return visual_response(self.task.freq_radius, self.task.fov,
                               self.displayed_image_size, self.viewing_distance,
                               self.eye_filter_mode)

    @cached_property
    def internal_noise(self) -> np.ndarray:
        shape = (self.task.n_pixels,) * 2
        if not self.model.adds_internal_noise:
            return np.zeros(shape)
        return np.full(shape, self.alpha * (self.viewing_distance / 1000) ** 2
                       * self.nps.noise ** 2)

    # -- results ----------------------------------------------------------
    @cached_property
    def dprime(self) -> float:
        t, n = self.task, (self.task.n_pixels,) * 2
        W = t.W
        T = self.ttf.resampled_2d(t.psize, n)
        S = self.nps.resampled_2d(t.psize, n, self.noise_mode)
        E, I = self.eye_filter, self.internal_noise
        df2 = t.df * t.df
        num = (np.sum(W * T**2 * E**2) * df2) ** 2
        den = np.sum(W * T**2 * E**4 * S + I) * df2
        return float(np.sqrt(num / den))

    @property
    def auc(self) -> float:
        """Area under the ROC curve, assuming normally distributed test statistics."""
        return float(norm.cdf(self.dprime / np.sqrt(2)))

    @property
    def cnr(self) -> float:
        return self.task.contrast / self.nps.noise

    def image(self, rng=None) -> np.ndarray:
        """Example image: the task blurred by the TTF plus correlated noise."""
        t = self.task
        blurred = self.ttf.blur(t.image, t.psize)
        return blurred + self.nps.correlated_noise(t.psize, (t.n_pixels,) * 2,
                                                   self.noise_mode, rng)

    def summary(self) -> dict:
        return {
            "dprime": self.dprime, "auc": self.auc, "model": self.model.value,
            "task_contrast": self.task.contrast, "task_cnr": self.cnr,
            "task_diameter": self.task.diameter, "task_profile": self.task.profile,
            "nps_noise": self.nps.noise, "nps_fpeak": self.nps.fpeak, "nps_fav": self.nps.fav,
            "ttf_contrast": self.ttf.contrast, "ttf_f10": self.ttf.f10, "ttf_f50": self.ttf.f50,
            "ttf_psize": self.ttf.psize, "ttf_slice_thickness": self.ttf.slice_thickness,
            "ttf_series_uid": self.ttf.series_uid, "nps_series_uid": self.nps.series_uid,
        }
