"""Detectability index (d′) set-up: task definition (more steps — NPS, observer model — to follow)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from .nps import NPS
from .task import TaskSpec
from .ttf import TTF

Observer = Literal["NPW"]          # NPWE, NPWi, NPWEi to follow (eye filter, internal noise)


class TaskParams(BaseModel):
    """User parameters of the task function (TG-233 Eq. 8). The contrast comes from each selected TTF."""

    diameter: float = Field(5.0, title="Task size", gt=0, le=100,
                            json_schema_extra={"unit": "mm", "decimals": 2},
                            description="Task diameter D (for the designer profile, where the contrast reaches "
                                        "zero). TG-233 recommends 10, 5 and 1 mm")
    shape: Literal["circular"] = Field("circular", title="Shape")
    profile: Literal["rect", "designer"] = Field(
        "rect", title="Profile",
        description="rect: uniform contrast with a sharp edge. designer: C·(1 − (2r/D)²)ⁿ, a softer edge")
    n: float = Field(1.0, title="Designer exponent n", gt=0, le=10,
                     json_schema_extra={"decimals": 2, "enabled_if": {"profile": "designer"}},
                     description="Edge sharpness of the designer profile (TG-233: 1 recommended, 0.25–2); "
                                 "smaller n gives a sharper edge")
    # --- advanced ---
    pixel_size: float = Field(0.05, title="Task pixel size", gt=0, le=1,
                              json_schema_extra={"advanced": True, "unit": "mm", "decimals": 3},
                              description="Pixel size of the grid the task is drawn on (hard edge)")
    grid_size: int = Field(0, title="Task grid size", ge=0, le=20000,
                           json_schema_extra={"advanced": True, "unit": "px", "special": "Match NPS"},
                           description="Match NPS: the task spectrum is evaluated exactly at the NPS frequencies "
                                       "(the same as zero padding the task to the NPS field of view). "
                                       "A number N: an N × N task grid, its spectrum interpolated onto the NPS "
                                       "frequencies")

    def task(self, contrast: float) -> TaskSpec:
        return TaskSpec(diameter=self.diameter, profile=self.profile, n=self.n, contrast=float(contrast),
                        pixel_size=self.pixel_size, grid_size=self.grid_size or None, shape=self.shape)


@dataclass
class DprimeResult:
    """d′ of one task, TTF and NPS on the NPS's 2-D frequency grid."""

    dprime: float
    observer: str
    signal: float                  # ∬ |T|² TTF² df      (HU² mm²)
    noise: float                   # ∬ |T|² TTF² NPS df  (HU⁴ mm⁴)
    df: float                      # frequency cell area (mm⁻²)
    grid: tuple[int, int]          # NPS grid (ny, nx)
    f_max: float                   # largest radial frequency on the grid (corner)
    ttf_f_max: float               # last measured TTF frequency; TTF = 0 beyond it
    settings: dict = field(default_factory=dict)


def ttf_2d(ttf: TTF, fx, fy) -> np.ndarray:
    """The radial TTF rebuilt in 2-D assuming isotropy, TTF(√(fx² + fy²)); zero beyond the measured range."""
    F = np.hypot(*np.meshgrid(np.asarray(fx, float), np.asarray(fy, float)))
    return np.interp(F, ttf.f, ttf.ttf, left=float(ttf.ttf[0]), right=0.0)


def dprime(task: TaskSpec, ttf: TTF, nps: NPS, observer: Observer = "NPW") -> DprimeResult:
    """Detectability index of a non-prewhitening observer (TG-233 Eq. 10):

        d′² = [∬ |T|² TTF² df]² / ∬ |T|² TTF² NPS df

    evaluated on the measured 2-D NPS's own grid (the whole square, up to Nyquist along each axis), with
    the task spectrum T computed at those frequencies and the TTF rebuilt in 2-D (see ``ttf_2d``).
    """
    if observer != "NPW":
        raise ValueError(f"observer {observer!r} is not available yet")
    if nps.nps_2d is None or nps.fx is None or nps.fy is None:
        raise ValueError("this NPS has no 2-D spectrum (it was saved without one), so d′ cannot use it")
    fx, fy, N = np.asarray(nps.fx, float), np.asarray(nps.fy, float), np.asarray(nps.nps_2d, float)
    if N.shape != (fy.size, fx.size):
        raise ValueError("the NPS's 2-D spectrum does not match its frequency axes")
    df = (fx[1] - fx[0]) * (fy[1] - fy[0])
    S = task.W(fx, fy) * ttf_2d(ttf, fx, fy) ** 2           # |T|² TTF²
    signal = float(S.sum() * df)
    noise = float((S * N).sum() * df)
    if noise <= 0:
        raise ValueError("the noise term is zero: the NPS is zero wherever the task has signal")
    return DprimeResult(dprime=signal / np.sqrt(noise), observer=observer, signal=signal, noise=noise,
                        df=float(df), grid=N.shape, f_max=float(np.hypot(abs(fx).max(), abs(fy).max())),
                        ttf_f_max=float(ttf.f[-1]), settings={"task": task.info()})
