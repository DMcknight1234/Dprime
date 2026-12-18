"""Detectability index (d′) set-up: task definition (more steps — NPS, observer model — to follow)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from .nps import NPS
from .task import TaskSpec
from .ttf import TTF

Observer = Literal["NPW", "NPWE"]          # NPWi, NPWEi to follow (internal noise)
EyeModel = Literal["eckstein", "saunders", "burgess", "gang", "custom"]

_DEG_AT_400MM = 400 * np.pi / 180            # mm of screen per degree at 40 cm

# E(ρ) = ρⁿ · exp(−c·ρᵃ), ρ in cycles/degree. Used unsquared; d′ applies E² (signal) and E⁴ (noise).
EYE_PRESETS: dict[str, dict] = {
    "eckstein": {"label": "Eckstein 2003", "n": 1.5, "c": 0.98, "a": 0.68,
                     "note": "Eckstein et al., Opt. Express 11:460 (2003), Eq. 4; c in cycles/degree "
                          "(the filter imQuest's code uses)"},
    "saunders": {"label": "Saunders 2006", "n": 1.5, "c": 3.22 / _DEG_AT_400MM ** 0.68, "a": 0.68,
                     "note": "Saunders & Samei, Med. Phys. 33:308 (2006), Eq. 4: c = 3.22 with ρ in cycles/mm "
                          "at a 40 cm viewing distance, converted here to cycles/degree (peak 4.0 cycles/degree)"},
    "burgess": {"label": "Burgess 1994", "n": 1.3, "c": 1.3 / (2 * 4.0 ** 2), "a": 2.0,
                    "note": "Burgess, JOSA A 11:1237 (1994): n = 1.3, a = 2, c set for a 4 cycles/degree peak"},
    "gang": {"label": "Gang 2011", "n": 1.0, "c": 1 / 4.0, "a": 1.0,
                 "note": "Gang et al., Med. Phys. 38:1754 (2011): n = a = 1, c set for a 4 cycles/degree peak"},
    "custom": {"label": "Custom", "n": 1.5, "c": 0.98, "a": 0.68, "note": "User-defined n, c, a"},
}


class ObserverParams(BaseModel):
    """Observer model and, for NPWE, the eye filter and viewing conditions."""

    observer: Observer = "NPW"
    eye_model: EyeModel = "eckstein"
    n: float = Field(1.5, gt=0, le=10)       # used only for the custom model; presets fix n, c, a
    c: float = Field(0.98, gt=0, le=100)
    a: float = Field(0.68, gt=0, le=10)
    pixel_pitch: float = Field(0.2, gt=0, le=5, description="Display pixel pitch (mm)")
    zoom: float = Field(3.0, gt=0, le=100, description="Display pixels per image pixel")
    distance: float = Field(500.0, gt=0, le=5000, description="Viewing distance (mm)")

    def constants(self) -> tuple[float, float, float]:
        if self.eye_model == "custom":
            return self.n, self.c, self.a
        p = EYE_PRESETS[self.eye_model]
        return p["n"], p["c"], p["a"]

    def peak_cpd(self) -> float:
        n, c, a = self.constants()
        return (n / (a * c)) ** (1 / a)

    def magnification(self, image_psize: float) -> float:
        """Display mm per image mm."""
        return self.pixel_pitch * self.zoom / image_psize

    def cpd_per_mm(self, image_psize: float) -> float:
        """ρ (cycles/degree) per image frequency f (mm⁻¹): ρ = f·R·π / (180·M)."""
        return self.distance * np.pi / 180 / self.magnification(image_psize)

    def peak_mm(self, image_psize: float) -> float:
        return self.peak_cpd() / self.cpd_per_mm(image_psize)

    def eye_filter(self, F, image_psize: float) -> np.ndarray:
        """E at image frequencies F (mm⁻¹), normalised to a peak of 1."""
        n, c, a = self.constants()
        rho = np.asarray(F, float) * self.cpd_per_mm(image_psize)
        peak = self.peak_cpd()
        return rho ** n * np.exp(-c * rho ** a) / (peak ** n * np.exp(-c * peak ** a))

    def info(self) -> dict:
        if self.observer == "NPW":
            return {"observer": "NPW"}
        n, c, a = self.constants()
        return {"observer": self.observer, "eye_model": EYE_PRESETS[self.eye_model]["label"], "n": n, "c": c,
                "a": a, "peak_cycles_per_degree": self.peak_cpd(), "pixel_pitch_mm": self.pixel_pitch,
                "zoom": self.zoom, "viewing_distance_mm": self.distance}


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


def dprime(task: TaskSpec, ttf: TTF, nps: NPS, observer: Observer | ObserverParams = "NPW") -> DprimeResult:
    """Detectability index of a non-prewhitening observer, NPW (TG-233 Eq. 10) or NPWE:

        d′² = [∬ |T|² TTF² E² df]² / ∬ |T|² TTF² E⁴ NPS df        (E = 1 for NPW)

    E is the eye filter (``ObserverParams.eye_filter``) at the NPS frequencies, with the display
    magnification taken from the NPS's pixel size. E² and E⁴ follow from the NPWE template
    s·|E|² (Eckstein et al. 2003, Eq. 3).

    evaluated on the measured 2-D NPS's own grid (the whole square, up to Nyquist along each axis), with
    the task spectrum T computed at those frequencies and the TTF rebuilt in 2-D (see ``ttf_2d``).
    """
    obs = observer if isinstance(observer, ObserverParams) else ObserverParams(observer=observer)
    if nps.nps_2d is None or nps.fx is None or nps.fy is None:
        raise ValueError("this NPS has no 2-D spectrum (it was saved without one), so d′ cannot use it")
    fx, fy, N = np.asarray(nps.fx, float), np.asarray(nps.fy, float), np.asarray(nps.nps_2d, float)
    if N.shape != (fy.size, fx.size):
        raise ValueError("the NPS's 2-D spectrum does not match its frequency axes")
    df = (fx[1] - fx[0]) * (fy[1] - fy[0])
    S = task.W(fx, fy) * ttf_2d(ttf, fx, fy) ** 2           # |T|² TTF²
    if obs.observer == "NPWE":
        E2 = obs.eye_filter(np.hypot(*np.meshgrid(fx, fy)), float(nps.psize[0])) ** 2
        S, N = S * E2, N * E2                                # numerator E², denominator E⁴
    signal = float(S.sum() * df)
    noise = float((S * N).sum() * df)
    if noise <= 0:
        raise ValueError("the noise term is zero: the NPS is zero wherever the task has signal")
    obs_info = obs.info()
    if obs.observer == "NPWE":
        ps = float(nps.psize[0])
        obs_info |= {"peak_mm": obs.peak_mm(ps), "magnification": obs.magnification(ps)}
    return DprimeResult(dprime=signal / np.sqrt(noise), observer=obs.observer, signal=signal, noise=noise,
                        df=float(df), grid=N.shape, f_max=float(np.hypot(abs(fx).max(), abs(fy).max())),
                        ttf_f_max=float(ttf.f[-1]), settings={"task": task.info(), "observer": obs_info})
