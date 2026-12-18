"""Detectability index (d′) set-up: task definition (more steps — NPS, observer model — to follow)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .task import TaskSpec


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
