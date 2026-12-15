"""Analysis-module interface.

A *module* is one analysis (NPS, TTF, ...). It declares

* ``Params``  - a pydantic model; user interfaces build their forms from it,
* ``roi_kind`` - which kind of ROI it needs, and
* ``run(image, rois, params)`` - returns a :class:`ModuleResult` made only of plain data
  (values table, plot description, warnings), so any front end - Qt today, a web UI
  later - can render it without knowing anything about the module.

New modules subclass :class:`AnalysisModule` and register under the ``imquest.modules``
entry-point group (see ``registry.py``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel

from ..image import LoadedImage


class ROIKind(str, Enum):
    RECTS = "rects"      # list of (x, y, w, h): top-left pixel index and size, all the same size
    CIRCLE = "circle"    # (cx, cy, radius): centre and radius in pixel coordinates (pixel centres at integers)


@dataclass(frozen=True)
class Value:
    label: str
    value: str | float | int
    unit: str = ""
    fmt: str = ".3f"

    def text(self) -> str:
        if isinstance(self.value, (int, float, np.integer, np.floating)) and not isinstance(self.value, bool):
            return format(float(self.value), self.fmt) if isinstance(self.value, (float, np.floating)) \
                else str(int(self.value))
        return str(self.value)

    def to_dict(self) -> dict:
        v = self.value
        v = float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, np.integer) else v
        return {"label": self.label, "value": v, "text": self.text(), "unit": self.unit}


@dataclass
class Series:
    x: np.ndarray
    y: np.ndarray
    label: str | None = None
    kind: str = "line"            # "line" or "points"


@dataclass
class Marker:
    orientation: str              # "v" (vertical line at x = value) or "h" (horizontal line at y = value)
    value: float
    label: str | None = None
    style: str = "dash"           # "dash", "dot" or "solid"


@dataclass
class Plot:
    title: str
    xlabel: str
    ylabel: str
    series: list[Series] = field(default_factory=list)
    markers: list[Marker] = field(default_factory=list)
    xlim: tuple[float, float | None] | None = None
    ylim: tuple[float, float | None] | None = None
    name: str | None = None       # short tab label (defaults to the title)

    def to_dict(self) -> dict:
        return {"title": self.title, "name": self.name, "xlabel": self.xlabel, "ylabel": self.ylabel,
                "series": [{"x": np.asarray(s.x, float).tolist(), "y": np.asarray(s.y, float).tolist(),
                            "label": s.label, "kind": s.kind} for s in self.series],
                "markers": [{"orientation": m.orientation, "value": float(m.value), "label": m.label,
                             "style": m.style} for m in self.markers],
                "xlim": self.xlim, "ylim": self.ylim}


@dataclass
class ModuleResult:
    values: list[Value]
    plot: Plot | None = None
    warnings: list[str] = field(default_factory=list)
    extra_plots: list[Plot] = field(default_factory=list)    # shown as further tabs (e.g. ESF, LSF)
    rois: Any = None              # ROI geometry the module wants shown after the run (e.g. refined centre)
    data: Any = None              # native result object (NPS, TTF, ...), used for export

    def to_dict(self) -> dict:
        """JSON-serialisable description (everything except ``data``)."""
        out: dict[str, Any] = {"values": [v.to_dict() for v in self.values], "warnings": list(self.warnings)}
        if self.plot is not None:
            out["plot"] = self.plot.to_dict()
        out["extra_plots"] = [p.to_dict() for p in self.extra_plots]
        return out


class AnalysisModule(ABC):
    name: ClassVar[str]
    title: ClassVar[str]
    description: ClassVar[str] = ""
    roi_kind: ClassVar[ROIKind]
    roi_help: ClassVar[str] = ""
    Params: ClassVar[type[BaseModel]]

    def default_params(self, image: LoadedImage | None = None) -> BaseModel:
        """Default parameters, optionally taking values (e.g. pixel size) from the image."""
        return self.Params()

    @abstractmethod
    def new_roi(self, image: LoadedImage, params: BaseModel, x: float, y: float):
        """ROI geometry for a user action at pixel coordinates (x, y), or ``None`` if it cannot be placed."""

    @abstractmethod
    def run(self, image: LoadedImage, rois, params: BaseModel,
            slices: tuple[int, int] | None = None) -> ModuleResult:
        """Run the analysis on the inclusive, 0-based slice range ``slices`` (``None`` = all slices).

        The same 2-D ROIs apply to every slice. Raise ``ValueError`` with a user-readable message for
        invalid input.
        """

    def export(self, result: ModuleResult, path: str | Path) -> None:
        """Write a result to ``.csv`` or ``.npz`` (default: delegate to the native result object)."""
        if result.data is None:
            raise ValueError("this result has nothing to export")
        (result.data.save if str(path).lower().endswith(".npz") else result.data.to_csv)(path)


def slice_values(image: LoadedImage, first: int, last: int) -> list[Value]:
    """Standard table rows describing which slices a measurement used."""
    n = last - first + 1
    out = [Value("Slices used", f"{n} ({first + 1}–{last + 1} of {image.n_slices})")]
    if image.n_slices > 1 and np.all(np.isfinite(image.positions)):
        z0, z1 = image.positions[first], image.positions[last]
        out.append(Value("z range", f"{z0:.2f} to {z1:.2f}", "mm"))
    if np.isfinite(image.slice_thickness):
        out.append(Value("Slice thickness", image.slice_thickness, "mm", ".2f"))
    return out
