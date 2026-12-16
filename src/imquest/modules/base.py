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
    CIRCLES = "circles"  # list of CircleROI: several named circles, each measured separately


@dataclass
class CircleROI:
    """A named circular ROI in pixel coordinates (pixel centres at integers)."""

    cx: float
    cy: float
    r: float
    name: str = ""

    def moved(self, cx: float, cy: float) -> "CircleROI":
        return CircleROI(float(cx), float(cy), self.r, self.name)

    def to_dict(self) -> dict:
        return {"cx": self.cx, "cy": self.cy, "r": self.r, "name": self.name}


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
    group: int | None = None      # index of the ROI this curve belongs to (front ends colour by ROI)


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
                            "label": s.label, "kind": s.kind, "group": s.group} for s in self.series],
                "markers": [{"orientation": m.orientation, "value": float(m.value), "label": m.label,
                             "style": m.style} for m in self.markers],
                "xlim": self.xlim, "ylim": self.ylim}


@dataclass
class ResultGroup:
    """Results for one ROI (e.g. one rod) when a module measures several ROIs separately."""

    name: str
    roi_index: int                # position of the ROI in the list passed to run()
    values: list[Value]
    data: Any = None              # native result object for this ROI

    def to_dict(self) -> dict:
        return {"name": self.name, "roi_index": self.roi_index, "values": [v.to_dict() for v in self.values]}


@dataclass
class ModuleResult:
    """``values`` are shared rows; ``groups`` (if any) hold one column of rows per ROI."""

    values: list[Value]
    plot: Plot | None = None
    warnings: list[str] = field(default_factory=list)
    extra_plots: list[Plot] = field(default_factory=list)    # shown as further tabs (e.g. ESF, LSF)
    rois: Any = None              # ROI geometry the module wants shown after the run (e.g. refined centre)
    slice_rois: dict | None = None    # optional per-slice ROI geometry {global slice index: roi}
    data: Any = None              # native result object (NPS, TTF, ...); with groups, the first group's
    groups: list[ResultGroup] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-serialisable description (everything except ``data``)."""
        out: dict[str, Any] = {"values": [v.to_dict() for v in self.values], "warnings": list(self.warnings),
                               "groups": [g.to_dict() for g in self.groups]}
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
    def run(self, image: LoadedImage, rois, params: BaseModel, slices=None) -> ModuleResult:
        """Run the analysis on the selected slices.

        ``slices`` is ``None`` (all), an inclusive 0-based ``(first, last)`` tuple, or a list of slice
        indices (which may span several series; see :meth:`LoadedImage.resolve`). The same 2-D ROIs
        apply to every slice. Raise ``ValueError`` with a user-readable message for invalid input.
        """

    def export(self, result: ModuleResult, path: str | Path) -> list[str]:
        """Write a result to ``.csv`` or ``.npz`` and return the files written (default: delegate to the
        native result object)."""
        if result.data is None:
            raise ValueError("this result has nothing to export")
        (result.data.save if str(path).lower().endswith(".npz") else result.data.to_csv)(path)
        return [str(path)]


def slice_values(image: LoadedImage, idx) -> list[Value]:
    """Standard table rows describing which slices (of which series) a measurement used."""
    idx = np.asarray(idx)
    labels = image.series_labels()[idx]
    used = [k for k in range(image.n_series) if np.any(labels == k)]
    out = [Value("Slices used", f"{idx.size} (from {len(used)} series)" if image.n_series > 1
                 else _range_text(idx - image.segments[0].start, image.segments[0].n))]
    for k in used:
        seg = image.segments[k]
        sel = idx[labels == k]
        local = sel - seg.start
        z = image.positions[sel]
        ztext = f" · z {z.min():.2f} to {z.max():.2f} mm" if seg.n > 1 and np.all(np.isfinite(z)) else ""
        if image.n_series > 1:
            out.append(Value(f"Series {k + 1}: {seg.description or seg.uid}",
                             _range_text(local, seg.n) + ztext))
        elif ztext:
            out.append(Value("z range", f"{z.min():.2f} to {z.max():.2f}", "mm"))
    thick = {round(s.slice_thickness, 3) for k, s in enumerate(image.segments)
             if k in used and np.isfinite(s.slice_thickness)}
    if len(thick) == 1:
        out.append(Value("Slice thickness", thick.pop(), "mm", ".2f"))
    elif thick:
        out.append(Value("Slice thickness", ", ".join(f"{t:g}" for t in sorted(thick)), "mm"))
    return out


def _range_text(local: np.ndarray, n: int) -> str:
    """'8 (1–8 of 8)' for a contiguous run, else '5 of 8 (1–3, 6–7)'."""
    local = np.sort(local)
    runs, begin = [], local[0]
    for a, b in zip(local[:-1], local[1:]):
        if b != a + 1:
            runs.append((begin, a))
            begin = b
    runs.append((begin, local[-1]))
    parts = ", ".join(f"{a + 1}–{b + 1}" if b > a else f"{a + 1}" for a, b in runs)
    return f"{local.size} ({parts} of {n})" if len(runs) == 1 else f"{local.size} of {n} ({parts})"
