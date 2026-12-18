"""TTFs and NPSs available to the d′ tab: measured in this session or loaded from files."""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ..nps import NPS
from ..ttf import TTF


@dataclass
class Entry:
    id: int
    name: str                  # ROI name, series or file name
    obj: TTF | NPS
    source: str                # "measured" or "file"
    detail: str = ""           # series description and time, or the file path
    created: float = field(default_factory=time.time)

    @property
    def ttf(self) -> TTF:
        return self.obj

    @property
    def nps(self) -> NPS:
        return self.obj

    @property
    def label(self) -> str:
        return f"{self.name} · {self.detail}" if self.detail else self.name


TTFEntry = NPSEntry = Entry


def _series_text(image) -> str:
    if image is None:
        return ""
    if image.n_series > 1:
        return f"{image.n_series} series"
    return image.segments[0].description or "series"


class SessionStore(QObject):
    ttfsChanged = Signal()
    npssChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ttfs: list[Entry] = []
        self.npss: list[Entry] = []
        self._ids = itertools.count(1)

    # ------------------------------------------------------------------ TTF
    def add_ttf(self, ttf: TTF, name: str, source: str, detail: str = "") -> Entry:
        entry = Entry(next(self._ids), name, ttf, source, detail)
        self.ttfs.append(entry)
        self.ttfsChanged.emit()
        return entry

    def add_measured(self, result, image) -> list[Entry]:
        """Add every TTF of a TTF-module result (one per ROI)."""
        detail = f"{_series_text(image)}, {time.strftime('%H:%M:%S')}"
        ttfs = [g.data for g in result.groups] if result.groups else [result.data]
        added = []
        for t in ttfs:
            if isinstance(t, TTF):
                entry = Entry(next(self._ids), t.name or "TTF", t, "measured", detail)
                self.ttfs.append(entry)
                added.append(entry)
        if added:
            self.ttfsChanged.emit()
        return added

    def load_ttf(self, path: str | Path) -> Entry:
        ttf = TTF.load(path)
        return self.add_ttf(ttf, ttf.name or Path(path).stem, "file", str(path))

    # ------------------------------------------------------------------ NPS
    def add_nps(self, nps: NPS, name: str, source: str, detail: str = "") -> Entry:
        entry = Entry(next(self._ids), name, nps, source, detail)
        self.npss.append(entry)
        self.npssChanged.emit()
        return entry

    def add_measured_nps(self, result, image) -> Entry | None:
        nps = result.data
        if not isinstance(nps, NPS):
            return None
        k = sum(1 for e in self.npss if e.source == "measured") + 1
        return self.add_nps(nps, f"NPS {k}", "measured",
                            f"{_series_text(image)}, {time.strftime('%H:%M:%S')}")

    def load_nps(self, path: str | Path) -> Entry:
        nps = NPS.load(path)
        if nps.nps_2d is None:
            raise ValueError("the file has no 2-D NPS, which d′ needs")
        return self.add_nps(nps, Path(path).stem, "file", str(path))

    # --------------------------------------------------------------- common
    def remove(self, entry_id: int) -> None:
        if any(e.id == entry_id for e in self.ttfs):
            self.ttfs = [e for e in self.ttfs if e.id != entry_id]
            self.ttfsChanged.emit()
        elif any(e.id == entry_id for e in self.npss):
            self.npss = [e for e in self.npss if e.id != entry_id]
            self.npssChanged.emit()

    def rename(self, entry_id: int, name: str) -> None:
        for lst, sig in ((self.ttfs, self.ttfsChanged), (self.npss, self.npssChanged)):
            for e in lst:
                if e.id == entry_id:
                    e.name = name
                    sig.emit()

    def get(self, entry_id: int) -> Entry | None:
        return next((e for e in self.ttfs + self.npss if e.id == entry_id), None)
