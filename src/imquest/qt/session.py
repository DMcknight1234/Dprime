"""TTFs (and later NPSs) available to the d′ tab: measured in this session or loaded from files."""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ..ttf import TTF


@dataclass
class TTFEntry:
    id: int
    name: str                  # ROI name or file name
    ttf: TTF
    source: str                # "measured" or "file"
    detail: str = ""           # series description and time, or the file path
    created: float = field(default_factory=time.time)

    @property
    def label(self) -> str:
        return f"{self.name} · {self.detail}" if self.detail else self.name


class SessionStore(QObject):
    ttfsChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ttfs: list[TTFEntry] = []
        self._ids = itertools.count(1)

    def add_ttf(self, ttf: TTF, name: str, source: str, detail: str = "") -> TTFEntry:
        entry = TTFEntry(next(self._ids), name, ttf, source, detail)
        self.ttfs.append(entry)
        self.ttfsChanged.emit()
        return entry

    def add_measured(self, result, image) -> list[TTFEntry]:
        """Add every TTF of a TTF-module result (one per ROI)."""
        if image is None:
            series = ""
        elif image.n_series > 1:
            series = f"{image.n_series} series"
        else:
            series = image.segments[0].description or "series"
        detail = f"{series}, {time.strftime('%H:%M:%S')}"
        ttfs = [g.data for g in result.groups] if result.groups else [result.data]
        added = []
        for t in ttfs:
            if isinstance(t, TTF):
                entry = TTFEntry(next(self._ids), t.name or "TTF", t, "measured", detail)
                self.ttfs.append(entry)
                added.append(entry)
        if added:
            self.ttfsChanged.emit()
        return added

    def load_ttf(self, path: str | Path) -> TTFEntry:
        ttf = TTF.load(path)
        return self.add_ttf(ttf, ttf.name or Path(path).stem, "file", str(path))

    def remove(self, entry_id: int) -> None:
        self.ttfs = [e for e in self.ttfs if e.id != entry_id]
        self.ttfsChanged.emit()

    def get(self, entry_id: int) -> TTFEntry | None:
        return next((e for e in self.ttfs if e.id == entry_id), None)
