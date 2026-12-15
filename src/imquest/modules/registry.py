"""Module discovery.

Third-party (or future built-in) modules register under the ``imquest.modules`` entry-point group:

    [project.entry-points."imquest.modules"]
    mymodule = "mypackage.mymodule:MyModule"

The built-in modules are also listed here so that a source checkout works without installation.
"""
from __future__ import annotations

from importlib.metadata import entry_points

from .base import AnalysisModule
from .nps import NPSModule
from .ttf import TTFModule

GROUP = "imquest.modules"
_BUILTIN: list[type[AnalysisModule]] = [NPSModule, TTFModule]


def discover() -> list[AnalysisModule]:
    """Instantiate every registered module (built-ins first, then entry points), de-duplicated by name."""
    classes: dict[str, type[AnalysisModule]] = {c.name: c for c in _BUILTIN}
    for ep in entry_points(group=GROUP):
        try:
            cls = ep.load()
        except Exception as exc:                          # noqa: BLE001 - a broken plug-in must not break the app
            import warnings
            warnings.warn(f"could not load imquest module {ep.name!r}: {exc}", stacklevel=2)
            continue
        if isinstance(cls, type) and issubclass(cls, AnalysisModule):
            classes.setdefault(cls.name, cls)
    return [c() for c in classes.values()]


def get(name: str) -> AnalysisModule:
    for m in discover():
        if m.name == name:
            return m
    raise KeyError(f"no imquest module named {name!r}")
