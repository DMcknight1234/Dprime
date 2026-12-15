"""Build an input form from a pydantic model (field type, bounds, unit and title come from the schema)."""
from __future__ import annotations

from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QSpinBox, QWidget


def _bounds(info: FieldInfo) -> tuple[float | None, float | None, bool, bool]:
    lo = hi = None
    lo_x = hi_x = False
    for m in info.metadata:
        if hasattr(m, "ge"):
            lo, lo_x = m.ge, False
        if hasattr(m, "gt"):
            lo, lo_x = m.gt, True
        if hasattr(m, "le"):
            hi, hi_x = m.le, False
        if hasattr(m, "lt"):
            hi, hi_x = m.lt, True
    return lo, hi, lo_x, hi_x


class ParamForm(QWidget):
    """Form for a pydantic ``BaseModel`` subclass. ``changed(name)`` fires when the user edits a field."""

    changed = Signal(str)

    def __init__(self, model_cls: type[BaseModel], parent=None):
        super().__init__(parent)
        self.model_cls = model_cls
        self._widgets: dict[str, QWidget] = {}
        layout = QFormLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for name, info in model_cls.model_fields.items():
            w = self._make_widget(name, info)
            self._widgets[name] = w
            if isinstance(w, QCheckBox):
                layout.addRow(w)
            else:
                layout.addRow((info.title or name) + ":", w)
            if info.description:
                w.setToolTip(info.description)

    def _make_widget(self, name: str, info: FieldInfo) -> QWidget:
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
        unit = extra.get("unit", "")
        lo, hi, lo_x, hi_x = _bounds(info)
        default = info.default
        if get_origin(info.annotation) is Literal:
            w = QComboBox()
            w.addItems([str(v) for v in get_args(info.annotation)])
            w.setCurrentText(str(default))
            w.currentIndexChanged.connect(lambda _i, n=name: self.changed.emit(n))
            w.setObjectName(f"param_{name}")
            return w
        if info.annotation is bool:
            w = QCheckBox(info.title or name)
            w.setChecked(bool(default))
            w.toggled.connect(lambda _v, n=name: self.changed.emit(n))
        elif info.annotation is int:
            w = QSpinBox()
            w.setRange(int(lo + lo_x) if lo is not None else -10**6, int(hi - hi_x) if hi is not None else 10**6)
            w.setValue(int(default))
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda _v, n=name: self.changed.emit(n))
        elif info.annotation is float:
            w = QDoubleSpinBox()
            w.setDecimals(4)
            eps = 10 ** -w.decimals()
            w.setRange(lo + eps * lo_x if lo is not None else -1e9, hi - eps * hi_x if hi is not None else 1e9)
            w.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
            w.setValue(float(default))
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda _v, n=name: self.changed.emit(n))
        else:
            raise TypeError(f"unsupported parameter type for {name!r}: {info.annotation}")
        if unit and not isinstance(w, QCheckBox):
            w.setSuffix(f" {unit}")
        w.setObjectName(f"param_{name}")
        return w

    def widget(self, name: str) -> QWidget:
        return self._widgets[name]

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, w in self._widgets.items():
            if isinstance(w, QCheckBox):
                out[name] = w.isChecked()
            elif isinstance(w, QComboBox):
                out[name] = w.currentText()
            else:
                out[name] = w.value()
        return out

    def model(self) -> BaseModel:
        """The current values as a validated model (raises ``pydantic.ValidationError``)."""
        return self.model_cls(**self.values())

    def set_values(self, **values: Any) -> None:
        for name, v in values.items():
            w = self._widgets.get(name)
            if w is None:
                continue
            w.blockSignals(True)
            if isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, QComboBox):
                w.setCurrentText(str(v))
            else:
                w.setValue(v)
            w.blockSignals(False)
