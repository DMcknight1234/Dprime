"""Build an input form from a pydantic model (field type, bounds, unit and title come from the schema)."""
from __future__ import annotations

from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QSpinBox,
                               QToolButton,
                               QVBoxLayout, QWidget)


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


ENTRY_WIDTH = 96          # px: numeric entry boxes are this wide unless their text needs more


def compact(w: QWidget, min_text: str = "") -> QWidget:
    """Give an entry box a compact fixed width (combo boxes fit their longest item)."""
    if isinstance(w, QComboBox):
        w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
    elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
        fm = w.fontMetrics()
        need = max(fm.horizontalAdvance(t) for t in (min_text or "0", w.specialValueText() or "0")) + 40
        w.setFixedWidth(max(ENTRY_WIDTH, need))
    return w


def with_unit(w: QWidget, unit: str = "") -> QWidget:
    """The entry box with its unit as a label to the right (not inside the box)."""
    row = QWidget()
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    lay.addWidget(compact(w))
    if unit:
        lab = QLabel(unit)
        lab.setObjectName("unitLabel")
        lay.addWidget(lab)
    lay.addStretch(1)
    w.unit_label = unit                  # for tests / introspection
    return row


class ParamForm(QWidget):
    """Form for a pydantic ``BaseModel`` subclass. ``changed(name)`` fires when the user edits a field."""

    changed = Signal(str)

    def __init__(self, model_cls: type[BaseModel], parent=None):
        super().__init__(parent)
        self.model_cls = model_cls
        self._widgets: dict[str, QWidget] = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        main = QFormLayout()
        main.setContentsMargins(4, 4, 4, 4)
        main.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        outer.addLayout(main)
        # fields marked json_schema_extra={"advanced": True} go in a collapsed "Advanced options" section
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setObjectName("advancedToggle")
        self.advanced_toggle.setText("Advanced options")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced_toggle.setAutoRaise(True)
        self.advanced_toggle.toggled.connect(self.set_advanced_visible)
        self.advanced_box = QWidget()
        adv = QFormLayout(self.advanced_box)
        adv.setContentsMargins(4, 0, 4, 4)
        adv.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        has_advanced = False
        for name, info in model_cls.model_fields.items():
            extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
            layout = adv if extra.get("advanced") else main
            has_advanced |= layout is adv
            w = self._make_widget(name, info)
            self._widgets[name] = w
            if isinstance(w, QCheckBox):
                layout.addRow(w)
            else:
                layout.addRow((info.title or name) + ":", with_unit(w, extra.get("unit", "")))
            if info.description:
                w.setToolTip(info.description)
        outer.addWidget(self.advanced_toggle)
        outer.addWidget(self.advanced_box)
        self.advanced_toggle.setVisible(has_advanced)
        self.advanced_box.setVisible(False)
        # json_schema_extra={"enabled_if": {"other_field": value}} enables a field only for that value
        self._conditions = {}
        for name, info in model_cls.model_fields.items():
            extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
            if "enabled_if" in extra:
                self._conditions[name] = dict(extra["enabled_if"])
        if self._conditions:
            self.changed.connect(lambda _n: self._apply_conditions())
            self._apply_conditions()

    def _apply_conditions(self) -> None:
        vals = self.values()
        for name, cond in self._conditions.items():
            self._widgets[name].setEnabled(all(vals.get(k) == v for k, v in cond.items()))

    def set_advanced_visible(self, on: bool) -> None:
        self.advanced_toggle.blockSignals(True)
        self.advanced_toggle.setChecked(on)
        self.advanced_toggle.blockSignals(False)
        self.advanced_toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.advanced_box.setVisible(on)

    def is_advanced(self, name: str) -> bool:
        return self.advanced_box.isAncestorOf(self._widgets[name])

    def _make_widget(self, name: str, info: FieldInfo) -> QWidget:
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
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
            w.setDecimals(int(extra.get("decimals", 4)))     # json_schema_extra={"decimals": n} sets the precision
            eps = 10 ** -w.decimals()
            w.setRange(lo + eps * lo_x if lo is not None else -1e9, hi - eps * hi_x if hi is not None else 1e9)
            w.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
            w.setValue(float(default))
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda _v, n=name: self.changed.emit(n))
        else:
            raise TypeError(f"unsupported parameter type for {name!r}: {info.annotation}")
        if extra.get("special") and isinstance(w, (QSpinBox, QDoubleSpinBox)):
            w.setSpecialValueText(str(extra["special"]))      # shown instead of the minimum value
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
        if getattr(self, "_conditions", None):
            self._apply_conditions()
