"""In-plane TTF analysis module (circular rod edge)."""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from ..image import LoadedImage
from ..measure import measure_ttf
from .base import AnalysisModule, Marker, ModuleResult, Plot, ROIKind, Series, Value, slice_values

DEFAULT_ROI_RADIUS_MM = 12.0


class TTFParams(BaseModel):
    pixel_size: float = Field(1.0, title="Pixel size", gt=0, le=10, json_schema_extra={"unit": "mm"})
    inner_ratio: float = Field(0.5, title="Inner circle ratio", gt=0, lt=1,
                               description="Inner (rod-interior) radius as a fraction of the outer ROI radius")
    oversample: int = Field(5, title="ESF oversampling", ge=1, le=20,
                            description="Radial bins per pixel when building the edge spread function")
    refine_center: bool = Field(True, title="Refine centre")


class TTFModule(AnalysisModule):
    name = "ttf"
    title = "TTF"
    description = "In-plane task transfer function from a circular rod"
    roi_kind = ROIKind.CIRCLE
    roi_help = ("Double-click the rod centre to place the ROI circle, then drag its handle to resize it. The "
                "dashed inner circle must lie fully inside the rod; the rod edge must lie between the circles.")
    Params = TTFParams

    def default_params(self, image: LoadedImage | None = None) -> TTFParams:
        return TTFParams() if image is None else TTFParams(pixel_size=image.psize[0])

    def new_roi(self, image, params, x, y):
        ny, nx = image.shape
        r = DEFAULT_ROI_RADIUS_MM / params.pixel_size
        r = min(r, x, y, nx - 1 - x, ny - 1 - y)               # shrink to stay inside the image
        return None if r < 4 else (float(x), float(y), float(r))

    def run(self, image, rois, params, slices=None) -> ModuleResult:
        if rois is None:
            raise ValueError("draw the ROI circle on the rod first")
        cx, cy, r = rois
        ny, nx = image.shape
        if r < 4:
            raise ValueError("ROI radius must be at least 4 pixels")
        if cx - r < 0 or cy - r < 0 or cx + r > nx - 1 or cy + r > ny - 1:
            raise ValueError("the ROI circle must lie entirely inside the image")
        first, last = image.check_range(slices)
        roi_mm = r * params.pixel_size
        rod_mm = roi_mm * params.inner_ratio
        ttf = measure_ttf(image.stack((first, last)), (cx, cy), roi_mm, rod_mm, params.pixel_size,
                          oversample=params.oversample, refine_center=params.refine_center,
                          slice_thickness=image.slice_thickness, series_uid=image.series_uid,
                          slices=(first, last))
        ncx, ncy = ttf.stats["center"]
        nyq = 1 / (2 * params.pixel_size)
        edge = ttf.stats["edge_radius"]

        warnings = []
        if edge <= rod_mm:
            warnings.append(f"Rod edge found at {edge:.1f} mm, inside the inner circle ({rod_mm:.1f} mm): shrink "
                            "the inner ratio or the ROI so the inner circle lies fully inside the rod")
        if edge >= 0.85 * roi_mm:
            warnings.append(f"Rod edge found at {edge:.1f} mm, too close to the outer circle ({roi_mm:.1f} mm): "
                            "enlarge the ROI so background surrounds the rod")
        if ttf.f10 > nyq:
            warnings.append("f10 exceeds the Nyquist frequency")

        values = [
            Value("Contrast", ttf.contrast, "HU", ".1f"),
            Value("f50", ttf.f50, "1/mm"),
            Value("f10", ttf.f10, "1/mm"),
            Value("Background noise (SD per slice)", ttf.noise, "HU", ".2f"),
            Value("Centre (x, y)", f"{ncx:.2f}, {ncy:.2f}", "px"),
            Value("Edge radius", edge, "mm", ".2f"),
            Value("Outer ROI radius", roi_mm, "mm", ".2f"),
            Value("Inner circle radius", rod_mm, "mm", ".2f"),
            Value("Pixel size", params.pixel_size, "mm", ".4g"),
            Value("Nyquist frequency", nyq, "1/mm"),
            *slice_values(image, first, last),
        ]
        series = [Series(ttf.f, ttf.ttf, "TTF")]
        markers = [Marker("h", 0.5, None, "dot"), Marker("h", 0.1, None, "dot"),
                   Marker("v", nyq, f"Nyquist = {nyq:.2f} mm⁻¹", "dash")]
        for level, val in ((0.5, ttf.f50), (0.1, ttf.f10)):
            if np.isfinite(val):
                series.append(Series(np.array([val]), np.array([level]), f"f{int(level * 100)} = {val:.3f} mm⁻¹",
                                     "points"))
        plot = Plot(title=f"TTF — f50 = {ttf.f50:.3f} mm⁻¹", xlabel="Spatial frequency (mm⁻¹)", ylabel="TTF",
                    series=series, markers=markers, xlim=(0.0, float(min(ttf.f[-1], 2 * nyq))), ylim=(0.0, 1.1))
        return ModuleResult(values=values, plot=plot, warnings=warnings, rois=(ncx, ncy, r), data=ttf)
