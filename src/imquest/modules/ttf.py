"""In-plane TTF analysis module (circular rod edge, Chen et al. 2014 method)."""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ..image import LoadedImage
from ..measure import measure_ttf
from ..measure.ttf import CNR_TARGET
from .base import AnalysisModule, Marker, ModuleResult, Plot, ROIKind, Series, Value, slice_values


class TTFParams(BaseModel):
    pixel_size: float = Field(1.0, title="Pixel size", gt=0, le=10, json_schema_extra={"unit": "mm"})
    rod_diameter: float = Field(25.4, title="Rod diameter", gt=0, le=200, json_schema_extra={"unit": "mm"},
                                description="Nominal diameter of the rod insert (25.4 mm for the Mercury "
                                            "phantom). Used to build the idealised rod for centre finding.")
    center_mode: Literal["per slice", "linear fit", "mean"] = Field(
        "per slice", title="Centre",
        description="per slice: each slice uses its own centre. linear fit: centres fitted by a straight line "
                    "through the slices of each series (steadier at low CNR; follows a tilted rod). mean: one "
                    "centre per series.")
    upsample: int = Field(10, title="Centre upsampling", ge=2, le=20,
                          description="Upsampling factor of the sub-pixel cross-correlation centre search")
    bin_fraction: float = Field(0.1, title="ESF bin width", ge=0.02, le=1, json_schema_extra={"unit": "px"},
                                description="Radial bin width of the ESF as a fraction of the pixel size "
                                            "(Chen et al.: 0.1)")
    smooth_esf: bool = Field(True, title="Edge-preserving ESF smoothing",
                             description="Replace the ESF by the closest monotonic curve (Chen et al. step 3)")
    monotonic_tolerance: float = Field(0.0, title="Monotonic tolerance", ge=0, le=10,
                                       json_schema_extra={"unit": "%"},
                                       description="Allowed fall between neighbouring ESF points, as % of the "
                                                   "edge contrast, to keep edge enhancement (Chen et al.: 0-3 %)")
    hann_window: bool = Field(True, title="Hann window on LSF",
                              description="Multiply the LSF by a Hann window centred on its peak (step 4)")


class TTFModule(AnalysisModule):
    name = "ttf"
    title = "TTF"
    description = "In-plane task transfer function from a circular rod (Chen et al., Med Phys 2014)"
    roi_kind = ROIKind.CIRCLE
    roi_help = ("Set the rod diameter, then double-click the rod centre. The solid circle is the ROI (radius = "
                "rod diameter, as in Chen et al.); drag its handle to resize. The dashed circle is the nominal "
                "rod edge. The exact centre of every slice is found automatically.")
    Params = TTFParams

    def default_params(self, image: LoadedImage | None = None) -> TTFParams:
        return TTFParams() if image is None else TTFParams(pixel_size=image.psize[0])

    def new_roi(self, image, params, x, y):
        ny, nx = image.shape
        rod_px = params.rod_diameter / 2 / params.pixel_size
        r = min(params.rod_diameter / params.pixel_size, x, y, nx - 1 - x, ny - 1 - y)
        return None if r < 1.25 * rod_px or r < 4 else (float(x), float(y), float(r))

    def run(self, image, rois, params, slices=None) -> ModuleResult:
        if rois is None:
            raise ValueError("double-click the rod centre to place the ROI first")
        cx, cy, r = rois
        ny, nx = image.shape
        if cx - r < 0 or cy - r < 0 or cx + r > nx - 1 or cy + r > ny - 1:
            raise ValueError("the ROI circle must lie entirely inside the image")
        idx = image.resolve(slices)
        ps = params.pixel_size
        roi_mm = r * ps
        ttf = measure_ttf(image.volume[idx].astype(float), (cx, cy), roi_mm, params.rod_diameter, ps,
                          upsample=params.upsample, center_mode=params.center_mode,
                          groups=image.series_labels()[idx],
                          bin_fraction=params.bin_fraction, smooth=params.smooth_esf,
                          monotonic_tolerance=params.monotonic_tolerance / 100, hann=params.hann_window,
                          slice_thickness=image.slice_thickness, series_uid=image.series_uid,
                          slices=tuple(int(i) for i in idx))
        st = ttf.stats
        n = st["n_slices"]
        ncx, ncy = st["center"]
        nyq = 1 / (2 * ps)
        edge = st["edge_radius"]
        rod_r = params.rod_diameter / 2

        warnings = []
        if st["cnr_effective"] < CNR_TARGET:
            need = st["slices_for_cnr15"]
            warnings.append(f"Effective CNR {st['cnr_effective']:.1f} is below {CNR_TARGET:.0f}, the level Chen et al. "
                            f"found necessary for TTF errors under 10 %; averaging about {need} slices would "
                            "reach it")
        if abs(edge - rod_r) > 0.1 * rod_r:
            warnings.append(f"The edge was found at a radius of {edge:.2f} mm but the rod diameter is set to "
                            f"{params.rod_diameter:g} mm (radius {rod_r:.2f} mm): check the rod diameter")
        if params.center_mode == "per slice" and st["center_jitter_px"] > 0.5:
            warnings.append(f"The rod centre varies by {st['center_jitter_px']:.2f} px (RMS) between slices; if the "
                            "rod is noisy rather than tilted, the 'linear fit' centre mode may be steadier")
        if ttf.f10 > nyq:
            warnings.append("f10 exceeds the Nyquist frequency")

        denoise = ", ".join(x for x, on in (("slice averaging", n > 1), ("1/10-px bins", params.bin_fraction <= 0.1),
                                            ("monotonic ESF", params.smooth_esf), ("Hann LSF", params.hann_window))
                            if on) or "none"
        values = [
            Value("Contrast", ttf.contrast, "HU", ".1f"),
            Value("f50", ttf.f50, "1/mm"),
            Value("f10", ttf.f10, "1/mm"),
            Value("CNR (per slice)", st["cnr"], "", ".1f"),
            Value(f"Effective CNR ({n} slice{'s' if n != 1 else ''})", st["cnr_effective"], "", ".1f"),
            Value("Slices needed for CNR 15", st["slices_for_cnr15"]),
            Value("Background noise (SD per slice)", ttf.noise, "HU", ".2f"),
            Value("Rod centre (mean x, y)", f"{ncx:.2f}, {ncy:.2f}", "px"),
        ]
        if n > 1:
            values.append(Value("Centre variation (RMS)", st["center_jitter_px"], "px"))
        values += [
            Value("Edge radius", edge, "mm", ".2f"),
            Value("Rod diameter (nominal)", params.rod_diameter, "mm", ".2f"),
            Value("ROI radius", roi_mm, "mm", ".2f"),
            Value("ESF bin width", ps * params.bin_fraction, "mm", ".3f"),
            Value("Hann half-width", st["hann_half_width_mm"], "mm", ".2f"),
            Value("Noise reduction", denoise),
            Value("Pixel size", ps, "mm", ".4g"),
            Value("Nyquist frequency", nyq, "1/mm"),
            *slice_values(image, idx),
        ]

        series = [Series(ttf.f, ttf.ttf, "TTF")]
        if params.smooth_esf or params.hann_window:
            series.append(Series(ttf.f, st["ttf_unsmoothed"], "TTF without ESF/LSF denoising"))
        for level, val in ((0.5, ttf.f50), (0.1, ttf.f10)):
            if np.isfinite(val):
                series.append(Series(np.array([val]), np.array([level]), f"f{int(level * 100)} = {val:.3f} mm⁻¹",
                                     "points"))
        plot = Plot(title=f"TTF — f50 = {ttf.f50:.3f} mm⁻¹", xlabel="Spatial frequency (mm⁻¹)", ylabel="TTF",
                    series=series,
                    markers=[Marker("h", 0.5, None, "dot"), Marker("h", 0.1, None, "dot"),
                             Marker("v", nyq, f"Nyquist = {nyq:.2f} mm⁻¹", "dash")],
                    xlim=(0.0, float(min(ttf.f[-1], 2 * nyq))), ylim=(0.0, 1.1), name="TTF")
        pr = st["profiles"]
        esf_plot = Plot(title="Edge spread function (normalised)", xlabel="Distance from rod centre (mm)",
                        ylabel="ESF", name="ESF",
                        series=[Series(pr["r"], pr["esf_raw"], "Binned ESF")]
                        + ([Series(pr["r"], pr["esf"], "Smoothed ESF")] if params.smooth_esf else []),
                        markers=[Marker("v", rod_r, f"Nominal rod edge ({rod_r:.2f} mm)", "dash")],
                        xlim=(0.0, float(pr["r"][-1])))
        lsf = pr["lsf"]
        lsf_series = [Series(pr["r"], lsf, "LSF")]
        if params.hann_window:
            lsf_series += [Series(pr["r"], pr["lsf_windowed"], "Windowed LSF"),
                           Series(pr["r"], pr["window"] * float(np.max(lsf)), "Hann window (scaled)")]
        lsf_plot = Plot(title="Line spread function", xlabel="Distance from rod centre (mm)",
                        ylabel="LSF (1/mm)", name="LSF", series=lsf_series, xlim=(0.0, float(pr["r"][-1])))
        slice_rois = {int(i): (float(c[0]), float(c[1]), r) for i, c in zip(idx, st["centers"])}
        return ModuleResult(values=values, plot=plot, extra_plots=[esf_plot, lsf_plot], warnings=warnings,
                            rois=(ncx, ncy, r), slice_rois=slice_rois, data=ttf)
