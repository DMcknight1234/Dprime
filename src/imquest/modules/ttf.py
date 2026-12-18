"""In-plane TTF analysis module (circular rod edge, Chen et al. 2014 method)."""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ..image import LoadedImage
from ..measure import measure_ttf
from ..measure.ttf import CNR_TARGET
import re
from pathlib import Path

from .base import (AnalysisModule, CircleROI, Marker, ModuleResult, Plot, ResultGroup, ROIKind, Series, Value,
                   slice_values)


class TTFParams(BaseModel):
    rod_diameter: float = Field(25.4, title="Rod diameter", gt=0, le=200, json_schema_extra={"unit": "mm", "decimals": 2},
                                description="Nominal diameter of the rod insert (25.4 mm for the Mercury "
                                            "phantom). Used to build the idealised rod for centre finding.")
    center_mode: Literal["per slice", "linear fit", "mean"] = Field(
        "per slice", title="Centre",
        description="per slice: each slice uses its own centre. linear fit: centres fitted by a straight line "
                    "through the slices of each series (steadier at low CNR; follows a tilted rod). mean: one "
                    "centre per series.")
    # --- advanced (shown under "Advanced options"; the defaults follow Chen et al. 2014) ---
    upsample: int = Field(10, title="Centre upsampling", ge=2, le=20, json_schema_extra={"advanced": True},
                          description="Upsampling factor of the sub-pixel cross-correlation centre search")
    bin_fraction: float = Field(0.1, title="ESF bin width", ge=0.02, le=1,
                                json_schema_extra={"advanced": True, "unit": "px", "decimals": 2},
                                description="Radial bin width of the ESF as a fraction of the pixel size "
                                            "(Chen et al.: 0.1)")
    smooth_esf: bool = Field(True, title="Edge-preserving ESF smoothing", json_schema_extra={"advanced": True},
                             description="Replace the ESF by the closest monotonic curve (Chen et al. step 3)")
    monotonic_tolerance: float = Field(0.0, title="Monotonic tolerance", ge=0, le=10,
                                       json_schema_extra={"advanced": True, "unit": "%", "decimals": 1},
                                       description="Allowed fall between neighbouring ESF points, as % of the "
                                                   "edge contrast, to keep edge enhancement (Chen et al.: 0-3 %)")
    hann_window: bool = Field(True, title="Hann window on LSF", json_schema_extra={"advanced": True},
                              description="Multiply the LSF by a Hann window centred on its peak (step 4)")

class TTFModule(AnalysisModule):
    name = "ttf"
    title = "TTF"
    description = "In-plane task transfer function from a circular rod (Chen et al., Med Phys 2014)"
    roi_kind = ROIKind.CIRCLES
    roi_help = ("Set the rod diameter, then double-click the centre of each rod to measure; each gets its own "
                "ROI and colour (rename it in the ROI list). The solid circle is the ROI (radius = rod diameter, "
                "as in Chen et al.); drag its handle to resize. The dashed circle is the nominal rod edge. The "
                "exact centre of every slice is found automatically.")
    Params = TTFParams

    def default_params(self, image: LoadedImage | None = None) -> TTFParams:
        return TTFParams()

    def new_roi(self, image, params, x, y):
        ny, nx = image.shape
        ps = image.psize[0]
        rod_px = params.rod_diameter / 2 / ps
        r = min(params.rod_diameter / ps, x, y, nx - 1 - x, ny - 1 - y)
        return None if r < 1.25 * rod_px or r < 4 else (float(x), float(y), float(r))

    @staticmethod
    def _circles(rois) -> list[CircleROI]:
        """Accept a list of CircleROI / (cx, cy, r[, name]) tuples, or one (cx, cy, r) tuple."""
        if rois is None or (isinstance(rois, (list, tuple)) and len(rois) == 0):
            return []
        if isinstance(rois, CircleROI) or (isinstance(rois, tuple) and len(rois) in (3, 4)
                                           and all(np.isscalar(v) for v in rois[:3])):
            rois = [rois]
        out = []
        for k, r in enumerate(rois, 1):
            c = r if isinstance(r, CircleROI) else CircleROI(float(r[0]), float(r[1]), float(r[2]),
                                                             str(r[3]) if len(r) > 3 else "")
            out.append(c if c.name else CircleROI(c.cx, c.cy, c.r, f"Rod {k}"))
        return out

    def run(self, image, rois, params, slices=None) -> ModuleResult:
        circles = self._circles(rois)
        if not circles:
            raise ValueError("double-click the centre of a rod to place an ROI first")
        idx = image.resolve(slices)
        ps = image.psize[0]                            # pixel size from the DICOM header
        nyq = 1 / (2 * ps)
        rod_r = params.rod_diameter / 2
        multi = len(circles) > 1
        measured, warnings, errors = [], [], []
        for k, c in enumerate(circles):
            try:
                ttf = self._measure(image, idx, c, params)
            except ValueError as exc:
                if not multi:
                    raise
                errors.append(f"{c.name}: {exc}")
                continue
            ttf.name = c.name
            measured.append((k, c, ttf))
            prefix = f"{c.name}: " if multi else ""
            warnings += [prefix + w for w in self._warnings(ttf, params, nyq, rod_r)]
        if not measured:
            raise ValueError("; ".join(errors))

        groups = [ResultGroup(c.name, k, self._group_values(ttf, c, ps), ttf) for k, c, ttf in measured]
        n = measured[0][2].stats["n_slices"]
        denoise = ", ".join(x for x, on in (("slice averaging", n > 1), ("1/10-px bins", params.bin_fraction <= 0.1),
                                            ("monotonic ESF", params.smooth_esf), ("Hann LSF", params.hann_window))
                            if on) or "none"
        shared = [
            Value("Rod diameter (nominal)", params.rod_diameter, "mm", ".2f"),
            Value("ESF bin width", ps * params.bin_fraction, "mm", ".3f"),
            Value("Noise reduction", denoise),
            Value("Pixel size", ps, "mm", ".4g"),
            Value("Nyquist frequency", nyq, "1/mm"),
            *slice_values(image, idx),
        ]
        plot, esf_plot, lsf_plot = self._plots(measured, params, nyq, rod_r)

        new_rois = list(circles)
        slice_rois = {int(i): list(circles) for i in idx}
        for k, c, ttf in measured:
            new_rois[k] = c.moved(*ttf.stats["center"])                # mean refined centre
            for i, cen in zip(idx, ttf.stats["centers"]):
                slice_rois[int(i)][k] = c.moved(*cen)
        first = measured[0][2]
        values = shared if multi else groups[0].values + shared
        return ModuleResult(values=values, groups=groups if multi else [], plot=plot,
                            extra_plots=[esf_plot, lsf_plot], warnings=errors + warnings, rois=new_rois,
                            slice_rois=slice_rois, data=first)

    # ------------------------------------------------------------------ helpers
    def _measure(self, image, idx, c: CircleROI, params):
        ny, nx = image.shape
        if c.cx - c.r < 0 or c.cy - c.r < 0 or c.cx + c.r > nx - 1 or c.cy + c.r > ny - 1:
            raise ValueError("the ROI circle must lie entirely inside the image")
        ps = image.psize[0]
        return measure_ttf(image.volume[idx].astype(float), (c.cx, c.cy), c.r * ps, params.rod_diameter, ps,
                           upsample=params.upsample, center_mode=params.center_mode,
                           groups=image.series_labels()[idx], bin_fraction=params.bin_fraction,
                           smooth=params.smooth_esf, monotonic_tolerance=params.monotonic_tolerance / 100,
                           hann=params.hann_window, slice_thickness=image.slice_thickness,
                           series_uid=image.series_uid, slices=tuple(int(i) for i in idx))

    @staticmethod
    def _warnings(ttf, params, nyq, rod_r) -> list[str]:
        st, out = ttf.stats, []
        if st["cnr_effective"] < 3:
            return [f"No rod was found: the contrast ({ttf.contrast:.1f} HU) is within the noise. Place the ROI "
                    "on a rod and check the rod diameter"]
        if st["cnr_effective"] < CNR_TARGET:
            out.append(f"Effective CNR {st['cnr_effective']:.1f} is below {CNR_TARGET:.0f}, the level Chen et al. "
                       f"found necessary for TTF errors under 10 %; averaging about {st['slices_for_cnr15']} slices "
                       "would reach it")
        edge = st["edge_radius"]
        if abs(edge - rod_r) > 0.1 * rod_r:
            out.append(f"The edge was found at a radius of {edge:.2f} mm but the rod diameter is set to "
                       f"{params.rod_diameter:g} mm (radius {rod_r:.2f} mm): check the rod diameter")
        if params.center_mode == "per slice" and st["center_jitter_px"] > 0.5:
            out.append(f"The rod centre varies by {st['center_jitter_px']:.2f} px (RMS) between slices; if the "
                       "rod is noisy rather than tilted, the 'linear fit' centre mode may be steadier")
        if ttf.f10 > nyq:
            out.append("f10 exceeds the Nyquist frequency")
        return out

    @staticmethod
    def _group_values(ttf, c: CircleROI, ps: float) -> list[Value]:
        st = ttf.stats
        n = st["n_slices"]
        ncx, ncy = st["center"]
        pr = st["profiles"]
        vals = [
            Value("Contrast", ttf.contrast, "HU", ".1f"),
            Value("f50", ttf.f50, "1/mm"),
            Value("f10", ttf.f10, "1/mm"),
            Value("Rod mean", pr["core_HU"], "HU", ".1f"),
            Value("Background mean", pr["background_HU"], "HU", ".1f"),
            Value("CNR (per slice)", st["cnr"], "", ".1f"),
            Value(f"Effective CNR ({n} slice{'s' if n != 1 else ''})", st["cnr_effective"], "", ".1f"),
            Value("Slices needed for CNR 15", st["slices_for_cnr15"]),
            Value("Background noise (SD per slice)", ttf.noise, "HU", ".2f"),
            Value("Rod centre (mean x, y)", f"{ncx:.2f}, {ncy:.2f}", "px"),
        ]
        if n > 1:
            vals.append(Value("Centre variation (RMS)", st["center_jitter_px"], "px"))
        vals += [
            Value("Edge radius", st["edge_radius"], "mm", ".2f"),
            Value("ROI radius", c.r * ps, "mm", ".2f"),
            Value("Hann half-width", st["hann_half_width_mm"], "mm", ".2f"),
        ]
        return vals

    @staticmethod
    def _plots(measured, params, nyq, rod_r):
        multi = len(measured) > 1
        series, esf, lsf = [], [], []
        r_max = 0.0
        for k, c, ttf in measured:
            pr = ttf.stats["profiles"]
            r_max = max(r_max, float(pr["r"][-1]))
            series.append(Series(ttf.f, ttf.ttf, c.name if multi else "TTF", group=k))
            for level, val in ((0.5, ttf.f50), (0.1, ttf.f10)):
                if np.isfinite(val):
                    label = None if multi else f"f{int(level * 100)} = {val:.3f} mm⁻¹"
                    series.append(Series(np.array([val]), np.array([level]), label, "points", group=None if not multi else k))
            if multi:
                esf.append(Series(pr["r"], pr["esf"], c.name, group=k))
                lsf.append(Series(pr["r"], pr["lsf_windowed"], c.name, group=k))
            else:
                esf.append(Series(pr["r"], pr["esf_raw"], "Binned ESF"))
                if params.smooth_esf:
                    esf.append(Series(pr["r"], pr["esf"], "Smoothed ESF"))
                lsf.append(Series(pr["r"], pr["lsf"], "LSF"))
                if params.hann_window:
                    lsf += [Series(pr["r"], pr["lsf_windowed"], "Windowed LSF"),
                            Series(pr["r"], pr["window"] * float(np.max(pr["lsf"])), "Hann window (scaled)")]
        ttf0 = measured[0][2]
        title = "TTF" if multi else f"TTF — f50 = {ttf0.f50:.3f} mm⁻¹"
        plot = Plot(title=title, xlabel="Spatial frequency (mm⁻¹)", ylabel="TTF", series=series,
                    markers=[Marker("h", 0.5, None, "dot"), Marker("h", 0.1, None, "dot"),
                             Marker("v", nyq, f"Nyquist = {nyq:.2f} mm⁻¹", "dash")],
                    xlim=(0.0, float(min(ttf0.f[-1], 2 * nyq))), ylim=(0.0, 1.1), name="TTF")
        esf_plot = Plot(title="Edge spread function (normalised)", xlabel="Distance from rod centre (mm)",
                        ylabel="ESF", name="ESF", series=esf,
                        markers=[Marker("v", rod_r, f"Nominal rod edge ({rod_r:.2f} mm)", "dash")],
                        xlim=(0.0, r_max))
        lsf_plot = Plot(title="Line spread function" + (" (windowed)" if multi and params.hann_window else ""),
                        xlabel="Distance from rod centre (mm)", ylabel="LSF (1/mm)", name="LSF", series=lsf,
                        xlim=(0.0, r_max))
        return plot, esf_plot, lsf_plot

    def export(self, result: ModuleResult, path) -> list[str]:
        """One ROI: as the base class. Several ROIs: a CSV with one TTF column per ROI, or one ``.npz``
        per ROI named ``<path stem>_<ROI name>.npz``."""
        if not result.groups:
            return super().export(result, path)
        path = Path(path)
        if path.suffix.lower() == ".npz":
            written = []
            for g in result.groups:
                safe = re.sub(r"[^A-Za-z0-9._-]+", "_", g.name).strip("_") or f"roi{g.roi_index + 1}"
                out = path.with_name(f"{path.stem}_{safe}.npz")
                g.data.save(out)
                written.append(str(out))
            return written
        f = result.groups[0].data.f
        cols = [f] + [g.data.ttf for g in result.groups]
        header = "f," + ",".join(g.name.replace(",", " ") for g in result.groups)
        np.savetxt(path, np.column_stack(cols), delimiter=",", header=header, comments="")
        return [str(path)]
