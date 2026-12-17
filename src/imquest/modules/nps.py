"""NPS analysis module (square ROIs on a uniform region)."""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from ..image import LoadedImage
from ..measure import measure_nps
from .base import AnalysisModule, Marker, ModuleResult, Plot, ROIKind, Series, Value, slice_values


class NPSParams(BaseModel):
    roi_size: int = Field(64, title="ROI size", ge=8, le=1024, json_schema_extra={"unit": "px"},
                          description="Side length of the square ROIs")
    zero_pad: int = Field(256, title="Zero padding", ge=8, le=2048, json_schema_extra={"unit": "px"},
                          description="Each background-subtracted ROI is padded with zeros to this size before the "
                                      "Fourier transform, which samples the spectrum more finely (it adds no "
                                      "information). Must be at least the ROI size; equal to the ROI size means "
                                      "no padding.")


class NPSModule(AnalysisModule):
    name = "nps"
    title = "NPS"
    description = "Noise power spectrum from square ROIs on a uniform region"
    roi_kind = ROIKind.RECTS
    roi_help = ("Double-click a uniform area to add a square ROI. Drag to move it, drag a handle to resize all "
                "ROIs together, right-click an ROI to remove it.")
    Params = NPSParams

    def default_params(self, image: LoadedImage | None = None) -> NPSParams:
        return NPSParams()

    def new_roi(self, image, params, x, y):
        ny, nx = image.shape
        s = params.roi_size
        if s > nx or s > ny:
            return None
        x0 = int(np.clip(round(x - (s - 1) / 2), 0, nx - s))      # clamp so the ROI stays inside the image
        y0 = int(np.clip(round(y - (s - 1) / 2), 0, ny - s))
        return (x0, y0, s, s)

    def run(self, image, rois, params, slices=None) -> ModuleResult:
        if not rois:
            raise ValueError("place at least one ROI on the image")
        size = max(max(r[2], r[3]) for r in rois)
        if params.zero_pad < size:
            raise ValueError(f"the zero padding ({params.zero_pad} px) must be at least the ROI size ({size} px)")
        idx = image.resolve(slices)
        nps = measure_nps(image.volume[idx].astype(float), rois, image.psize,                # from the DICOM header
                          pad=params.zero_pad, slice_thickness=image.slice_thickness, series_uid=image.series_uid,
                          slices=tuple(int(i) for i in idx))
        px, py = nps.psize
        w, h = nps.settings["roi_size"]
        nyq = 1 / (2 * max(px, py))
        values = [
            Value("Noise (pixel SD)", nps.noise, "HU", ".2f"),
            Value("Peak frequency fpeak", nps.fpeak, "1/mm"),
            Value("Average frequency fav", nps.fav, "1/mm"),
            Value("NPS at peak", float(nps.nps.max()), "HU²·mm²", ".2f"),
            Value("Number of ROIs", len(rois)),
            Value("ROI samples (ROIs × slices)", f"{nps.stats['n_rois']} (TG-233 target: 100)"
                  if nps.stats["n_rois"] < 100 else nps.stats["n_rois"]),
            Value("ROI size", f"{w}×{h}", "px"),
            Value("Zero padding", "none (= ROI size)" if nps.settings["transform_size"] == (w, h)
                  else "{}×{}".format(*nps.settings["transform_size"]), "px"),
            Value("Frequency step", nps.stats["df"], "1/mm", ".4f"),
            Value("Background removal", "2nd-order surface per ROI"),
            Value("Pixel size", f"{px:.4g}×{py:.4g}", "mm"),
            Value("Nyquist frequency", nyq, "1/mm"),
            *slice_values(image, idx),
        ]
        plot = Plot(title=f"NPS — noise {nps.noise:.2f} HU", xlabel="Spatial frequency (mm⁻¹)",
                    ylabel="NPS (HU² mm²)", series=[Series(nps.f, nps.nps)],
                    markers=[Marker("v", nps.fpeak, f"fpeak = {nps.fpeak:.3f} mm⁻¹", "dash"),
                             Marker("v", nps.fav, f"fav = {nps.fav:.3f} mm⁻¹", "dot")],
                    xlim=(0.0, float(nps.f[-1])), ylim=(0.0, None))
        return ModuleResult(values=values, plot=plot, data=nps)
