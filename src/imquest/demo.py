"""Synthetic DICOM images for trying the tools without patient/phantom data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from scipy.ndimage import gaussian_filter

from .nps import NPS


def write_dicom_slice(path: str | Path, hu: np.ndarray, psize: float, *, series_uid: str | None = None,
                      description: str = "synthetic", z: float = 0.0, thickness: float = 1.0,
                      window: tuple[float, float] | None = None, instance: int = 1,
                      series_number: int | None = None, extra: dict | None = None) -> None:
    """Write a 2-D HU array as a single-frame CT DICOM file (int16, intercept -1024)."""
    hu = np.asarray(hu)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), series_uid or generate_uid()
    ds.Modality, ds.SeriesDescription = "CT", description
    ds.Rows, ds.Columns = hu.shape
    ds.PixelSpacing = [psize, psize]
    ds.SliceThickness = thickness
    ds.ImagePositionPatient = [0, 0, z]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.InstanceNumber = instance
    if series_number is not None:
        ds.SeriesNumber = series_number
    for keyword, value in (extra or {}).items():          # e.g. {"ConvolutionKernel": "B30f"}
        setattr(ds, keyword, value)
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelRepresentation, ds.SamplesPerPixel = 1, 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    if window:
        ds.WindowCenter, ds.WindowWidth = window
    raw = np.clip(np.rint(hu + 1024), -32768, 32767).astype(np.int16)
    ds.PixelData = raw.tobytes()
    ds.save_as(path, enforce_file_format=True)


REPEAT_SHIFT_PX = (3.4, -2.1)        # the rod moves this much in the repeat scan (phantom repositioned)


def _rod_patch(cx: float, cy: float, psize: float, radius: float, sigma: float, contrast: float,
               half: int = 64, k: int = 9):
    """A blurred disk on a ``2*half`` square window around (cx, cy); returns (patch, x0, y0).

    ``k`` (odd) is the supersampling factor, so pixel centres are sampled exactly.
    """
    x0, y0 = int(cx) - half, int(cy) - half
    hp = psize / k
    yy, xx = np.mgrid[0:2 * half * k, 0:2 * half * k]
    r = np.hypot((xx + 0.5) * hp - (cx - x0 + 0.5) * psize, (yy + 0.5) * hp - (cy - y0 + 0.5) * psize)
    return gaussian_filter(contrast * (r <= radius), sigma / hp)[k // 2::k, k // 2::k], x0, y0


def write_demo_dicoms(folder: str | Path, size: int = 512, psize: float = 0.7, n_slices: int = 8,
                      thickness: float = 2.5, seed: int = 0, repeat: bool = True) -> dict:
    """Write demo series, each ``n_slices`` axial slices with independent noise:

    * ``<folder>/nps/`` - a uniform region with correlated noise (sigma = 15 HU)
    * ``<folder>/ttf/`` - a 25.4 mm (Mercury-phantom) rod, 120 HU, blurred by a Gaussian PSF
      (sigma = 0.6 mm), noise sigma = 6 HU
    * with ``repeat``: ``<folder>/nps_repeat/`` and ``<folder>/ttf_repeat/`` - a repeat scan of each (new
      noise, new series UID); in the TTF repeat the rod is moved by ``REPEAT_SHIFT_PX`` as if the phantom
      had been repositioned

    Returns the folder paths and the ground truth used to generate them.
    """
    folder = Path(folder)
    rng = np.random.default_rng(seed)
    f = np.linspace(0, 1 / psize, 400)
    shape = f * np.exp(-(f / 0.35) ** 2)
    nps_noise, rod_noise = 15.0, 6.0
    sigma, radius, contrast = 0.6, 12.7, 120.0                   # 25.4 mm rod, 120 HU, PSF sigma 0.6 mm
    cx, cy = size / 2 + 4.3, size / 2 - 5.2                      # off-grid centre (pixel coordinates)
    nps_src = NPS.from_radial(f, shape, noise=nps_noise)
    rod_src = NPS.from_radial(f, shape, noise=rod_noise)

    jobs = [("nps", "demo NPS (uniform)", (0, 120), None), ("ttf", "demo TTF (rod)", (40, 300), (cx, cy))]
    if repeat:
        shifted = (cx + REPEAT_SHIFT_PX[0], cy + REPEAT_SHIFT_PX[1])
        jobs += [("nps_repeat", "demo NPS (uniform) repeat", (0, 120), None),
                 ("ttf_repeat", "demo TTF (rod) repeat", (40, 300), shifted)]
    out = {}
    for number, (name, desc, window, rod) in enumerate(jobs, 1):
        d = folder / name
        d.mkdir(parents=True, exist_ok=True)
        uid = generate_uid()
        if rod is not None:
            patch, x0, y0 = _rod_patch(*rod, psize, radius, sigma, contrast)
        for i in range(n_slices):
            if rod is None:
                img = nps_src.correlated_noise(psize, (size, size), "radial", rng)
            else:
                img = rod_src.correlated_noise(psize, (size, size), "radial", rng)
                img[y0:y0 + patch.shape[0], x0:x0 + patch.shape[1]] += patch
            z = (i - (n_slices - 1) / 2) * thickness
            tags = {"Manufacturer": "imquest", "ManufacturerModelName": "synthetic demo", "KVP": 120,
                    "ConvolutionKernel": "STANDARD", "XRayTubeCurrent": 200 + 10 * i, "Exposure": 100 + 5 * i,
                    "CTDIvol": round(8.0 + 0.4 * i, 2), "ReconstructionDiameter": round(size * psize, 1),
                    "StudyDate": "20261216"}
            write_dicom_slice(d / f"slice_{i + 1:03d}.dcm", img, psize, series_uid=uid, description=desc,
                              z=z, thickness=thickness, window=window, instance=i + 1, series_number=number,
                              extra=tags)
        out[name] = d

    out["truth"] = {"nps_noise_HU": nps_noise, "rod_noise_HU": rod_noise, "psize_mm": psize,
                    "n_slices": n_slices, "rod_center_px": (cx, cy), "rod_diameter_mm": 2 * radius,
                    "rod_center_px_repeat": (cx + REPEAT_SHIFT_PX[0], cy + REPEAT_SHIFT_PX[1]),
                    "rod_contrast_HU": contrast, "psf_sigma_mm": sigma,
                    "f50_expected": float(np.sqrt(np.log(2) / (2 * np.pi**2)) / sigma)}
    return out
