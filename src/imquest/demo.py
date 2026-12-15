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
                      window: tuple[float, float] | None = None, instance: int = 1) -> None:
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
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelRepresentation, ds.SamplesPerPixel = 1, 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    if window:
        ds.WindowCenter, ds.WindowWidth = window
    raw = np.clip(np.rint(hu + 1024), -32768, 32767).astype(np.int16)
    ds.PixelData = raw.tobytes()
    ds.save_as(path, enforce_file_format=True)


def write_demo_dicoms(folder: str | Path, size: int = 512, psize: float = 0.7, n_slices: int = 8,
                      thickness: float = 2.5, seed: int = 0) -> dict:
    """Write two demo series, each ``n_slices`` axial slices with independent noise:

    * ``<folder>/nps/`` - a uniform region with correlated noise (sigma = 15 HU)
    * ``<folder>/ttf/`` - a 25.4 mm (Mercury-phantom) rod, 120 HU, blurred by a Gaussian PSF
      (sigma = 0.6 mm), noise sigma = 6 HU

    Returns the two folder paths and the ground truth used to generate them.
    """
    folder = Path(folder)
    rng = np.random.default_rng(seed)
    f = np.linspace(0, 1 / psize, 400)
    shape = f * np.exp(-(f / 0.35) ** 2)
    nps_noise, rod_noise = 15.0, 6.0

    # rod: diameter 25.4 mm, 120 HU, Gaussian PSF sigma 0.6 mm, at an off-grid centre
    sigma, radius, contrast = 0.6, 12.7, 120.0
    cx, cy = size / 2 + 4.3, size / 2 - 5.2                      # pixel coordinates
    half, k = 64, 9                     # local window (px), odd supersampling: pixel centres are sampled exactly
    x0, y0 = int(cx) - half, int(cy) - half
    hp = psize / k
    yy, xx = np.mgrid[0:2 * half * k, 0:2 * half * k]
    r = np.hypot((xx + 0.5) * hp - (cx - x0 + 0.5) * psize, (yy + 0.5) * hp - (cy - y0 + 0.5) * psize)
    patch = gaussian_filter(contrast * (r <= radius), sigma / hp)[k // 2::k, k // 2::k]

    nps_src = NPS.from_radial(f, shape, noise=nps_noise)
    rod_src = NPS.from_radial(f, shape, noise=rod_noise)
    out = {}
    for name, desc, window in (("nps", "demo NPS (uniform)", (0, 120)), ("ttf", "demo TTF (rod)", (40, 300))):
        d = folder / name
        d.mkdir(parents=True, exist_ok=True)
        uid = generate_uid()
        for i in range(n_slices):
            if name == "nps":
                img = nps_src.correlated_noise(psize, (size, size), "radial", rng)
            else:
                img = rod_src.correlated_noise(psize, (size, size), "radial", rng)
                img[y0:y0 + 2 * half, x0:x0 + 2 * half] += patch
            z = (i - (n_slices - 1) / 2) * thickness
            write_dicom_slice(d / f"slice_{i + 1:03d}.dcm", img, psize, series_uid=uid, description=desc,
                              z=z, thickness=thickness, window=window, instance=i + 1)
        out[name] = d

    out["truth"] = {"nps_noise_HU": nps_noise, "rod_noise_HU": rod_noise, "psize_mm": psize,
                    "n_slices": n_slices, "rod_center_px": (cx, cy), "rod_diameter_mm": 2 * radius,
                    "rod_contrast_HU": contrast, "psf_sigma_mm": sigma,
                    "f50_expected": float(np.sqrt(np.log(2) / (2 * np.pi**2)) / sigma)}
    return out
