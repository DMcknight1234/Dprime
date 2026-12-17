"""NPS measurement from uniform-region ROIs (TG-233 style)."""
from __future__ import annotations

import numpy as np

from .._fft import as_pair, fft_frequency
from ..nps import NPS


def _detrend_poly2(roi: np.ndarray) -> np.ndarray:
    """Remove a 2-D second-order polynomial (least squares) from an ROI."""
    ny, nx = roi.shape
    y, x = np.mgrid[0:ny, 0:nx]
    x = (x - (nx - 1) / 2) / nx
    y = (y - (ny - 1) / 2) / ny
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1).reshape(-1, 6)
    coef, *_ = np.linalg.lstsq(A, roi.ravel(), rcond=None)
    return roi - (A @ coef).reshape(roi.shape)


def measure_nps(images: np.ndarray, rois, psize, *, pad: int | None = None, slice_thickness: float = np.nan,
                series_uid: str | None = None, slices: tuple[int, int] | None = None) -> NPS:
    """Measure the 2-D NPS and its radial average.

    Parameters
    ----------
    images : ``(slices, rows, cols)`` array in HU (a single 2-D image is also accepted)
    rois : iterable of ``(x, y, w, h)`` pixel boxes (top-left corner, same size for all)
    psize : pixel size in mm, scalar or ``(px, py)``
    pad : zero-padded transform size in pixels (``None``: no padding). It must be at least the ROI size;
        equal to the ROI size means no padding.

    Each ROI has a least-squares 2-D second-order polynomial surface subtracted, is zero padded to
    ``pad`` × ``pad`` (the padding only samples the spectrum more finely; it adds no information),
    Fourier transformed, and the squared magnitudes are ensemble-averaged over ROIs and slices. The NPS
    is normalised by the ROI's own pixel count, so that ∬NPS dfx dfy = noise variance. The radial
    average uses rings one (padded) frequency step wide.
    """
    images = np.asarray(images, dtype=float)
    if images.ndim == 2:
        images = images[None]
    rois = [tuple(int(round(v)) for v in r) for r in rois]
    shapes = {(w, h) for _, _, w, h in rois}
    if len(shapes) != 1:
        raise ValueError("all ROIs must have the same size")
    (w, h), = shapes
    px, py = as_pair(psize, "psize")
    if pad is None:
        ny_f, nx_f = h, w
    else:
        pad = int(pad)
        if pad < max(w, h):
            raise ValueError(f"the zero padding ({pad} px) must be at least the ROI size ({max(w, h)} px)")
        ny_f = nx_f = pad

    acc = np.zeros((ny_f, nx_f))
    var = 0.0
    count = 0
    for img in images:
        for x, y, *_ in rois:
            if x < 0 or y < 0 or x + w > img.shape[1] or y + h > img.shape[0]:
                raise ValueError(f"ROI {(x, y, w, h)} falls outside the image {img.shape}")
            d = _detrend_poly2(img[y:y + h, x:x + w])
            acc += np.abs(np.fft.fft2(d, s=(ny_f, nx_f))) ** 2     # zeros appended: |DFT| is shift-invariant
            var += np.mean(d**2)
            count += 1
    nps2d = np.fft.fftshift(acc / count) * px * py / (w * h)       # normalised by the ROI's pixel count
    noise = float(np.sqrt(var / count))

    fx, fy = fft_frequency(px, nx_f), fft_frequency(py, ny_f)
    Fr = np.hypot(*np.meshgrid(fx, fy))
    df = min(fx[1] - fx[0], fy[1] - fy[0])
    f_nyq = 1.0 / (2 * max(px, py))
    idx = np.rint(Fr / df).astype(int)
    keep = (Fr > 0) & (Fr <= f_nyq)
    counts = np.bincount(idx[keep])
    sums = np.bincount(idx[keep], weights=nps2d[keep])
    good = counts > 0
    f = (np.arange(counts.size) * df)[good]
    nps1d = sums[good] / counts[good]

    total = float(np.sum(nps1d))
    stats = {"fpeak": float(f[np.argmax(nps1d)]),
             "fav": float(np.sum(f * nps1d) / total) if total > 0 else float("nan"),
             "n_rois": count, "n_slices": int(images.shape[0]), "df": float(df)}
    return NPS(f=f, nps=nps1d, noise=noise, psize=(px, py), slice_thickness=slice_thickness,
               fx=fx, fy=fy, nps_2d=nps2d, slices=slices, series_uid=series_uid,
               stats=stats, settings={"roi_size": (w, h), "detrend": "poly2", "transform_size": (nx_f, ny_f)})
