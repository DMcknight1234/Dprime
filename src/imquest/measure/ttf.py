"""In-plane TTF measurement from a circular (rod) edge (Richard et al., 2012)."""
from __future__ import annotations

import numpy as np

from ..ttf import TTF, _crossing


def measure_ttf(images: np.ndarray, center, roi_radius: float, rod_radius: float, psize: float, *,
                oversample: int = 5, f_max: float | None = None, refine_center: bool = True,
                slice_thickness: float = np.nan, series_uid: str | None = None,
                slices: tuple[int, int] | None = None) -> TTF:
    """Measure the TTF from a cylindrical insert.

    Parameters
    ----------
    images : ``(slices, rows, cols)`` HU array (or one 2-D image); slices are averaged before the
        ESF is formed, and ``noise`` is the mean per-slice background SD
    center : ``(cx, cy)`` approximate rod centre in pixels (x = column, y = row)
    roi_radius : outer ROI radius in mm; the rod edge must lie well inside it
    rod_radius : radius in mm of a circle lying fully inside the rod (plateau estimate)
    psize : pixel size in mm
    oversample : radial bins per pixel when forming the edge spread function (ESF)

    The radial ESF is formed by binning pixel values by distance from the (refined)
    centre, differentiated to an LSF, and Fourier transformed. The LSF is restricted to
    a window symmetric about the edge so that noise far from the edge is excluded.
    """
    stack = np.asarray(images, dtype=float)
    if stack.ndim == 2:
        stack = stack[None]
    img = stack.mean(axis=0)                             # averaging slices = pooling their ESF samples
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    cx, cy = map(float, center)

    def dist(cx, cy):
        return np.hypot(xx - cx, yy - cy) * psize

    for _ in range(3 if refine_center else 0):
        r = dist(cx, cy)
        roi = r <= roi_radius
        bg = np.median(img[roi & (r >= 0.85 * roi_radius)])
        core = np.median(img[r <= rod_radius])
        sign = 1.0 if core > bg else -1.0
        m = roi & (sign * (img - (core + bg) / 2) > 0)
        if m.sum() < 5:
            break
        cx, cy = xx[m].mean(), yy[m].mean()

    r = dist(cx, cy)
    roi = r <= roi_radius
    bg_mask = roi & (r >= 0.85 * roi_radius)
    bg, core = img[bg_mask].mean(), img[r <= rod_radius].mean()
    contrast = abs(core - bg)
    noise = float(np.mean([sl[bg_mask].std(ddof=1) for sl in stack]))   # per-slice background noise

    dr = psize / oversample
    edges = np.arange(0.0, roi_radius + dr, dr)
    n_bins = edges.size - 1
    which = np.clip(np.digitize(r[roi], edges) - 1, 0, n_bins - 1)
    cnt = np.bincount(which, minlength=n_bins)
    tot = np.bincount(which, weights=img[roi], minlength=n_bins)
    ok = cnt > 0
    esf_r = (edges[:-1] + dr / 2)[ok]
    esf = tot[ok] / cnt[ok]
    # regularise onto a uniform grid, orient so the ESF rises from 0 (rod) to 1 (background)
    grid = np.arange(esf_r[0], esf_r[-1], dr)
    esf = np.interp(grid, esf_r, esf)
    esf = (esf - core) / (bg - core)
    lsf = np.gradient(esf, dr)
    smooth = np.convolve(lsf, np.ones(3) / 3, mode="same")
    edge_i = int(np.argmax(np.abs(smooth)))
    half = min(edge_i, lsf.size - 1 - edge_i)
    win = slice(edge_i - half, edge_i + half + 1)
    seg = lsf[win]
    seg = seg - np.median(np.concatenate([seg[: max(1, seg.size // 8)], seg[-max(1, seg.size // 8):]]))
    seg = np.abs(seg) if seg.sum() < 0 else seg
    seg = seg / seg.sum()
    pos = grid[win] - grid[edge_i]

    nyq = 1.0 / (2 * psize)
    f_max = float(np.ceil(2 * nyq * np.sqrt(2))) if f_max is None else f_max
    f = np.linspace(0.0, f_max, int(round(f_max * 64)) + 1)
    ttf = np.abs(np.exp(-2j * np.pi * np.outer(f, pos)) @ seg)
    ttf /= ttf[0]

    stats = {"f10": _crossing(f, ttf, 0.1), "f50": _crossing(f, ttf, 0.5), "noise": noise,
             "n_slices": int(stack.shape[0]),
             "center": (float(cx), float(cy)), "edge_radius": float(grid[edge_i])}
    return TTF(f=f, ttf=ttf, contrast=float(contrast), psize=float(psize),
               slice_thickness=slice_thickness, kind="XY", slices=slices,
               series_uid=series_uid, stats=stats,
               settings={"oversample": oversample, "roi_radius": roi_radius,
                         "rod_radius": rod_radius})
