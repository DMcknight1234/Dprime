"""In-plane TTF from a circular rod edge.

Method (Chen et al., "Assessment of volumetric noise and resolution performance for linear and
nonlinear CT reconstruction methods", Med. Phys. 41(7), 071909, 2014, section 2.B):

1. The rod centre is found on every slice as the maximum of the cross-correlation between the image
   and an idealised disk of the rod's diameter, first at whole-pixel then at sub-pixel (upsampled)
   resolution.
2. Every pixel's radial distance from its own slice's centre is computed, and the samples of all
   slices are pooled. This is slice averaging with exact alignment, without re-interpolating images
   (noise-reduction step 1 of the paper).
3. The ESF is formed by binning the samples in radial bins one tenth of a pixel wide (step 2).
4. The ESF is smoothed by the closest (least-squares) monotonic curve, optionally allowing small
   decreases between neighbouring bins to keep edge enhancement (step 3).
5. The ESF is differentiated to the LSF, which is multiplied by a Hann window centred on its peak
   (step 4), and the TTF is the magnitude of its Fourier transform, normalised to 1 at f = 0.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import isotonic_regression
from scipy.signal import fftconvolve

from ..ttf import TTF, _crossing

CenterMode = Literal["per slice", "linear fit", "mean"]
CNR_TARGET = 15.0          # Chen et al.: CNR >= 15 gives TTF errors < 10 %


# ---------------------------------------------------------------- centre finding
def disk_kernel(radius: float, supersample: int = 4) -> np.ndarray:
    """A disk of ``radius`` grid units with partial-area (anti-aliased) edge pixels, on an odd grid."""
    half = int(np.ceil(radius)) + 1
    n = 2 * half + 1
    sub = (np.arange(n * supersample) + 0.5) / supersample - half - 0.5
    yy, xx = np.meshgrid(sub, sub, indexing="ij")
    inside = (np.hypot(xx, yy) <= radius).astype(float)
    return inside.reshape(n, supersample, n, supersample).mean(axis=(1, 3))


def _parabolic_peak(s: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """Sub-sample offsets (di, dj) of a 2-D maximum at (i, j) from 1-D parabola fits."""
    def offset(a, b, c):
        if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
            return 0.0                                    # neighbour outside the search window
        den = a - 2 * b + c
        return 0.0 if den >= 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    di = offset(s[i - 1, j], s[i, j], s[i + 1, j]) if 0 < i < s.shape[0] - 1 else 0.0
    dj = offset(s[i, j - 1], s[i, j], s[i, j + 1]) if 0 < j < s.shape[1] - 1 else 0.0
    return di, dj


def find_rod_center(image: np.ndarray, guess, diameter: float, psize: float, *, upsample: int = 10,
                    search: float | None = None) -> tuple[float, float]:
    """Rod centre (x, y) in pixel coordinates (pixel centres at integers).

    Maximises the cross-correlation between the image and an idealised disk of ``diameter`` (mm):
    first on the pixel grid within ``search`` mm of ``guess`` (default: a quarter of the rod radius, at
    least 3 pixels), then on a grid upsampled ``upsample`` times around that peak, refined further with a
    parabola fit. The sign of the rod contrast is detected, so dark rods (air) work too.

    Raises ``ValueError`` if the best match lies on the edge of the search region, i.e. the rod is not
    within ``search`` of ``guess``.
    """
    img = np.asarray(image, dtype=float)
    ny, nx = img.shape
    r_px = diameter / 2 / psize
    if r_px < 2:
        raise ValueError(f"the rod diameter ({diameter} mm) is under 4 pixels; check the diameter and pixel size")
    gx, gy = float(guess[0]), float(guess[1])
    s_px = max(3.0, 0.25 * r_px) if search is None else max(1.0, search / psize)

    # 1) whole-pixel cross-correlation
    half = int(np.ceil(r_px + s_px)) + 5          # room to test a 2-px margin beyond the search radius
    x0, x1 = int(round(gx)) - half, int(round(gx)) + half + 1
    y0, y1 = int(round(gy)) - half, int(round(gy)) + half + 1
    if x0 < 0 or y0 < 0 or x1 > nx or y1 > ny:
        raise ValueError("the rod and its search region must lie inside the image")
    sub = img[y0:y1, x0:x1]
    raw = fftconvolve(sub - sub.mean(), disk_kernel(r_px)[::-1, ::-1], mode="same")
    sy, sx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(sx - gx, sy - gy)
    near = dist <= s_px + 2
    # polarity: a bright rod gives a strong positive peak, a dark (air) rod a strong negative one
    sign = 1.0 if raw[near].max() >= -raw[near].min() else -1.0
    score = sign * raw
    score[~near] = -np.inf
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    if dist[iy, ix] > s_px:                      # a better match lies beyond the search region
        raise ValueError(f"the rod was not found within {s_px * psize:.1f} mm of the expected centre")
    cx, cy = float(x0 + ix), float(y0 + iy)

    # 2) sub-pixel: correlate on an upsampled grid within +-1.5 px of the whole-pixel peak
    u = int(upsample)
    if u > 1:
        h = r_px + 3.0
        fx = cx + np.arange(-int(np.ceil(h * u)), int(np.ceil(h * u)) + 1) / u
        fy = cy + np.arange(-int(np.ceil(h * u)), int(np.ceil(h * u)) + 1) / u
        FY, FX = np.meshgrid(fy, fx, indexing="ij")
        fine = map_coordinates(img, [FY, FX], order=1, mode="nearest")
        fs = sign * fftconvolve(fine - fine.mean(), disk_kernel(r_px * u, supersample=1)[::-1, ::-1],
                                mode="same")
        win = np.hypot(FX - cx, FY - cy) > 1.5
        fs[win] = -np.inf
        i, j = np.unravel_index(np.argmax(fs), fs.shape)
        di, dj = _parabolic_peak(fs, i, j)
        cx, cy = float(fx[j] + dj / u), float(fy[i] + di / u)
    return cx, cy


# ------------------------------------------------------------------- ESF / LSF
def smooth_esf(esf: np.ndarray, tolerance: float = 0.0) -> np.ndarray:
    """Least-squares closest non-decreasing curve to a rising, normalised ESF.

    ``tolerance`` (a fraction of the edge contrast) allows each point to fall by up to that much
    below its predecessor, which keeps edge enhancement (Chen et al. used 0-3 %). Solved exactly:
    ``Y[i+1] >= Y[i] - t``  is the same as  ``Y[i] + t*i``  non-decreasing.
    """
    i = np.arange(esf.size, dtype=float)
    return isotonic_regression(esf + tolerance * i, increasing=True).x - tolerance * i


def hann_window(n: int, peak: int, half_width: float) -> np.ndarray:
    """Hann window of half-width ``half_width`` samples centred on index ``peak`` (zero outside)."""
    x = (np.arange(n) - peak) / half_width
    return np.where(np.abs(x) <= 1, 0.5 * (1 + np.cos(np.pi * x)), 0.0)


def _ttf_from_lsf(lsf, pos, f) -> np.ndarray:
    t = np.abs(np.exp(-2j * np.pi * np.outer(f, pos)) @ lsf)
    return t / t[0]


# ------------------------------------------------------------------ main entry
def measure_ttf(images: np.ndarray, center, roi_radius: float, rod_diameter: float, psize: float, *,
                upsample: int = 10, center_mode: CenterMode = "per slice", groups=None, bin_fraction: float = 0.1,
                smooth: bool = True, monotonic_tolerance: float = 0.0, hann: bool = True,
                hann_half_width: float | None = None, f_max: float | None = None,
                slice_thickness: float = np.nan, series_uid: str | None = None,
                slices: tuple[int, int] | None = None) -> TTF:
    """Measure the in-plane TTF of a cylindrical rod insert.

    Parameters
    ----------
    images : ``(slices, rows, cols)`` HU array, or one 2-D image
    center : approximate rod centre ``(cx, cy)`` in pixels (x = column, y = row)
    roi_radius : ROI radius in mm (Chen et al. use an ROI twice the rod diameter wide, i.e. a radius
        equal to the diameter); it must leave background around the rod
    rod_diameter : nominal rod diameter in mm (used to build the idealised rod for centre finding)
    psize : pixel size in mm
    upsample : upsampling factor of the sub-pixel centre search
    center_mode : ``"per slice"`` (each slice's own centre), ``"linear fit"`` (centres fitted by a
        straight line through the slices of each group - steadier at low CNR, follows a tilted rod) or
        ``"mean"`` (one centre per group)
    groups : group label of every slice (e.g. which series it came from); slices of different groups may
        have the rod in different places (a phantom repositioned between scans). Each group's first slice
        is searched within one rod radius of ``center``; later slices start from the previous one.
        Default: all slices form one group.
    bin_fraction : ESF bin width as a fraction of the pixel size
    smooth, monotonic_tolerance : edge-preserving ESF smoothing and its tolerance (fraction of contrast)
    hann, hann_half_width : Hann window on the LSF and its half-width in mm (default: the largest
        window that fits symmetrically about the edge inside the ROI)
    """
    stack = np.asarray(images, dtype=float)
    if stack.ndim == 2:
        stack = stack[None]
    n_sl, ny, nx = stack.shape
    rod_r = rod_diameter / 2
    if roi_radius <= 1.2 * rod_r:
        raise ValueError(f"the ROI radius ({roi_radius:.1f} mm) must be clearly larger than the rod radius "
                         f"({rod_r:.1f} mm); Chen et al. use an ROI radius equal to the rod diameter")
    if not 0 < bin_fraction <= 1:
        raise ValueError("the ESF bin width must be between 0 and 1 pixel")

    if center_mode not in ("per slice", "linear fit", "mean"):
        raise ValueError(f"unknown centre mode {center_mode!r}")
    groups = np.zeros(n_sl, int) if groups is None else np.asarray(groups)
    if groups.shape != (n_sl,):
        raise ValueError("groups must give one label per slice")

    # 1) centre of every slice: each group's first slice is searched widely around the given centre,
    #    later slices start from the previous slice's centre
    centers = []
    start = tuple(map(float, center))
    for i, sl in enumerate(stack):
        new_group = i == 0 or groups[i] != groups[i - 1]
        guess = start if new_group else tuple(centers[-1])
        try:
            try:
                c = find_rod_center(sl, guess, rod_diameter, psize, upsample=upsample,
                                    search=rod_r if new_group else None)
            except ValueError:
                if new_group:
                    raise
                c = find_rod_center(sl, guess, rod_diameter, psize, upsample=upsample, search=rod_r)
        except ValueError as exc:
            raise ValueError(f"slice {i + 1} of {n_sl}: {exc}. Check the rod diameter and that the ROI is "
                             "centred on the rod") from exc
        centers.append(c)
    centers = np.array(centers)
    raw_centers = centers.copy()
    for g in np.unique(groups):
        m = groups == g
        if center_mode == "linear fit" and m.sum() > 1:
            k = np.nonzero(m)[0]
            centers[m] = np.column_stack([np.polyval(np.polyfit(k, raw_centers[m, j], 1), k) for j in (0, 1)])
        elif center_mode == "mean":
            centers[m] = raw_centers[m].mean(axis=0)

    # 2) radial distance of every pixel from its own slice's centre; pool all slices
    yy, xx = np.mgrid[0:ny, 0:nx]
    rs, vs, noise = [], [], []
    bg_lo = rod_r + 0.5 * (roi_radius - rod_r)              # outer half of the background annulus
    for (cx, cy), sl in zip(centers, stack):
        if cx - roi_radius / psize < 0 or cy - roi_radius / psize < 0 or \
                cx + roi_radius / psize > nx - 1 or cy + roi_radius / psize > ny - 1:
            raise ValueError("the ROI circle must lie entirely inside the image")
        r = np.hypot(xx - cx, yy - cy) * psize
        m = r <= roi_radius
        rs.append(r[m])
        vs.append(sl[m])
        bg = sl[(r >= bg_lo) & m]
        noise.append(bg.std(ddof=1))
    r_all, v_all = np.concatenate(rs), np.concatenate(vs)

    # plateaus: rod interior (inside half the radius) and outer background annulus
    core = float(v_all[r_all <= 0.5 * rod_r].mean())
    bg = float(v_all[r_all >= bg_lo].mean())
    contrast = abs(core - bg)
    noise = float(np.mean(noise))
    if contrast <= 0:
        raise ValueError("no contrast between the rod and the background")

    # 3) ESF in bins of bin_fraction x pixel size; empty bins (near the centre) are interpolated
    dr = psize * bin_fraction
    nb = int(np.ceil(roi_radius / dr))
    idx = np.minimum((r_all / dr).astype(int), nb - 1)
    cnt = np.bincount(idx, minlength=nb)
    tot = np.bincount(idx, weights=v_all, minlength=nb)
    grid = (np.arange(nb) + 0.5) * dr
    ok = cnt > 0
    esf_hu = np.interp(grid, grid[ok], tot[ok] / cnt[ok])
    esf_raw = (esf_hu - core) / (bg - core)                # 0 inside the rod -> 1 in the background

    # 4) edge-preserving smoothing
    esf = smooth_esf(esf_raw, monotonic_tolerance) if smooth else esf_raw

    # 5) LSF, Hann window centred on its peak, Fourier transform
    def lsf_and_ttf(e, use_hann):
        lsf = np.gradient(e, dr)
        sm = np.convolve(lsf, np.ones(5) / 5, mode="same")  # locate the peak robustly
        lo, hi = int(0.5 * rod_r / dr), int(min(nb - 1, (rod_r + 0.5 * (roi_radius - rod_r)) / dr))
        peak = lo + int(np.argmax(sm[lo:hi]))
        max_half = min(peak, nb - 1 - peak)
        half = max_half if hann_half_width is None else min(max_half, hann_half_width / dr)
        w = hann_window(nb, peak, half) if use_hann else (np.abs(np.arange(nb) - peak) <= half).astype(float)
        lw = lsf * w
        return lsf, lw, w, peak, half, _ttf_from_lsf(lw * dr, grid - grid[peak], f)

    nyq = 1.0 / (2 * psize)
    f_max = float(np.ceil(2 * nyq * np.sqrt(2))) if f_max is None else f_max
    f = np.linspace(0.0, f_max, int(round(f_max * 64)) + 1)
    lsf, lsf_w, window, peak, half, ttf = lsf_and_ttf(esf, hann)
    *_, ttf_plain = lsf_and_ttf(esf_raw, False)     # no smoothing, no Hann: for comparison

    # edge radius: where the ESF crosses 50 % (more robust than the LSF's single highest bin)
    lo = int(0.5 * rod_r / dr)
    above = np.nonzero(esf[lo:] >= 0.5)[0]
    if above.size:
        i = lo + int(above[0])
        e0, e1 = esf[i - 1], esf[i]
        edge_r = float(grid[i - 1] + (0.5 - e0) / (e1 - e0) * dr) if e1 > e0 else float(grid[i])
    else:
        edge_r = float(grid[peak])

    # centre variation within each group (RMS distance from the group's mean centre)
    dev = np.zeros(n_sl)
    for g in np.unique(groups):
        m = groups == g
        dev[m] = np.sum((raw_centers[m] - raw_centers[m].mean(0)) ** 2, axis=1)
    jitter = float(np.sqrt(dev.mean())) if n_sl > len(np.unique(groups)) else 0.0
    cnr = contrast / noise if noise > 0 else np.inf
    stats = {
        "f10": _crossing(f, ttf, 0.1), "f50": _crossing(f, ttf, 0.5), "noise": noise,
        "n_slices": n_sl, "center": (float(centers[:, 0].mean()), float(centers[:, 1].mean())),
        "centers": centers.tolist(), "centers_measured": raw_centers.tolist(), "center_jitter_px": jitter,
        "groups": groups.tolist(),
        "edge_radius": edge_r, "lsf_peak_radius": float(grid[peak]), "cnr": float(cnr), "cnr_effective": float(cnr * np.sqrt(n_sl)),
        "slices_for_cnr15": int(np.ceil((CNR_TARGET / cnr) ** 2)) if cnr > 0 else None,
        "hann_half_width_mm": float(half * dr),
        "ttf_unsmoothed": ttf_plain,
        "profiles": {"r": grid, "esf_raw": esf_raw, "esf": esf, "lsf": lsf, "lsf_windowed": lsf_w, "window": window,
                     "core_HU": core, "background_HU": bg},
    }
    return TTF(f=f, ttf=ttf, contrast=contrast, psize=float(psize), slice_thickness=slice_thickness,
               kind="XY", slices=slices, series_uid=series_uid, stats=stats,
               settings={"roi_radius": roi_radius, "rod_diameter": rod_diameter, "upsample": upsample,
                         "center_mode": center_mode, "n_groups": int(len(np.unique(groups))),
                         "bin_fraction": bin_fraction, "smooth": smooth,
                         "monotonic_tolerance": monotonic_tolerance, "hann": hann,
                         "hann_half_width": hann_half_width})
