"""Frequency-axis helpers shared by the TTF, NPS and observer modules."""
from __future__ import annotations

import numpy as np


def fft_frequency(psize: float, n: int) -> np.ndarray:
    """Centered (fftshift-ordered) frequency axis in cycles per unit of ``psize``.

    DC sits at index ``n // 2``, matching ``np.fft.fftshift(np.fft.fftn(x))``.
    """
    return np.fft.fftshift(np.fft.fftfreq(int(n), d=float(psize)))


def as_pair(value, name: str = "value") -> tuple[float, float]:
    """Broadcast a scalar to an (x, y) pair, or validate a length-2 sequence."""
    arr = np.atleast_1d(np.asarray(value, dtype=float))
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    if arr.size == 2:
        return float(arr[0]), float(arr[1])
    raise ValueError(f"{name} must be a scalar or (x, y) pair, got {value!r}")


def freq_grid_2d(psize, n):
    """Return ``(fx, fy, Fx, Fy, Fr)`` for pixel size ``psize`` and ``n`` = (Nx, Ny).

    Arrays have shape ``(Ny, Nx)`` (rows = y), like ``np.meshgrid(fx, fy)``.
    """
    px, py = as_pair(psize, "psize")
    nx, ny = (int(v) for v in as_pair(n, "n"))
    fx = fft_frequency(px, nx)
    fy = fft_frequency(py, ny)
    Fx, Fy = np.meshgrid(fx, fy)
    return fx, fy, Fx, Fy, np.hypot(Fx, Fy)
