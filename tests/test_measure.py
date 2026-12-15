import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from imquest import NPS, measure_nps, measure_ttf


def test_measure_nps_white_noise():
    rng = np.random.default_rng(0)
    sigma, ps = 10.0, 0.5
    imgs = rng.normal(0, sigma, (20, 128, 128))
    nps = measure_nps(imgs, [(0, 0, 64, 64), (64, 64, 64, 64)], ps)
    assert nps.noise == pytest.approx(sigma, rel=0.02)
    assert np.mean(nps.nps) == pytest.approx(sigma**2 * ps**2, rel=0.05)   # flat NPS
    # radial NPS integrates back to the variance
    var = np.trapezoid(nps.nps * 2 * np.pi * nps.f, nps.f)
    assert 0.6 < var / sigma**2 < 1.05            # square ROI corners lie beyond f_nyq
    assert nps.stats["n_rois"] == 40


def test_measure_nps_removes_background_trend():
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:64, 0:64]
    trend = 0.5 * x + 0.2 * y + 0.01 * x * y
    img = rng.normal(0, 5, (64, 64)) + trend
    assert measure_nps(img, [(0, 0, 64, 64)], 1.0).noise == pytest.approx(5.0, rel=0.1)


def test_measure_nps_validation():
    with pytest.raises(ValueError):
        measure_nps(np.zeros((8, 8)), [(0, 0, 4, 4), (0, 0, 5, 5)], 1.0)
    with pytest.raises(ValueError):
        measure_nps(np.zeros((8, 8)), [(6, 6, 4, 4)], 1.0)


def test_nps_synthesis_roundtrip():
    """Noise generated from a known NPS should measure back to the same shape."""
    f = np.linspace(0, 3, 600)
    ref = NPS.from_radial(f, f * np.exp(-(f / 0.4) ** 2), psize=0.5)
    imgs = np.stack([ref.correlated_noise(0.5, (128, 128), "radial", rng=i) for i in range(40)])
    got = measure_nps(imgs, [(0, 0, 128, 128)], 0.5)
    df = got.f[1] - got.f[0]
    assert abs(got.fpeak - ref.fpeak) <= 2 * df
    expect = np.interp(got.f, ref.f, ref.nps)
    expect *= np.sum(got.nps) / np.sum(expect)          # compare shape only
    m = expect > 0.1 * expect.max()
    assert np.mean(np.abs(got.nps[m] - expect[m]) / expect[m]) < 0.15


def _synthetic_rod(psize=0.5, n=128, radius=6.0, sigma=0.6, contrast=100.0, noise=2.0,
                   center=(63.7, 64.3), nslices=5, seed=0):
    k = 8                                                  # supersampling factor
    hp = psize / k
    yy, xx = np.mgrid[0:n * k, 0:n * k]
    r = np.hypot((xx + 0.5) * hp - (center[0] + 0.5) * psize,
                 (yy + 0.5) * hp - (center[1] + 0.5) * psize)
    disc = contrast * (r <= radius)
    blurred = gaussian_filter(disc, sigma / hp)
    img = blurred[k // 2::k, k // 2::k]                    # point-sample at pixel centres
    rng = np.random.default_rng(seed)
    return img + rng.normal(0, noise, (nslices, n, n)), (psize, n, center)


def test_measure_ttf_gaussian_psf():
    sigma = 0.6
    imgs, (ps, n, c) = _synthetic_rod(sigma=sigma)
    ttf = measure_ttf(imgs, center=(64, 64), roi_radius=12.0, rod_radius=4.0, psize=ps)
    assert ttf.ttf[0] == pytest.approx(1.0)
    assert ttf.contrast == pytest.approx(100.0, rel=0.03)
    assert ttf.noise == pytest.approx(2.0, rel=0.1)                    # per-slice background SD
    assert ttf.stats["n_slices"] == 5
    assert ttf.stats["center"][0] == pytest.approx(c[0], abs=0.3)
    f50 = np.sqrt(np.log(2) / (2 * np.pi**2)) / sigma
    f10 = np.sqrt(np.log(10) / (2 * np.pi**2)) / sigma
    assert ttf.f50 == pytest.approx(f50, rel=0.08)
    assert ttf.f10 == pytest.approx(f10, rel=0.10)


def test_measure_ttf_sharper_psf_has_higher_f50():
    a, (ps, *_ ) = _synthetic_rod(sigma=0.5)
    b, _ = _synthetic_rod(sigma=0.9)
    fa = measure_ttf(a, (64, 64), 12.0, 4.0, ps).f50
    fb = measure_ttf(b, (64, 64), 12.0, 4.0, ps).f50
    assert fa > fb
