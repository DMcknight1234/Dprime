import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from imquest import NPS, measure_nps, measure_ttf
from imquest.measure.ttf import find_rod_center, hann_window, smooth_esf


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


def _synthetic_rod(psize=0.5, n=160, diameter=25.4, sigma=0.6, contrast=100.0, noise=2.0,
                   center=(79.7, 80.3), nslices=5, seed=0, drift=(0.0, 0.0)):
    k = 9                                                  # odd supersampling: pixel centres sampled exactly
    hp = psize / k
    yy, xx = np.mgrid[0:n * k, 0:n * k]
    rng = np.random.default_rng(seed)
    out = []
    for s in range(nslices):
        cx, cy = center[0] + drift[0] * s, center[1] + drift[1] * s
        r = np.hypot((xx + 0.5) * hp - (cx + 0.5) * psize, (yy + 0.5) * hp - (cy + 0.5) * psize)
        img = gaussian_filter(contrast * (r <= diameter / 2), sigma / hp)[k // 2::k, k // 2::k]
        out.append(img + rng.normal(0, noise, img.shape) if noise else img)
    return np.array(out), (psize, n, center)


def _true_f(sigma, level):
    return np.sqrt(np.log(1 / level) / (2 * np.pi**2)) / sigma


def _pe(ttf, sigma, psize):
    """Chen et al. Eq. 4 (1-D): integrated |TTF - truth| / integrated truth, up to Nyquist."""
    m = ttf.f <= 1 / (2 * psize)
    true = np.exp(-2 * np.pi**2 * sigma**2 * ttf.f[m] ** 2)
    return np.trapezoid(np.abs(ttf.ttf[m] - true), ttf.f[m]) / np.trapezoid(true, ttf.f[m])


def test_find_rod_center_subpixel():
    imgs, (ps, n, c) = _synthetic_rod(noise=0.0, nslices=1)
    assert find_rod_center(imgs[0], (76, 84), 25.4, ps) == pytest.approx(c, abs=0.01)
    noisy, _ = _synthetic_rod(noise=20.0, nslices=1, seed=3)          # CNR 5
    assert find_rod_center(noisy[0], (76, 84), 25.4, ps) == pytest.approx(c, abs=0.2)
    dark = -imgs[0]                                                   # an air rod (negative contrast)
    assert find_rod_center(dark, (76, 84), 25.4, ps) == pytest.approx(c, abs=0.01)
    with pytest.raises(ValueError, match="inside the image"):
        find_rod_center(imgs[0], (20, 80), 25.4, ps)


def test_smooth_esf_is_monotonic_least_squares():
    y = np.array([0.0, 0.2, 0.1, 0.5, 0.45, 1.0, 1.1, 1.0])
    z = smooth_esf(y)
    assert np.all(np.diff(z) >= -1e-12)
    assert z[1] == pytest.approx(0.15) and z[2] == pytest.approx(0.15)      # pooled violators
    loose = smooth_esf(y, tolerance=0.06)
    assert np.all(np.diff(loose) >= -0.06 - 1e-12)
    assert loose[6] > loose[7]                        # small overshoot (edge enhancement) kept
    assert np.sum((loose - y) ** 2) <= np.sum((z - y) ** 2)


def test_hann_window():
    w = hann_window(11, 5, 5)
    assert w[5] == 1 and w[0] == 0 and w[10] == 0 and w[4] == pytest.approx(w[6])
    assert np.all(hann_window(11, 5, 2)[:3] == 0)


def test_measure_ttf_noise_free_is_exact():
    sigma = 0.6
    imgs, (ps, n, c) = _synthetic_rod(sigma=sigma, noise=0.0, nslices=1)
    ttf = measure_ttf(imgs, (76, 84), roi_radius=25.4, rod_diameter=25.4, psize=ps)
    assert ttf.ttf[0] == pytest.approx(1.0)
    assert ttf.f50 == pytest.approx(_true_f(sigma, 0.5), rel=0.01)
    assert ttf.f10 == pytest.approx(_true_f(sigma, 0.1), rel=0.02)
    assert _pe(ttf, sigma, ps) < 0.01
    assert ttf.stats["center"] == pytest.approx(c, abs=0.01)
    assert ttf.stats["edge_radius"] == pytest.approx(12.7, abs=0.05)              # ESF 50 % crossing
    assert ttf.contrast == pytest.approx(100.0, rel=0.01)


def test_measure_ttf_noisy_multi_slice():
    sigma = 0.6
    imgs, (ps, n, c) = _synthetic_rod(sigma=sigma, noise=10.0)            # CNR 10 per slice, 5 slices
    ttf = measure_ttf(imgs, (76, 84), 25.4, 25.4, ps)
    st = ttf.stats
    assert st["n_slices"] == 5 and len(st["centers"]) == 5
    assert ttf.noise == pytest.approx(10.0, rel=0.1)                       # per-slice background SD
    assert st["cnr"] == pytest.approx(10.0, rel=0.1)
    assert st["cnr_effective"] == pytest.approx(10.0 * np.sqrt(5), rel=0.1)
    assert st["slices_for_cnr15"] == 3                                     # Chen et al. Eq. 5: (15/10)^2
    assert _pe(ttf, sigma, ps) < 0.10                                      # Chen et al.: < 10 % at CNR >= 15
    assert np.all(np.diff(st["profiles"]["esf"]) >= -1e-12)               # smoothed ESF is monotonic


def test_each_denoising_step_reduces_error():
    sigma, errs = 0.6, {}
    configs = {"none": dict(smooth=False, hann=False), "smooth": dict(smooth=True, hann=False),
               "hann": dict(smooth=False, hann=True), "both": dict(smooth=True, hann=True)}
    for name, kw in configs.items():
        errs[name] = np.mean([_pe(measure_ttf(_synthetic_rod(sigma=sigma, noise=20.0, nslices=1, seed=s)[0],
                                              (76, 84), 25.4, 25.4, 0.5, **kw), sigma, 0.5) for s in range(8)])
    assert errs["both"] < errs["smooth"] < errs["none"] and errs["both"] < errs["hann"] < errs["none"]
    assert errs["both"] < 0.6 * errs["none"]


def test_center_modes_with_a_tilted_rod():
    imgs, (ps, *_) = _synthetic_rod(noise=5.0, nslices=6, drift=(0.4, 0.0))
    per = measure_ttf(imgs, (76, 84), 25.4, 25.4, ps, center_mode="per slice")
    fit = measure_ttf(imgs, (76, 84), 25.4, 25.4, ps, center_mode="linear fit")
    mean = measure_ttf(imgs, (76, 84), 25.4, 25.4, ps, center_mode="mean")
    xs = np.array(per.stats["centers"])[:, 0]
    assert np.diff(xs) == pytest.approx(0.4, abs=0.1)                      # follows the drift
    assert np.array(fit.stats["centers"])[:, 0] == pytest.approx(79.7 + 0.4 * np.arange(6), abs=0.1)
    assert len({tuple(c) for c in mean.stats["centers"]}) == 1
    assert mean.f50 < per.f50                                              # one centre blurs the edge


def test_measure_ttf_validation():
    imgs, (ps, *_) = _synthetic_rod(noise=0.0, nslices=1)
    with pytest.raises(ValueError, match="ROI radius"):
        measure_ttf(imgs, (76, 84), 14.0, 25.4, ps)
    with pytest.raises(ValueError, match="bin width"):
        measure_ttf(imgs, (76, 84), 25.4, 25.4, ps, bin_fraction=0)
    with pytest.raises(ValueError, match="centre mode"):
        measure_ttf(imgs, (76, 84), 25.4, 25.4, ps, center_mode="median")


def test_measure_ttf_groups_follow_a_repositioned_rod():
    a, (ps, *_) = _synthetic_rod(noise=5.0, nslices=3, center=(79.7, 80.3), seed=1)
    b, _ = _synthetic_rod(noise=5.0, nslices=3, center=(84.2, 77.1), seed=2)        # moved 4.5 px, 3.2 px
    stack, groups = np.concatenate([a, b]), [0, 0, 0, 1, 1, 1]
    ttf = measure_ttf(stack, (79, 81), 25.4, 25.4, ps, groups=groups)
    c = np.array(ttf.stats["centers"])
    assert c[:3] == pytest.approx(np.tile((79.7, 80.3), (3, 1)), abs=0.1)
    assert c[3:] == pytest.approx(np.tile((84.2, 77.1), (3, 1)), abs=0.1)
    assert ttf.stats["center_jitter_px"] < 0.1
    fit = measure_ttf(stack, (79, 81), 25.4, 25.4, ps, groups=groups, center_mode="linear fit")
    assert np.array(fit.stats["centers"])[3:] == pytest.approx(np.tile((84.2, 77.1), (3, 1)), abs=0.1)
    with pytest.raises(ValueError, match="one label per slice"):
        measure_ttf(stack, (79, 81), 25.4, 25.4, ps, groups=[0, 1])


def test_measure_ttf_reports_a_missing_rod():
    imgs, (ps, *_) = _synthetic_rod(noise=0.0, nslices=1, n=240, center=(119.7, 120.3))
    with pytest.raises(ValueError, match="slice 1 of 1: the rod was not found.*rod diameter"):
        measure_ttf(imgs, (119.7 + 40, 120.3), 25.4, 25.4, ps)        # ROI 20 mm away from the rod


def test_measure_ttf_signed_contrast():
    imgs, (ps, *_) = _synthetic_rod(noise=2.0, nslices=2)
    bright = measure_ttf(imgs, (76, 84), 25.4, 25.4, ps)
    dark = measure_ttf(-imgs, (76, 84), 25.4, 25.4, ps)
    assert bright.contrast == pytest.approx(100, rel=0.02) and dark.contrast == pytest.approx(-100, rel=0.02)
    assert dark.f50 == pytest.approx(bright.f50, rel=0.01)                 # the TTF does not depend on the sign
    assert dark.stats["cnr"] == pytest.approx(bright.stats["cnr"], rel=0.01) and dark.stats["cnr"] > 0


def _correlated_stack(n=20, size=256, ps=0.7, seed=0):
    f = np.linspace(0, 1 / ps, 400)
    src = NPS.from_radial(f, f * np.exp(-(f / 0.35) ** 2), noise=15.0)
    rng = np.random.default_rng(seed)
    return np.stack([src.correlated_noise(ps, (size, size), "radial", rng) for _ in range(n)]), ps


def test_zero_padding_preserves_variance_and_refines_frequency():
    imgs, ps = _correlated_stack()
    rois = [(0, 0, 64, 64), (128, 0, 64, 64), (0, 128, 64, 64), (128, 128, 64, 64)]
    plain = measure_nps(imgs, rois, ps)
    padded = measure_nps(imgs, rois, ps, pad=256)
    assert padded.nps_2d.shape == (256, 256) and padded.settings["transform_size"] == (256, 256)
    assert padded.stats["df"] == pytest.approx(1 / (256 * ps)) and plain.stats["df"] == pytest.approx(1 / (64 * ps))
    assert padded.f.size == 4 * plain.f.size                                   # rings one padded step wide
    for n in (plain, padded):                                                  # ∬NPS = variance, exactly
        volume = n.nps_2d.sum() * (n.fx[1] - n.fx[0]) * (n.fy[1] - n.fy[0])
        assert volume == pytest.approx(n.noise ** 2, rel=1e-9)
    assert padded.noise == plain.noise
    assert abs(padded.fpeak - 0.35 / np.sqrt(2)) < 0.01                       # true peak 0.247 mm⁻¹
    same = measure_nps(imgs, rois, ps, pad=64)                                 # padding = ROI size: none
    np.testing.assert_allclose(same.nps_2d, plain.nps_2d)
    with pytest.raises(ValueError, match="at least the ROI size"):
        measure_nps(imgs, rois, ps, pad=32)


def test_zero_padding_keeps_the_white_noise_level():
    rng = np.random.default_rng(1)
    nps = measure_nps(rng.normal(0, 10, (30, 128, 128)), [(0, 0, 64, 64), (64, 64, 64, 64)], 0.5, pad=256)
    level = nps.nps[nps.f >= 0.1]
    assert np.mean(level) == pytest.approx(100 * 0.5 * 0.5, rel=0.02)         # sigma² · px · py, unchanged
    # the quadratic surface fit removes some power within ~1.5 ROI-frequency steps of zero (here < 0.1 /mm)
    assert np.mean(nps.nps[nps.f < 0.1]) < 0.8 * np.mean(level)


def test_quadratic_background_is_removed_exactly():
    imgs, ps = _correlated_stack(n=6)
    y, x = np.mgrid[0:256, 0:256]
    surface = 40 + 0.3 * x - 0.2 * y + 0.004 * (x - 128) ** 2 + 0.002 * x * y - 0.003 * (y - 90) ** 2
    rois = [(10, 20, 64, 64), (150, 140, 64, 64)]
    clean = measure_nps(imgs, rois, ps, pad=256)
    trended = measure_nps(imgs + surface, rois, ps, pad=256)
    np.testing.assert_allclose(trended.nps, clean.nps, rtol=1e-6)
    assert trended.noise == pytest.approx(clean.noise, rel=1e-9)
    assert measure_nps(surface[None], rois, ps).noise < 1e-9                   # a pure quadratic leaves nothing
