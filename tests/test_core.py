import numpy as np
import pytest

from imquest import NPS, NPS3D, TTF, Detectability, Model, TaskFunction, visual_response


def flat_ttf(fmax=40.0):
    f = np.linspace(0, fmax, 400)
    return TTF(f=f, ttf=np.ones_like(f), contrast=100.0, psize=0.5)


def test_task_designer_peak_and_parseval():
    t = TaskFunction(diameter=5, contrast=15, psize=0.05, n_pixels=300)
    c = t.n_pixels // 2
    assert t.image[c, c] == pytest.approx(15.0)
    assert t.image.max() == pytest.approx(15.0)
    # DC of W equals (integral of task)^2
    assert t.W[c, c] == pytest.approx((t.image.sum() * t.psize**2) ** 2)
    # Parseval: sum(W) df^2 == sum(task^2) psize^2
    assert t.W.sum() * t.df**2 == pytest.approx((t.image**2).sum() * t.psize**2, rel=1e-9)


@pytest.mark.parametrize("profile", ["designer", "gaussian", "flat", "Flat"])
def test_task_profiles(profile):
    t = TaskFunction(profile=profile, n=0.3 if profile.lower() == "gaussian" else 1)
    assert t.image.shape == (300, 300) and np.isfinite(t.image).all()


def test_task_bad_profile():
    with pytest.raises(ValueError):
        TaskFunction(profile="triangle")


def test_dprime_matches_analytic_ideal_case():
    """Ideal TTF + white noise: d'^2 = sum(task^2) psize^2 / N0."""
    t = TaskFunction(diameter=5, contrast=15)
    sigma = 10.0
    f = np.linspace(0, 20, 200)
    nps = NPS.from_radial(f, np.ones_like(f), noise=sigma, psize=0.5)
    n0 = sigma**2 * t.psize**2                    # NPS value after variance-preserving rescale
    expected = np.sqrt((t.image**2).sum() * t.psize**2 / n0)
    d = Detectability(t, flat_ttf(), nps, model="NPW", noise_mode="radial")
    assert d.dprime == pytest.approx(expected, rel=1e-6)
    assert 0.5 < d.auc <= 1.0


def test_dprime_scales_with_contrast_and_noise():
    f = np.linspace(0, 20, 200)
    nps = NPS.from_radial(f, np.ones_like(f), noise=10.0, psize=0.5)
    d1 = Detectability(TaskFunction(contrast=10), flat_ttf(), nps, noise_mode="radial").dprime
    d2 = Detectability(TaskFunction(contrast=20), flat_ttf(), nps, noise_mode="radial").dprime
    assert d2 == pytest.approx(2 * d1, rel=1e-9)
    nps2 = NPS.from_radial(f, np.ones_like(f), noise=20.0, psize=0.5)
    d3 = Detectability(TaskFunction(contrast=10), flat_ttf(), nps2, noise_mode="radial").dprime
    assert d3 == pytest.approx(d1 / 2, rel=1e-9)


def test_model_ordering_and_parse():
    f = np.linspace(0, 20, 200)
    nps = NPS.from_radial(f, np.exp(-f), noise=10.0, psize=0.5)
    t = TaskFunction()
    d = {m: Detectability(t, flat_ttf(), nps, model=m, noise_mode="radial").dprime
         for m in ("NPW", "NPWi", "NPWE", "NPWEi")}
    assert d["NPWi"] < d["NPW"]            # internal noise lowers d'
    assert d["NPWEi"] < d["NPWE"]
    assert Model.parse("npwei") is Model.NPWEI
    with pytest.raises(ValueError):
        Model.parse("CHO")


def test_eye_filter_peak_near_4_cycles_per_degree():
    fr = np.linspace(0.001, 5, 5000)
    fov, shown, dist = 15.0, 15.0, 500.0             # no magnification
    E = visual_response(fr, fov, shown, dist)
    f_deg = fr * dist * np.pi / 180
    assert f_deg[np.argmax(E)] == pytest.approx(4.0, abs=0.1)
    assert E.max() == pytest.approx(1.0, abs=1e-3)
    with pytest.raises(NotImplementedError):
        visual_response(fr, fov, shown, dist, mode="eckstein")


def test_ttf_resample_blur():
    t = flat_ttf()
    img = np.random.default_rng(0).normal(50, 5, (64, 48))
    out = t.blur(img, 0.5)
    assert out.shape == img.shape
    np.testing.assert_allclose(out, img, atol=1e-9)    # all-pass TTF is the identity
    g = TTF(f=np.linspace(0, 5, 100), ttf=np.exp(-np.linspace(0, 5, 100) ** 2), psize=0.5)
    blurred = g.blur(img, 0.5)
    assert blurred.mean() == pytest.approx(img.mean())
    assert blurred.std() < img.std()
    assert g.resampled_2d((0.5, 0.4), (64, 48)).shape == (48, 64)


def test_nps_resample_preserves_variance_and_noise_std():
    f = np.linspace(0, 3, 300)
    nps = NPS.from_radial(f, f * np.exp(-(f / 0.4) ** 2), psize=0.5)
    up = nps.resampled_2d(0.5, (96, 64), "radial")
    dfx, dfy = 1 / (96 * 0.5), 1 / (64 * 0.5)
    assert up.sum() * dfx * dfy == pytest.approx(nps.noise**2)
    n = nps.correlated_noise(0.5, (96, 64), rng=1)
    assert n.shape == (64, 96)
    assert n.std(ddof=1) == pytest.approx(nps.noise)
    with pytest.raises(ValueError):
        nps.resampled_2d(0.5, 64, "2d")                # no 2-D data available


def test_nps3d_variance_and_noise_std():
    fx = np.fft.fftshift(np.fft.fftfreq(16, 1.0))
    FY, FX, FZ = np.meshgrid(fx, fx, fx, indexing="ij")
    spec = np.exp(-(FX**2 + FY**2 + FZ**2) / 0.05)
    nps3 = NPS3D(fx=fx, fy=fx, fz=fx, nps=spec, noise=7.0)
    up = nps3.resampled_3d((1, 1, 1), (16, 16, 16))
    assert up.sum() * (1 / 16) ** 3 == pytest.approx(49.0)
    assert nps3.correlated_noise((1, 1, 1), (16, 16, 16), rng=0).std(ddof=1) == pytest.approx(7.0)


def test_detectability_image_and_summary():
    f = np.linspace(0, 20, 200)
    nps = NPS.from_radial(f, np.exp(-f), psize=0.5)
    d = Detectability(TaskFunction(n_pixels=128), flat_ttf(), nps, noise_mode="radial")
    assert d.image(rng=0).shape == (128, 128)
    s = d.summary()
    assert s["dprime"] == d.dprime and s["model"] == "NPW"


def test_task_spec_matches_the_exact_spectrum():
    from scipy.special import gamma, jv
    from imquest.task import TaskSpec

    def exact(f, D, C, n):
        a = np.pi * D * np.maximum(f, 1e-12)
        return C * 2 * np.pi * (D / 2) ** 2 * 2 ** n * gamma(n + 1) * jv(n + 1, a) / a ** (n + 1)

    f = np.linspace(0, 1.4, 50)
    for profile, n, tol in (("rect", 0, 5e-3), ("designer", 1.0, 1e-4)):
        t = TaskSpec(diameter=5, profile=profile, n=n or 1.0, contrast=-15)
        T = t.radial_spectrum(f)
        ref = exact(f, 5, -15, n)
        assert np.max(np.abs(T - ref)) / abs(ref[0]) < tol
    # a finite N × N grid agrees with the matched spectrum at its own frequencies k / (N·p) ...
    fk = np.arange(20) / (300 * 0.05)
    a = TaskSpec(diameter=5, grid_size=300).radial_spectrum(fk)
    b = TaskSpec(diameter=5).radial_spectrum(fk)
    assert np.max(np.abs(a - b)) / b[0] < 1e-9
    # ... and is linearly interpolated between them (coarse for a 15 mm field of view)
    mid = (fk[1:] + fk[:-1]) / 2
    a = TaskSpec(diameter=5, grid_size=300).radial_spectrum(mid)
    assert np.allclose(a, (b[1:] + b[:-1]) / 2)
    with pytest.raises(ValueError):
        TaskSpec(diameter=5, grid_size=50)              # 2.5 mm grid cannot hold a 5 mm task


def test_ttf_save_load_round_trip_without_pickle(tmp_path):
    from imquest.ttf import TTF
    f = np.linspace(0, 1, 11)
    t = TTF(f=f, ttf=np.exp(-f), psize=0.7, contrast=-950.0, name="Air", stats={"n_slices": 3})
    t.save(tmp_path / "a.npz")
    data = np.load(tmp_path / "a.npz", allow_pickle=False)     # nothing pickled in the file
    assert "stats_json" in data.files
    u = TTF.load(tmp_path / "a.npz")
    assert u.name == "Air" and u.contrast == -950 and u.stats["n_slices"] == 3
    assert np.allclose(u.ttf, t.ttf)


def _white_nps(ps=0.5, n=256, level=25.0):
    from imquest._fft import fft_frequency
    fx = fft_frequency(ps, n)
    return NPS(f=np.array([0, 1.0]), nps=np.array([level, level]), noise=1.0, psize=(ps, ps),
               fx=fx, fy=fx, nps_2d=np.full((n, n), level))


def test_npw_dprime_matches_the_band_limited_integral():
    """White NPS, TTF = 1: d′² = ∬_square |T|² df / NPS, with T the exact (Bessel) disk spectrum."""
    from scipy.special import j1
    from imquest.dprime import dprime
    from imquest.task import TaskSpec
    nps = _white_nps()
    ttf = TTF(f=np.linspace(0, 5, 501), ttf=np.ones(501), psize=0.5)
    g = np.linspace(-1, 1, 2001)
    F = np.hypot(*np.meshgrid(g, g))
    for D, tol in ((1, 0.01), (5, 0.003), (10, 0.002)):
        a = np.pi * D * np.maximum(F, 1e-12)
        T = 10 * np.pi * D ** 2 / 4 * 2 * j1(a) / a
        exact = np.sqrt((T ** 2).sum() * (g[1] - g[0]) ** 2 / 25.0)
        r = dprime(TaskSpec(diameter=D, contrast=10), ttf, nps)
        assert r.dprime == pytest.approx(exact, rel=tol)
        assert r.grid == (256, 256)


def test_dprime_ttf_is_zero_beyond_its_range_and_sign_free():
    from imquest.dprime import dprime, ttf_2d
    from imquest.task import TaskSpec
    nps = _white_nps()
    short = TTF(f=np.linspace(0, 0.3, 31), ttf=np.ones(31), psize=0.5)
    T2 = ttf_2d(short, nps.fx, nps.fy)
    F = np.hypot(*np.meshgrid(nps.fx, nps.fy))
    assert np.all(T2[F > 0.3 + 1e-9] == 0) and np.all(T2[F <= 0.3] == 1)
    full = TTF(f=np.linspace(0, 5, 501), ttf=np.ones(501), psize=0.5)
    t = TaskSpec(diameter=1, contrast=10)
    assert dprime(t, short, nps).dprime < dprime(t, full, nps).dprime
    neg = TaskSpec(diameter=1, contrast=-10)
    assert dprime(neg, full, nps).dprime == pytest.approx(dprime(t, full, nps).dprime)
    # d′ ∝ contrast, ∝ 1/√NPS
    assert dprime(TaskSpec(diameter=5, contrast=20), full, nps).dprime == pytest.approx(
        2 * dprime(TaskSpec(diameter=5, contrast=10), full, nps).dprime)
    assert dprime(t, full, _white_nps(level=100)).dprime == pytest.approx(dprime(t, full, nps).dprime / 2)
    with pytest.raises(ValueError, match="2-D"):
        dprime(t, full, NPS(f=np.array([0, 1.0]), nps=np.array([1.0, 1.0]), noise=1))


def test_eye_filter_presets_and_npwe():
    from imquest.dprime import ObserverParams, dprime
    from imquest.task import TaskSpec
    # preset peaks (cycles/degree): Eckstein 3.30, the others 4.0; Saunders' 3.22 is at 40 cm in cycles/mm
    peaks = {m: ObserverParams(observer="NPWE", eye_model=m).peak_cpd()
             for m in ("eckstein", "saunders", "burgess", "gang")}
    assert peaks["eckstein"] == pytest.approx(3.297, abs=1e-3)
    for m in ("saunders", "burgess", "gang"):
        assert peaks[m] == pytest.approx(4.0, abs=5e-3)
    o = ObserverParams(observer="NPWE")
    assert o.constants() == (1.5, 0.98, 0.68)                       # Eckstein is the default
    assert ObserverParams(observer="NPWE", eye_model="saunders", n=9).constants()[0] == 1.5   # presets fixed
    assert ObserverParams(observer="NPWE", eye_model="custom", n=2, c=1, a=1).constants() == (2, 1, 1)
    # ρ = f·R·π/(180·M), M = pitch·zoom/psize; E normalised to 1 at its peak, 0 at f = 0
    assert o.magnification(0.7) == pytest.approx(0.6 / 0.7)
    assert o.cpd_per_mm(0.7) == pytest.approx(500 * np.pi / 180 / (0.6 / 0.7))
    E = o.eye_filter(np.array([0.0, o.peak_mm(0.7), 0.05, 1.0]), 0.7)
    assert E[0] == 0 and E[1] == pytest.approx(1) and 0 < E[2] < 1 and 0 < E[3] < 1
    # NPWE with E ≡ 1 would equal NPW; with a real filter, white noise, TTF = 1: check against direct sums
    nps = _white_nps(ps=0.5)
    ttf = TTF(f=np.linspace(0, 5, 501), ttf=np.ones(501), psize=0.5)
    t = TaskSpec(diameter=5, contrast=10)
    r = dprime(t, ttf, nps, o)
    F = np.hypot(*np.meshgrid(nps.fx, nps.fy))
    W, E = t.W(nps.fx, nps.fy), o.eye_filter(F, 0.5)
    expect = (W * E ** 2).sum() / np.sqrt((W * E ** 4 * 25.0).sum() / ((nps.fx[1] - nps.fx[0]) ** 2))
    assert r.dprime == pytest.approx(expect, rel=1e-9) and r.observer == "NPWE"
    assert r.settings["observer"]["eye_model"] == "Eckstein 2003"
    assert r.settings["observer"]["peak_mm"] == pytest.approx(o.peak_mm(0.5))
    # filter scale cancels; zoom and distance only enter through R / M
    o2 = ObserverParams(observer="NPWE", zoom=6, distance=1000)
    assert dprime(t, ttf, nps, o2).dprime == pytest.approx(r.dprime, rel=1e-9)
    # the eye filter removes low frequencies, so NPWE < NPW for a large task
    assert r.dprime < dprime(t, ttf, nps, "NPW").dprime
