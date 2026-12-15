# Porting notes

## Ported from the MATLAB source (logic unchanged)
- Task functions (designer / gaussian / flat nodules; `W = |psize^2 FFT(task)|^2`)
- TTF 1-D/2-D/3-D resampling and blurring; NPS 2-D resampling (2-D and radial modes),
  variance-preserving rescale, correlated-noise synthesis (3-D NPS too)
- Detectability index: `d' = sqrt( (ΣW T² E² df²)² / (Σ(W T² E⁴ NPS + I) df²) )`,
  models NPW/NPWE/NPWi/NPWEi, internal noise `I = α (d/1000)² σ²`, `AUC = Φ(d'/√2)`

## Re-implemented (functions live in git submodules that were NOT in the archive)
The archive's `.gitmodules` lists `ImageQuality`, `UsefulTools`, `imtool3D`. These
were therefore written from the published methods, **not** translated, and may not
match the MATLAB numbers exactly:
- `get2DNPS` → `measure_nps`: poly-2 detrend per ROI, ensemble-averaged |FFT|²,
  ∫NPS = variance; `fpeak` = argmax, `fav` = NPS-weighted mean frequency.
- `get2DTTF` → `measure_ttf`: centroid refinement, radial ESF binning, LSF window
  about the edge, direct DFT. Rod/background plateau conventions are assumptions.
- `getVisualResponseFunction` → `visual_response`: `E = f^1.3 exp(-0.04 f²)` (cycles/deg),
  peak-normalised. **Only affects NPWE/NPWEi.** The normalisation also affects the
  absolute internal-noise term of NPWEi. `"eckstein"` mode raises `NotImplementedError`.
- `getFFTfrequency` → `fft_frequency` (fftshift-ordered `fftfreq`).
- `loadCTdata` → `load_ct_series` (pydicom).

## Deliberate deviations from the MATLAB code
- Odd-sized grids: MATLAB applies `fftshift` to un-shift a filter; Python uses
  `ifftshift` (identical for even N, correct for odd N).
- Non-square grids with scalar `psize`: MATLAB reuses the x frequency axis for y;
  Python broadcasts `psize`/`N` to (x, y) pairs.
- `getResampled3DTTF` returned the wrong output in its 4-output branch
  (`varargout{3}` assigned twice); `resampled_3d` returns `(fx, fy, fz, T)`.
- `imquest_Dprime.args` listed `model` twice; dropped.
- Randomness is explicit (`rng=` seed) instead of MATLAB's global RNG.

## Known limitation: single-image TTF is noise-sensitive
`measure_ttf` differentiates a raw radially binned ESF. On the noisy demo slice (CNR about 20) the same
image gave f50 = 0.26 mm⁻¹ with a 9 mm ROI radius and 0.39 mm⁻¹ with a 12 mm radius (true 0.31). Over eight
noise realisations the scatter is about ±10 % and the mean shifts with ROI size. Noise-free data is
accurate to about 2 %. Averaging slices (now supported) roughly halves the scatter: over ten realisations of the 8-slice demo,
f50 = 0.301 ± 0.022 mm⁻¹ from all slices versus 0.288 ± 0.038 mm⁻¹ from one (true 0.312). Slices are averaged
about a single refined centre, so a rod that is tilted relative to the scan axis will blur the averaged
edge; keep the range short for such phantoms. An ESF fit (as in the published circular-edge method) and a
comparison with MATLAB output are the remaining steps for the TTF.
