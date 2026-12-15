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

## TTF measurement (replaces the original re-implementation)
The in-plane TTF now follows Chen et al., Med. Phys. 41(7) 071909 (2014), section 2.B, with the rod centre
found per slice by cross-correlation with an idealised disk (see the README for the steps and validation).
Choices the paper leaves open, made here:
- ROI radius defaults to the rod diameter ("ROI twice the size of the insert diameter").
- Plateaus for the contrast: rod interior within half the radius; background in the outer half of the
  annulus between the rod edge and the ROI. Background noise is the mean per-slice SD there.
- Monotonic smoothing is solved exactly (isotonic regression); the tolerance is applied per bin, as the
  paper describes ("between consecutive points"). Bins are unweighted, as in the paper's chi-squared.
- Hann window: centred on the LSF peak (5-bin smoothed to find it), half-width = the largest that fits
  symmetrically inside the ROI. The paper does not state the width; Fig. 4(h) shows a window spanning the
  whole profile.
- Reported edge radius = the ESF's 50 % crossing (the LSF peak of a pixel-sampled radial ESF is ragged).
Still to compare against the MATLAB imQuest output on real phantom data.
