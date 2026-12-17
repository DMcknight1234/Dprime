# NPS measurement: algorithm and comparison with TG-233 and Boedeker et al.

References:

* **TG-233**: AAPM Report 233, *Performance Evaluation of Computed Tomography Systems* (2019),
  sections 3.3.4.2 (noise texture), 3.3.5.1 (analysis) and 3.3.6 (caveats).
* **Boedeker**: Boedeker, Cooper & McNitt-Gray, "Application of the noise power spectrum in modern
  diagnostic MDCT: part I", *Phys. Med. Biol.* 52, 4027 (2007), sections 3.2–3.3. TG-233 refers to this
  paper for the NPS calculation.

## What `imquest.measure_nps` does

Input: a stack of slices (one or more series, e.g. repeat scans), a set of equal-sized square ROIs in pixel
coordinates (the same ROIs are used on every slice), and the pixel size.

1. **Extract** each ROI from each selected slice. Every (ROI, slice) pair is one *sample*; with *R* ROIs on
   *S* slices there are *N = R × S* samples.
2. **Detrend** each sample by subtracting the least-squares 2-D second-order polynomial
   (1, x, y, x², xy, y²). This removes the ROI mean and any slow background variation (cupping, gradients)
   across the ROI.
3. **Zero pad and Fourier transform** each detrended sample *d(x, y)*: it is padded with zeros to the
   *Zero padding* size (default 256 × 256; it must be at least the ROI size, and equal means no padding),
   transformed (no window), and the magnitude squared. Padding samples the spectrum more finely
   (frequency step 1/(256·Δx) instead of 1/(N·Δx)); it adds no information.
4. **Ensemble-average** over all *N* samples and normalise:

   NPS(fx, fy) = (Δx Δy / (Nx Ny)) · ⟨ |DFT{d}|² ⟩

   where Nx Ny is the ROI's own pixel count (not the padded size), so that the sum of the 2-D NPS times
   the frequency bin area equals the mean variance of the detrended samples (HU² mm²).
5. **Noise** = √(mean of the detrended samples' variances), i.e. the RMS of the detrended pixel values.
6. **Radial average**: every 2-D frequency point with 0 < f ≤ f_Nyquist (f = √(fx² + fy²)) is assigned to the
   nearest multiple of the (padded) frequency step Δf and the points in each ring are averaged. DC and the
   corners beyond the radial Nyquist frequency are left out.
7. **Summary metrics** on the radial NPS: f_peak = argmax NPS(f); f_av = Σ f·NPS(f) / Σ NPS(f).

## Comparison

| Step | imquest | TG-233 | Boedeker et al. |
|---|---|---|---|
| Data | Any number of slices from any number of series (repeat scans can be added) | Scan the phantom multiple times; target **100 ROIs** | 120 axial images per condition |
| ROI size / placement | Square, user-placed, all one size; default **64 × 64** | **64 × 64**, near the image centre, avoiding artefacts; several per image allowed | One centred **128 × 128** sub-image per image |
| Background removal | **2nd-order polynomial** per ROI | Refers to Boedeker | ROI **mean** subtracted; optionally **repeat-scan subtraction** (A − B)/√2 to remove structured noise |
| Transform | DFT after **zero padding** (default 256 × 256) | Refers to Boedeker | DFT after **zero padding** to 512 × 512 |
| Normalisation | Δx Δy/(Nx Ny) · ⟨\|DFT\|²⟩ (∫NPS = variance) | — | Standard (HU² cm²) |
| Radial average | Rings one padded step wide, up to radial Nyquist | "Radially re-binned/averaged" | 256 integer frequency bins |
| f_peak | argmax of radial NPS | Eq. 4: same | — |
| f_av | Σ f·NPS / Σ NPS over radial bins | Eq. 5: ∫ f·NPS df / ∫ NPS df (same, 1-D) | — |
| Noise value | RMS of detrended pixels in the NPS ROIs | Separate protocol: mean pixel SD of **5 ROIs** (~1 % of phantom area at centre, 12, 3, 6, 9 o'clock) over ≥ 3 images | Pixel SD |
| Precision shown | ROI samples, with the TG-233 target of 100 | — | Relative SD per frequency ≈ 1/√N (9 % for 120 images) |

**Agreements**: the normalisation, ensemble averaging, radial averaging and both summary metrics follow
the references; the default ROI size and the 100-sample target follow TG-233; pooling repeat scans (now
supported) is what TG-233's noise-texture protocol asks for.

**Differences that matter**:

1. **Detrending.** Quadratic detrending instead of mean subtraction. Simulated correlated noise
   (σ = 15 HU, 0.7 mm pixels, 64 × 64 ROIs centred 0–56 mm from the phantom centre, 13 ROIs × 25 slices =
   325 samples), with and without cupping that falls as r² to the edge of a 180 mm phantom:

   | Background | Detrend | Noise (HU) | f_peak (mm⁻¹) | f_av (mm⁻¹) | NPS at the lowest bin (HU² mm²) |
   |---|---|---|---|---|---|
   | Stationary noise | mean | 15.02 | 0.223 | 0.301 | 67 |
   | Stationary noise | quadratic | 15.01 | 0.223 | 0.303 | 49 |
   | + 5 HU cupping | mean | 15.03 | 0.223 | 0.297 | 134 |
   | + 5 HU cupping | quadratic | 15.01 | 0.223 | 0.303 | 49 |
   | + 20 HU cupping | mean | 15.26 | **0.022** | **0.244** | **1170** |
   | + 20 HU cupping | quadratic | 15.01 | 0.223 | 0.303 | 49 |

   (True value at the lowest bin, from the known spectrum: about 43; the measured value also contains
   spectral leakage from the unwindowed ROI.)

   On stationary noise the two agree except in the lowest one or two frequency bins (49 vs 67, true ≈ 43;
   both include some leakage, which the quadratic fit partly removes). A background trend goes straight into the lowest
   bins with mean subtraction: 5 HU of cupping doubles the lowest bin; 20 HU moves f_peak to the first bin
   and lowers f_av by 20 %. Boedeker's single centred ROI is the least affected placement. Quadratic
   detrending also removes slowly varying structured noise that TG-233 and Boedeker keep; for
   detectability calculations Boedeker notes structured noise *should* be included, so on a well-corrected
   scanner mean subtraction is the closer match to the references.
2. **Repeat-scan subtraction** (Boedeker 3.3) is not implemented. It isolates the quantum noise by
   subtracting two scans and dividing by √2; Boedeker found it complete only for axial scans with the same
   detector row and gantry start angle, and incomplete for helical scans. With repeat scans now loadable,
   it could be added as an option (it is not the right default for d′, which should include structured
   noise).
3. **Frequency sampling.** Zero padding (default 256 px) now refines the frequency step to 0.0056 mm⁻¹ for
   0.7 mm pixels, so f_peak is no longer limited to 0.022 mm⁻¹ steps. It does not reduce the noise of each
   ring: on a broad, flat peak f_peak can still move by a few hundredths of a mm⁻¹ between measurements.
   The quadratic surface fit suppresses the NPS within about 1.5 unpadded steps of zero frequency
   (f < 0.1 mm⁻¹ for a 32 mm ROI); padding shows this dip in more detail.
4. **Noise value.** The reported noise is the RMS of detrended pixels in the NPS ROIs, not TG-233's
   noise-magnitude protocol. On uniform phantoms the two are close; the TG-233 value is larger when there is
   a background trend or noise nonuniformity.
5. **Overlapping ROIs** are allowed and counted as independent samples, which overstates the precision.

## Not implemented (TG-233 metrics)

* Noise magnitude protocol (five ROIs at prescribed positions, ≥ 3 images).
* Noise nonuniformity: per-voxel SD across ≥ 20 repeat scans, NUI (Eq. 6) and the inhomogeneity index η
  (Eq. 7). Loading repeat scans is now possible, so this could be a module.
* 3-D NPS ("the analysis can also extend to 3D").
* NPS at defined noise levels (NPSₙ) / noise-normalised NPS.

## Precision

The relative SD of each 2-D NPS value is about 1/√N for N independent samples: ±20 % for 24, ±10 % for
100 (TG-233's target), ±5 % for 400. Radial averaging reduces this further at higher frequencies, where
each bin holds more 2-D points.
