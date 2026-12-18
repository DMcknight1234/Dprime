# imquest (Python)

Task-based CT image quality assessment following AAPM Report 233: measure the **TTF** (resolution) and
**NPS** (noise) and compute the **detectability index d'** for model observers (NPW, NPWE, NPWi, NPWEi).

This is a redesign into an idiomatic Python package of the MATLAB *imQuest* tool (Samei Research Group,
Duke University). It is a derivative work, licensed under the **GNU GPL v2** (see `LICENSE`); the original
is copyright Duke University.

## Install

    pip install -e ".[dev]"        # library + CLI + Qt GUI + tests
    pip install -e ".[qt]"         # library + CLI + Qt GUI only
    pip install -e .               # library + CLI only

The GUI uses **PySide6 (LGPL)** and **pyqtgraph**. (PyQt6 is GPLv3 and is not GPLv2-compatible.)

## Desktop GUI

    imquest-gui                    # or: python -m imquest.qt

One tab per analysis module (NPS, TTF). Each tab: **controls | image with ROIs | results**.

* **Open** images: *Open images…* (one file loads the rest of its series from the same folder; several
  files load just those), *Open folder…*, or drag files/folders onto the window. If a folder holds several
  series you are asked which one to load. Large series show a cancellable progress dialog.
* **Several series** (e.g. repeat scans of the phantom for more averages): *Add images…* / *Add folder…*
  (or *File ▸ Add…*) adds a series to the loaded ones, keeping the ROIs and parameters; a folder with
  several series offers them all ticked (untick any you don't want). Series must have the same matrix and pixel size; a
  warning appears if kernel, kVp, reconstruction FOV, slice thickness or exposure differ.
* **Slices**: the slider under the image (or `PgUp`/`PgDown`) scrolls through all slices; its label shows
  the series and slice. In *Series and slices to measure*, tick the series to include and set each one's
  slice range (*All*, *Current*, *First = current*, *Last = current*, or type the numbers; the range boxes
  follow the displayed series). *Same range in all* copies a range to every series. The ROIs apply to
  every selected slice, and the slider label says when the displayed slice is not measured. NPS ensemble-averages every ROI on every slice; TTF averages the slices before forming the
  edge spread function and reports the per-slice background noise. With several series the TTF finds the
  rod again in each one, so a phantom repositioned between scans is handled.
* **Display window**: level/width boxes, or drag the lines on the histogram next to the image; *Auto* returns
  to the DICOM header window. The **mouse wheel scrolls through the slices; Ctrl + wheel zooms** (a single
  image zooms with the plain wheel); drag pans; *Fit view* resets. The status bar shows x, y and HU under
  the cursor.
* **DICOM information** in the image corners: series description, number and date; scanner, kV, mA and mAs
  (per slice, so tube-current modulation shows), CTDIvol, kernel and pitch; slice, z, thickness, matrix,
  pixel size and FOV; window. *View ▸ Show DICOM information* turns it off. No patient information is read.
* **Pixel size** is always taken from the DICOM header (shown under the file name and in the image
  overlay); it is not editable.
* **NPS**: double-click a uniform area to add a square ROI. Drag to move; drag a handle to resize (all ROIs
  stay the same size and the *ROI size* parameter follows); right-click an ROI to remove it.
* **TTF**: set the *Rod diameter* (25.4 mm for the Mercury phantom), then double-click the centre of each rod
  to measure. Every ROI gets its own colour and a default name (*Rod 1*, *Rod 2*, ...); double-click a name
  in the ROI list to rename it (e.g. *Air*, *Bone*), *Remove ROI* or right-click a circle to delete it. The
  solid circle is the ROI (radius = rod diameter, as in Chen et al.); the dashed circle is the nominal rod
  edge. The exact centre of every slice is found automatically and the ROIs move to it. Each ROI gets a
  TTF curve in its colour and a column in the results table. Contrast is signed (rod minus background), so
  rods darker than the background, such as air, are negative. The *ESF* and *LSF* tabs show the ESF and LSF
  (for one ROI, also the binned ESF and the Hann window). A banner warns, per ROI, if the effective CNR is
  below 15 (with the number of slices needed), if no rod is found, if the edge is not where the rod
  diameter puts it, or if the centre wanders. Export writes one CSV with a TTF column per ROI, or one
  `.npz` per ROI. Centre upsampling, ESF bin width, ESF smoothing, monotonic tolerance and the Hann window
  are under *Advanced options* (collapsed; the defaults follow Chen et al.).
* **Results**: plot, a values table (*Copy values*), and *Export…* to CSV or NPZ. `F5` measures,
  `Ctrl+O` opens, `Ctrl+E` exports, `Ctrl+0` fits the view. *View ▸ Dark/Light theme* (remembered).

Try it without data:

    python -c "from imquest.demo import write_demo_dicoms; write_demo_dicoms('demo')"

creates 8-slice series `demo/nps/` (uniform, sigma = 15 HU) and `demo/ttf/` (25.4 mm rod, 120 HU,
noise 6 HU, PSF sigma = 0.6 mm, so the true f50 is 0.312 mm⁻¹), plus repeat scans `demo/nps_repeat/` and
`demo/ttf_repeat/` (in the TTF repeat the rod has moved by a few pixels). Open a folder, then *Add folder…*
its repeat; on the TTF tab, double-click near pixel (258, 249).

## NPS method

`measure_nps` subtracts a least-squares 2-D second-order surface from each ROI, zero pads it (*Zero
padding*, default 256 px, at least the ROI size), ensemble-averages |DFT|² over every ROI on every selected
slice (of every series), normalises by the ROI's pixel count so that ∬NPS = variance, radially averages in
rings one padded frequency step wide up to Nyquist, and reports f_peak and f_av as in TG-233 Eqs. 4–5. See [`docs/NPS_METHOD.md`](docs/NPS_METHOD.md) for the
step-by-step algorithm and a comparison with TG-233 and Boedeker et al. (2007).

## TTF method

`measure_ttf` follows Chen et al., *Med. Phys.* 41(7), 071909 (2014), section 2.B:

1. **Rod centre per slice** - maximum of the cross-correlation between the image and an idealised disk of
   the rod diameter, at whole-pixel then 10x-upsampled resolution (plus a parabola fit). Accurate to
   0.001 px on noise-free images and about 0.05 px at CNR 5. *Centre*: `per slice` (default), `linear fit`
   (straight line through the slices: steadier at low CNR, follows a tilted rod) or `mean`.
2. **Slice averaging** (Chen step 1) - every pixel's distance from *its own slice's* centre is computed and
   the samples of all slices are pooled: exact alignment, no image re-interpolation.
3. **ESF** in radial bins of 1/10 pixel (Chen step 2); empty bins near the centre are interpolated.
4. **Edge-preserving smoothing** (Chen step 3) - the closest monotonic curve in the least-squares sense,
   optionally allowing each point to fall by up to *Monotonic tolerance* % of the contrast below its
   neighbour to keep edge enhancement (Chen et al. used 0-3 %).
5. **LSF** = derivative of the ESF, multiplied by a **Hann window** centred on its peak (Chen step 4), as
   wide as fits symmetrically inside the ROI.
6. **TTF** = |DFT of the windowed LSF|, normalised to 1 at f = 0.

Each step can be switched off. Validation on simulated rods (Gaussian PSF sigma 0.6 mm, 0.7 mm pixels),
percent error against the true TTF up to Nyquist (Chen Eq. 4), mean ± SD over 20 noise realisations:

| CNR per slice | slices | no denoising | ESF smoothing | Hann | both |
|---|---|---|---|---|---|
| 10 | 1 | 20.0 ± 5.8 % | 9.9 ± 6.4 % | 7.2 ± 2.4 % | **4.8 ± 1.8 %** |
| 5  | 1 | 42.7 ± 11.8 % | 17.1 ± 10.6 % | 15.0 ± 4.3 % | **9.0 ± 3.4 %** |
| 5  | 8 | 25.3 ± 8.9 % | 8.0 ± 6.7 % | 5.5 ± 1.0 % | **3.1 ± 1.3 %** |
| 3  | 1 | 93.5 ± 80.6 % | 27.2 ± 13.4 % | 44.3 ± 45.6 % | **14.1 ± 6.0 %** |
| 3  | 8 | 45.0 ± 26.1 % | 14.8 ± 7.4 % | 9.3 ± 1.8 % | **5.1 ± 2.5 %** |

Noise-free: f50 0.3128 vs 0.3123 mm⁻¹ true, error 0.2 %. A rod drifting 0.3 px per slice (8 slices, CNR 5):
error 3.2 % with per-slice centres, 12.0 % with a single mean centre.

## d′ (detectability)

The **d′** tab computes a non-prewhitening (NPW) detectability index (TG-233 §2.2.4, Eq. 10) for every
ticked TTF with every ticked NPS.

* **TTFs.** Every TTF measured on the TTF tab is added automatically (one per ROI, named after it); saved
  TTF files (`.npz`, written by *Export results…*) can be loaded. Each ticked TTF gets its own task.
* **NPSs.** Every NPS measured on the NPS tab is added automatically ("NPS 1", "NPS 2", …; double-click to
  rename); saved NPS files can be loaded if they contain the 2-D NPS.
* **Contrast.** Each task takes its TTF's measured rod contrast, which can be overridden (*Reset contrasts*
  goes back). The sign does not affect d′.
* **Task.** Diameter (default 5 mm), shape (circular), profile: `rect` (uniform, sharp edge) or `designer`,
  c(r) = C·(1 − (2r/D)²)ⁿ with n editable (default 1, TG-233's recommendation). FWHM = D·√(1 − 0.5^(1/n)).
* **Grid (advanced).** The task is drawn with a hard edge on a 0.05 mm grid. By default its spectrum is
  evaluated directly at the NPS frequencies (*Match NPS*: the same as zero padding the task to the NPS field
  of view, no interpolation). A grid size N instead draws it on an N × N grid and linearly interpolates its
  spectrum onto the NPS frequencies (imQuest uses N = 300, a 15 mm field).

**Calculation.** On the measured 2-D NPS's own grid (its zero-padded size, the whole square up to Nyquist
along each axis):

    d′² = [Σ |T|² TTF² Δf]² / Σ |T|² TTF² NPS Δf

T is the task spectrum at the NPS frequencies; the TTF is the measured radial TTF rebuilt in 2-D assuming
isotropy, TTF(√(fx² + fy²)), linearly interpolated and **zero beyond its last measured frequency**; the NPS
is used exactly as measured (not radially averaged). Δf is the area of one frequency cell. No warning is
given if the TTF and NPS come from different scans. Check: with a white NPS and TTF = 1 the result matches
the exact (Bessel) disk spectrum integrated over the same square to within 0.5 % for a 1 mm task and
0.1 % for 5 mm (`tests/test_core.py`).

Results: a table of d′ for each TTF × NPS pair (hover for the signal and noise integrals), a tasks table,
the task image and contrast profile, and *Export d′ results…* to CSV.

**Observer.** *NPW* (above) or *NPWE*, which adds an eye filter E:

    d′² = [Σ |T|² TTF² E² Δf]² / Σ |T|² TTF² E⁴ NPS Δf

E² and E⁴ come from the NPWE template s·|E|² (Eckstein et al. 2003, Eq. 3), so E itself is used unsquared:

    E(ρ) = ρⁿ · exp(−c·ρᵃ),  normalised to a peak of 1 (the scale cancels in NPWE)
    ρ = f · R · π / (180 · M),  M = display pixel pitch × zoom / image pixel size

ρ is in cycles/degree, f in mm⁻¹ of the image, R the viewing distance (mm), M the display magnification
(display mm per image mm). M uses the NPS's pixel size. imQuest instead used the task grid (0.05 mm × 300),
which inflates M about 14× for 0.7 mm pixels. Defaults: pitch 0.2 mm, zoom 3, R = 500 mm.

| Eye filter (dropdown) | n | c | a | Peak (cycles/degree) | Source |
|---|---|---|---|---|---|
| Eckstein 2003 (default) | 1.5 | 0.98 | 0.68 | 3.30 | Opt. Express 11:460, Eq. 4; the filter imQuest's code uses |
| Saunders 2006 | 1.5 | 0.859 | 0.68 | 4.00 | Med. Phys. 33:308, Eq. 4: c = 3.22 with ρ in cycles/mm at 40 cm, converted to cycles/degree |
| Burgess 1994 | 1.3 | 0.0406 | 2 | 4.00 | JOSA A 11:1237; c set for a 4 cycles/degree peak |
| Gang 2011 | 1 | 0.25 | 1 | 4.00 | Med. Phys. 38:1754; c set for a 4 cycles/degree peak |
| Custom | editable | | | | |

n, c, a are shown for every preset and editable only for *Custom*. The tab shows the equation with the
current constants and where the peak falls in mm⁻¹ for the first ticked NPS. Solomon & Samei 2016 (Eq. 8)
pair c = 3.22 with ρ in cycles/degree (peak 0.57 cycles/degree) and square E before using E²/E⁴; this
is not offered as a preset. Exports record the observer, eye filter, constants, peak and viewing settings.

Planned: NPWi / NPWEi (internal noise).

## Architecture

    imquest.measure / .nps / .ttf / .observer / .io     core numerics (no UI, no pydantic)
    imquest.modules                                      analysis modules: Params + ROI kind + run() -> ModuleResult
    imquest.qt                                           desktop front end (reads modules; knows nothing about NPS/TTF)

A **module** (`imquest.modules.AnalysisModule`) declares a pydantic `Params` model, the `roi_kind` it
needs (`RECTS` or `CIRCLE`), `new_roi()` (what a user click creates) and `run(image, rois, params)`.
`run` returns a `ModuleResult` made only of plain data (values table, plot description, warnings,
`to_dict()` is JSON-serialisable), so a future web front end can render it unchanged. The Qt parameter
forms are generated from the `Params` schema (type, bounds, title, unit, tooltip).

Adding a module:

```python
from pydantic import BaseModel, Field
from imquest.modules import AnalysisModule, ModuleResult, ROIKind, Value

class MyParams(BaseModel):
    threshold: float = Field(10.0, title="Threshold", gt=0, json_schema_extra={"unit": "HU"})
    # json_schema_extra keys the form understands: "unit", "decimals", "advanced" (collapsed section),
    # "special" (text shown at the minimum value), "enabled_if" ({"other_field": value})

class MyModule(AnalysisModule):
    name, title, roi_kind, Params = "mine", "Mine", ROIKind.CIRCLE, MyParams
    def new_roi(self, image, params, x, y): return (x, y, 20.0)
    def run(self, image, rois, params):
        return ModuleResult(values=[Value("Something", 1.23, "HU")])
```

Register it in your package's `pyproject.toml` and it appears as a new tab:

```toml
[project.entry-points."imquest.modules"]
mine = "mypackage.mine:MyModule"
```

## Library use

```python
from imquest import load_ct_series, measure_nps, measure_ttf, TaskFunction, Detectability

ct = load_ct_series("path/to/dicom_dir")                      # HU volume + geometry
nps = measure_nps(ct.volume[10:20], [(100, 100, 64, 64)], ct.psize)
ttf = measure_ttf(ct.volume[30:35], center=(256, 240), roi_radius=25.4, rod_diameter=25.4, psize=ct.psize[0])
det = Detectability(TaskFunction(diameter=5, contrast=15), ttf, nps, model="NPWE")
print(det.dprime, det.auc)
```

## CLI

    imquest nps   DICOM_DIR [DICOM_DIR ...] --roi 100,100,64,64 --roi 300,100,64,64 [--zero-pad 256] --out nps.npz
    imquest ttf   DICOM_DIR [DICOM_DIR ...] --center 256,240 --rod-diameter 25.4 --out ttf.npz

Give several folders (repeat scans) to pool their slices; `--z-range=-45,0` selects slices by z in every
folder (use the `=` form when the range starts with a minus sign).
    imquest dprime --ttf ttf.npz --nps nps.npz --model NPWE --diameter 5 --contrast 15

## MATLAB → Python map

| MATLAB                          | Python                                    |
|---------------------------------|-------------------------------------------|
| `imquest_TaskFunction`          | `imquest.TaskFunction`                    |
| `imquest_TTF`, `imquest_TTF_z`  | `imquest.TTF` (`kind="XY"/"Z"`)           |
| `imquest_NPS`, `imquest_NPS_3D` | `imquest.NPS`, `imquest.NPS3D`            |
| `imquest_Dprime`                | `imquest.Detectability`                   |
| `get2DNPS` / `get2DTTF`         | `imquest.measure_nps` / `measure_ttf`     |
| `loadCTdata`                    | `imquest.load_ct_series`, `load_image`    |
| `writeToCSVFile`                | `.to_csv()`; `.save()/.load()` for `.npz` |
| `imquest.m` GUI                 | `imquest.qt` (single image per module for now) |

## Fidelity notes

See `PORTING_NOTES.md`: what was ported line-for-line, what was re-implemented because the source was
unavailable (the NPS/TTF measurement kernels and the eye filter), and the deliberate fixes.
**Validate against MATLAB output before relying on absolute numbers.**

## Not yet ported

A d' module/tab, enhanced (multi-frame) DICOM, per-slice rod-centre tracking for tilted rods, the ACR/Mercury phantom auto-analysis scripts,
z-axis TTF and 3-D NPS *measurement*, and report generation.
