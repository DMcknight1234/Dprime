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

* **Open** an image (button, *File ▸ Open*, or drag a DICOM file onto the window).
* **Display window**: level/width boxes, or drag the lines on the histogram next to the image; *Auto* returns
  to the DICOM header window. Mouse wheel zooms, drag pans, *Fit view* resets. The status bar shows
  x, y and HU under the cursor.
* **NPS**: double-click a uniform area to add a square ROI. Drag to move; drag a handle to resize (all ROIs
  stay the same size and the *ROI size* parameter follows); right-click an ROI to remove it.
* **TTF**: double-click the rod centre to place the ROI circle, drag its handle to resize. The dashed inner
  circle (*Inner circle ratio*) must lie fully inside the rod and the rod edge must lie between the two
  circles - a warning banner appears otherwise. *Measure* moves the ROI to the refined centre.
* **Results**: plot, a values table (*Copy values*), and *Export…* to CSV or NPZ. `F5` measures,
  `Ctrl+O` opens, `Ctrl+E` exports, `Ctrl+0` fits the view. *View ▸ Dark/Light theme* (remembered).

Try it without data:

    python -c "from imquest.demo import write_demo_dicoms; write_demo_dicoms('demo')"

creates `demo/nps_demo.dcm` (uniform, sigma = 15 HU) and `demo/ttf_demo.dcm` (6 mm rod, 120 HU, PSF
sigma = 0.6 mm, so the true f50 is about 0.31 mm⁻¹). On the TTF tab, double-click near pixel (258, 249).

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
ttf = measure_ttf(ct.volume[30:35], center=(256, 240), roi_radius=12, rod_radius=5, psize=ct.psize[0])
det = Detectability(TaskFunction(diameter=5, contrast=15), ttf, nps, model="NPWE")
print(det.dprime, det.auc)
```

## CLI

    imquest nps   DICOM_DIR --roi 100,100,64,64 --roi 300,100,64,64 --out nps.npz
    imquest ttf   DICOM_DIR --center 256,240 --roi-radius 12 --rod-radius 5 --out ttf.npz
    imquest dprime --ttf ttf.npz --nps nps.npz --model NPWE --diameter 5 --contrast 15

## MATLAB → Python map

| MATLAB                          | Python                                    |
|---------------------------------|-------------------------------------------|
| `imquest_TaskFunction`          | `imquest.TaskFunction`                    |
| `imquest_TTF`, `imquest_TTF_z`  | `imquest.TTF` (`kind="XY"/"Z"`)           |
| `imquest_NPS`, `imquest_NPS_3D` | `imquest.NPS`, `imquest.NPS3D`            |
| `imquest_Dprime`                | `imquest.Detectability`                   |
| `get2DNPS` / `get2DTTF`         | `imquest.measure_nps` / `measure_ttf`     |
| `loadCTdata`                    | `imquest.load_ct_series`, `load_single_image` |
| `writeToCSVFile`                | `.to_csv()`; `.save()/.load()` for `.npz` |
| `imquest.m` GUI                 | `imquest.qt` (single image per module for now) |

## Fidelity notes

See `PORTING_NOTES.md`: what was ported line-for-line, what was re-implemented because the source was
unavailable (the NPS/TTF measurement kernels and the eye filter), and the deliberate fixes.
**Validate against MATLAB output before relying on absolute numbers.**

## Not yet ported

Multi-slice averaging in the GUI, a d' module/tab, the ACR/Mercury phantom auto-analysis scripts,
z-axis TTF and 3-D NPS *measurement*, and report generation.
