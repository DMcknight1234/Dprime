"""Command-line interface: ``imquest nps | ttf | dprime``."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import NPS, TTF, Detectability, TaskFunction, load_image, measure_nps, measure_ttf


def _floats(s: str) -> list[float]:
    return [float(v) for v in s.split(",")]


def _load(a):
    """Load every folder (each one series, e.g. repeat scans) into one stack; select slices by z range."""
    img = load_image(a.dicom_dir[0], a.series_uid)
    for d in a.dicom_dir[1:]:
        img, warnings = img.append(load_image(d))
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
    idx = np.arange(img.n_slices)
    if a.z_range is not None:
        lo, hi = sorted(_floats(a.z_range))
        idx = idx[(img.positions >= lo) & (img.positions <= hi)]
        if idx.size == 0:
            raise SystemExit(f"no slices with z in [{lo}, {hi}] mm")
    return img, idx


def _cmd_nps(a) -> None:
    img, idx = _load(a)
    nps = measure_nps(img.volume[idx], [_floats(r) for r in a.roi], img.psize, pad=a.zero_pad,
                      slice_thickness=img.slice_thickness, series_uid=img.series_uid,
                      slices=tuple(int(i) for i in idx))
    nps.save(a.out)
    print(json.dumps({"noise_HU": nps.noise, "fpeak": nps.fpeak, "fav": nps.fav,
                      "roi_samples": nps.stats["n_rois"], "out": a.out}))


def _cmd_ttf(a) -> None:
    img, idx = _load(a)
    roi = a.roi_radius if a.roi_radius is not None else a.rod_diameter      # Chen et al.: ROI radius = diameter
    ttf = measure_ttf(img.volume[idx], _floats(a.center), roi, a.rod_diameter, img.psize[0],
                      center_mode=a.center_mode, groups=img.series_labels()[idx],
                      slice_thickness=img.slice_thickness, series_uid=img.series_uid,
                      slices=tuple(int(i) for i in idx))
    ttf.save(a.out)
    print(json.dumps({"contrast_HU": ttf.contrast, "f10": ttf.f10, "f50": ttf.f50, "out": a.out}))


def _cmd_dprime(a) -> None:
    task = TaskFunction(diameter=a.diameter, profile=a.profile, n=a.n, contrast=a.contrast,
                        psize=a.task_psize, n_pixels=a.task_pixels)
    det = Detectability(task, TTF.load(a.ttf), NPS.load(a.nps), model=a.model)
    print(json.dumps(det.summary(), indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="imquest", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("dicom_dir", nargs="+",
                        help="folder of DICOM images; give several (e.g. repeat scans) to pool their slices")
        sp.add_argument("--series-uid", help="series to use from the first folder, if it holds several")
        sp.add_argument("--z-range", help="z_start,z_stop in mm, applied to every folder (default: all slices); write --z-range=-5,5 "
                                                       "when it starts with a minus sign")
        sp.add_argument("--out", required=True, help="output .npz file")

    sp = sub.add_parser("nps", help="measure the NPS from square ROIs")
    common(sp)
    sp.add_argument("--roi", action="append", required=True, metavar="X,Y,W,H",
                    help="ROI in pixels (repeatable)")
    sp.add_argument("--zero-pad", type=int, default=256,
                    help="zero-padded transform size in px, >= the ROI size (default 256; = ROI size: no padding)")
    sp.set_defaults(func=_cmd_nps)

    sp = sub.add_parser("ttf", help="measure the in-plane TTF of a rod insert (Chen et al. 2014)")
    common(sp)
    sp.add_argument("--center", required=True, metavar="CX,CY", help="rod centre in pixels")
    sp.add_argument("--rod-diameter", type=float, required=True, help="nominal rod diameter in mm")
    sp.add_argument("--roi-radius", type=float, help="ROI radius in mm (default: the rod diameter)")
    sp.add_argument("--center-mode", default="per slice", choices=["per slice", "linear fit", "mean"])
    sp.set_defaults(func=_cmd_ttf)

    sp = sub.add_parser("dprime", help="compute the detectability index")
    sp.add_argument("--ttf", required=True)
    sp.add_argument("--nps", required=True)
    sp.add_argument("--model", default="NPW", choices=["NPW", "NPWE", "NPWi", "NPWEi"])
    sp.add_argument("--diameter", type=float, default=5.0, help="mm")
    sp.add_argument("--contrast", type=float, default=15.0, help="HU")
    sp.add_argument("--profile", default="designer", choices=["designer", "gaussian", "flat"])
    sp.add_argument("--n", type=float, default=1.0)
    sp.add_argument("--task-psize", type=float, default=0.05)
    sp.add_argument("--task-pixels", type=int, default=300)
    sp.set_defaults(func=_cmd_dprime)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
