"""Command-line interface: ``imquest nps | ttf | dprime``."""
from __future__ import annotations

import argparse
import json
import sys

from . import (NPS, TTF, Detectability, TaskFunction, load_ct_series, measure_nps,
               measure_ttf)


def _floats(s: str) -> list[float]:
    return [float(v) for v in s.split(",")]


def _slice_range(ct, spec: str | None):
    if spec is None:
        return ct.volume, (0, len(ct.volume) - 1)
    a, b = _floats(spec)
    return ct.slice_range(a, b)


def _cmd_nps(a) -> None:
    ct = load_ct_series(a.dicom_dir, a.series_uid)
    vol, rng = _slice_range(ct, a.z_range)
    nps = measure_nps(vol, [_floats(r) for r in a.roi], ct.psize,
                      slice_thickness=ct.slice_thickness, series_uid=ct.series_uid, slices=rng)
    nps.save(a.out)
    print(json.dumps({"noise_HU": nps.noise, "fpeak": nps.fpeak, "fav": nps.fav, "out": a.out}))


def _cmd_ttf(a) -> None:
    ct = load_ct_series(a.dicom_dir, a.series_uid)
    vol, rng = _slice_range(ct, a.z_range)
    roi = a.roi_radius if a.roi_radius is not None else a.rod_diameter      # Chen et al.: ROI radius = diameter
    ttf = measure_ttf(vol, _floats(a.center), roi, a.rod_diameter, ct.psize[0], center_mode=a.center_mode,
                      slice_thickness=ct.slice_thickness, series_uid=ct.series_uid, slices=rng)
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
        sp.add_argument("dicom_dir")
        sp.add_argument("--series-uid")
        sp.add_argument("--z-range", help="z_start,z_stop in mm (default: all slices)")
        sp.add_argument("--out", required=True, help="output .npz file")

    sp = sub.add_parser("nps", help="measure the NPS from square ROIs")
    common(sp)
    sp.add_argument("--roi", action="append", required=True, metavar="X,Y,W,H",
                    help="ROI in pixels (repeatable)")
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
