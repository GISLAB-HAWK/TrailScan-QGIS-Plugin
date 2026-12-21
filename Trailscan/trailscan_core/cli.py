# -----------------------------------------------------------
# TrailScan core - command line interface (PyCharm / terminal)
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen et al.)
# Licensed under the terms of GNU GPL 2 (see LICENSE)
# -----------------------------------------------------------
"""Examples
  python -m trailscan_core models --models-dir C:\\TrailScan\\models --download Trail-Classes
  python -m trailscan_core run --laz tile.laz --model Trail-Classes --models-dir C:\\TrailScan\\models --out-dir out
  python -m trailscan_core run --laz tile.laz --model C:\\models\\TrailScan_Trail-Classes.onnx --ground-classes 2,20 --out-dir out
  python -m trailscan_core infer --normalized tile_26.tif --model All-Trails-Net --models-dir C:\\TrailScan\\models --out-dir out
  python -m trailscan_core batch --laz-dir tiles --model Thuringia --out-dir out
  python -m trailscan_core models [--models-dir DIR] [--download NAME]
  python -m trailscan_core preprocess --laz tile.laz --out tile_26.tif --profile models2026 --ground-classes 2
"""
import argparse, glob, os, sys, time
from .config import PreprocessConfig, PROFILES, PROFILE_2026
from .models import load_registry, resolve_model, download, bundled_models
from .pipeline import run_all, run_inference_on_raster, default_output_paths
from .preprocess import preprocess


def _ground(s: str):
    return tuple(int(x) for x in s.replace(";", ",").split(",") if x.strip())


def _pre_cfg(a, model: str = None) -> PreprocessConfig:
    """--profile if given, else the profile of the model (run/batch), else the 2026 profile."""
    profile = getattr(a, "profile", None)
    if not profile and model:
        try:
            profile = resolve_model(model, getattr(a, "models_dir", None), log=lambda m: None).preprocessing
        except Exception:
            profile = None
    return PreprocessConfig(profile=profile or PROFILE_2026, ground_classes=_ground(a.ground_classes),
                            pdal_executable=a.pdal)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trailscan_core", description="TrailScan processing outside QGIS (same code as the plugin)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p, laz=True):
        p.add_argument("--model", required=True, help="registry name (Thuringia, Trail-Classes, All-Trails-Net) or path to .onnx")
        p.add_argument("--models-dir", default=None, help="folder with downloaded registry models")
        p.add_argument("--out-dir", required=True)
        p.add_argument("--batch-size", type=int, default=None, help="override inference batch size (ignored for static-batch models)")
        if laz:
            p.add_argument("--ground-classes", default="2", help="LAS classes used as ground, e.g. '2' or '2,20' (default 2)")
            p.add_argument("--pdal", default="pdal", help="PDAL executable")
            p.add_argument("--crs", default=None, help="CRS (WKT or EPSG:xxxxx) if the LAZ has none")
            p.add_argument("--profile", default=None, choices=list(PROFILES),
                           help="preprocessing profile (default: the profile the chosen model was trained with)")

    p = sub.add_parser("run", help="LAZ -> normalized -> model outputs"); add_common(p)
    p.add_argument("--laz", required=True)
    p.add_argument("--normalized", default=None, help="reuse an existing normalized raster instead of preprocessing")

    p = sub.add_parser("batch", help="run on all .laz/.las in a folder"); add_common(p)
    p.add_argument("--laz-dir", required=True)
    p.add_argument("--pattern", default="*.la[sz]")

    p = sub.add_parser("infer", help="normalized raster -> model outputs"); add_common(p, laz=False)
    p.add_argument("--normalized", required=True)

    p = sub.add_parser("preprocess", help="LAZ -> normalized raster only")
    p.add_argument("--laz", required=True); p.add_argument("--out", required=True)
    p.add_argument("--ground-classes", default="2"); p.add_argument("--pdal", default="pdal"); p.add_argument("--crs", default=None)
    p.add_argument("--profile", default=PROFILE_2026, choices=list(PROFILES),
                   help="models2026 (default) for the 2026 models, thuringia for the model Thuringia")

    p = sub.add_parser("models", help="list registry models / download one")
    p.add_argument("--models-dir", default=None); p.add_argument("--download", default=None, help="registry name to download")
    p.add_argument("--all", action="store_true", help="list non-bundled entries too")

    a = ap.parse_args(argv)
    t0 = time.time()
    if a.cmd == "models":
        reg = load_registry()
        for s in (reg if a.all else bundled_models(reg)):
            have = a.models_dir and os.path.isfile(os.path.join(a.models_dir, s.path or ""))
            print(f"{s.name:24s} {s.size_mb:7.1f} MB  outputs={','.join(s.outputs):55s} {'[local]' if have else ''}  {s.landing or s.url}")
        if a.download:
            s = next((x for x in reg if x.name.lower() == a.download.lower()), None)
            if not s: sys.exit(f"unknown model {a.download}")
            download(s, a.models_dir or os.getcwd())
        return
    if a.cmd == "preprocess":
        preprocess(a.laz, a.out, _pre_cfg(a), crs_wkt=a.crs)
    elif a.cmd == "infer":
        spec = resolve_model(a.model, a.models_dir)
        if a.batch_size: spec.inference.batch_size = a.batch_size
        os.makedirs(a.out_dir, exist_ok=True)
        paths = default_output_paths(a.normalized, a.out_dir, spec.name)
        run_inference_on_raster(a.normalized, spec, paths["area"], paths["centerline"] if spec.centerline_index is not None else None)
    elif a.cmd == "run":
        run_all(a.laz, a.model, a.out_dir, _pre_cfg(a, a.model), a.models_dir, a.normalized, a.crs)
    elif a.cmd == "batch":
        files = sorted(glob.glob(os.path.join(a.laz_dir, a.pattern)))
        if not files: sys.exit(f"no files matching {a.pattern} in {a.laz_dir}")
        for i, f in enumerate(files, 1):
            print(f"\n[{i}/{len(files)}] {os.path.basename(f)}")
            try:
                run_all(f, a.model, a.out_dir, _pre_cfg(a, a.model), a.models_dir, None, a.crs)
            except Exception as e:
                print(f"  ERROR: {e}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
