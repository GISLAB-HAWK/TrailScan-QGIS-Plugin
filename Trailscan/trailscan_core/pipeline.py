# -----------------------------------------------------------
# TrailScan core - end-to-end pipeline and raster output
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen et al.)
# Licensed under the terms of GNU GPL 2 (see LICENSE)
# -----------------------------------------------------------
"""run_inference_on_raster(): normalized GeoTIFF -> output GeoTIFF(s)
run_all():                   LAZ -> normalized -> outputs

Output convention (shared by plugin and CLI):
  * `area_path`       : all non-centerline bands of the model (Thuringia: 1 band "trailmap"; All-Trails-Net: 1 band
                         "trail_prob"; Trail-Classes: 4 class-probability bands), float32,
                         band descriptions set, nodata = spec.inference.nodata_out
  * `centerline_path` : the centerline heatmap (only if the model has one), 1 band float32
Vectorisation is NOT part of TrailScan.
"""
import os
from typing import Callable, Dict, Optional
import numpy as np

from .config import ModelSpec, PreprocessConfig, PROFILES, PROFILE_2026, PROFILE_THURINGIA, PROFILE_SUFFIX, TAG_PROFILE
from .models import resolve_model
from .inference import run_inference
from .preprocess import preprocess, pointcloud_stem

Log = Callable[[str], None]


def read_raster(path: str):
    import rasterio
    with rasterio.open(path) as src:
        return src.read(), src.meta.copy(), src.descriptions


def raster_profile(path: str) -> str:
    """Preprocessing profile stored in a normalized raster ('' if the raster carries no TrailScan tag)."""
    import rasterio
    with rasterio.open(path) as src:
        return str(src.tags().get(TAG_PROFILE, ""))


def preprocessing_warning(normalized_path: str, spec: ModelSpec) -> Optional[str]:
    """Text of a warning if the raster was not made with the preprocessing profile the model was trained with."""
    need = spec.preprocessing
    if not need:
        return None
    have = raster_profile(normalized_path)
    if have == need:
        return None
    need_txt = PROFILES.get(need, need)
    if not have and need == PROFILE_THURINGIA:
        return None                      # untagged rasters come from TrailScan <= 0.2.0, which fits this model
    if not have:
        return (f"The input raster carries no TrailScan preprocessing tag. Model '{spec.name}' needs a raster made with "
                f"01 Preprocessing, option [{need_txt}]. Rasters from TrailScan 0.2.0 or older fit the model Thuringia only.")
    return (f"The input raster was preprocessed with the option [{PROFILES.get(have, have)}], but model '{spec.name}' "
            f"needs the option [{need_txt}]. The result will be degraded: run 01 Preprocessing again with that option "
            f"(the name of its output ends in _{PROFILE_SUFFIX.get(need, '')}).")


def write_raster(path: str, data: np.ndarray, meta: Dict, nodata: float, descriptions=None) -> str:
    import rasterio
    if data.ndim == 2:
        data = data[np.newaxis]
    m = meta.copy()
    m.update(count=data.shape[0], dtype="float32", driver="GTiff", nodata=nodata, compress="deflate", predictor=2)
    for k in ("blockxsize", "blockysize", "tiled", "interleave"):
        m.pop(k, None)
    with rasterio.open(path, "w", **m) as dst:
        dst.write(data.astype(np.float32))
        if descriptions:
            dst.descriptions = tuple(descriptions)
    return path


def run_inference_on_raster(normalized_path: str, model: str, area_path: str, centerline_path: Optional[str] = None,
                            models_dir: Optional[str] = None, log: Log = print,
                            progress: Optional[Callable[[int, int], None]] = None, warn: Optional[Log] = None) -> Dict:
    spec = resolve_model(model, models_dir=models_dir, log=log) if not isinstance(model, ModelSpec) else model
    log(f"Model: {spec.name} ({spec.source}; outputs: {', '.join(spec.outputs)})")
    msg = preprocessing_warning(normalized_path, spec)
    if msg:
        (warn or (lambda m: log("WARNING: " + m)))(msg)
    img, meta, _ = read_raster(normalized_path)
    if img.shape[0] < max(spec.inference.band_indices) + 1:
        raise ValueError(f"Normalized raster has {img.shape[0]} bands, model needs indices {list(spec.inference.band_indices)}")
    res = run_inference(spec, img, log=log, progress=progress)
    pred, names = res["prediction"], res["names"]
    nodata = spec.inference.nodata_out
    out = {"model": spec.to_dict()}
    area_idx = spec.area_indices
    out["area"] = write_raster(area_path, pred[area_idx], meta, nodata, [names[i] for i in area_idx])
    log(f"Output raster created: {area_path}")
    ci = spec.centerline_index
    if ci is not None and centerline_path:
        out["centerline"] = write_raster(centerline_path, pred[ci], meta, nodata, ["centerline"])
        log(f"Centerline raster created: {centerline_path}")
    elif ci is not None:
        log("Model provides a centerline band but no centerline_path was given - skipped.")
    return out


def raster_stem(path: str) -> str:
    """Name of the point cloud a file belongs to: 'tile.laz', 'tile.copc.laz', 'tile_26.tif', 'tile_normalized.tif' -> 'tile'."""
    stem = pointcloud_stem(path)
    if stem.lower().endswith((".tif", ".tiff")):
        stem = os.path.splitext(stem)[0]
    for suffix in ["_" + v for v in PROFILE_SUFFIX.values()] + ["_normalized", "_Normalized"]:
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    return stem


def default_output_paths(laz_or_tif: str, out_dir: str, model_name: str, profile: str = PROFILE_2026) -> Dict[str, str]:
    """File names of the command line: <name>_26.tif / _24.tif (normalized), <name>_<model>_areas.tif, ..._centerline.tif."""
    stem = raster_stem(laz_or_tif)
    tag = model_name.replace("TrailScan_", "").replace(" ", "_")
    return dict(normalized=os.path.join(out_dir, f"{stem}_{PROFILE_SUFFIX.get(profile, PROFILE_SUFFIX[PROFILE_2026])}.tif"),
                area=os.path.join(out_dir, f"{stem}_{tag}_areas.tif"),
                centerline=os.path.join(out_dir, f"{stem}_{tag}_centerline.tif"))


def run_all(laz_path: str, model: str, out_dir: str, pre_cfg: Optional[PreprocessConfig] = None, models_dir: Optional[str] = None,
            normalized_path: Optional[str] = None, crs_wkt: Optional[str] = None, log: Log = print,
            progress: Optional[Callable[[int, int], None]] = None) -> Dict:
    """LAZ -> normalized -> model outputs. If normalized_path exists it is reused (preprocessing skipped).
    Without pre_cfg the preprocessing profile of the model is used."""
    os.makedirs(out_dir, exist_ok=True)
    spec = resolve_model(model, models_dir=models_dir, log=log)
    if pre_cfg is None:
        pre_cfg = PreprocessConfig(profile=spec.preprocessing or PROFILE_2026)
    paths = default_output_paths(laz_path, out_dir, spec.name, pre_cfg.profile)
    if normalized_path and os.path.isfile(normalized_path):
        paths["normalized"] = normalized_path
        log(f"Using existing normalized raster: {normalized_path}")
    else:
        preprocess(laz_path, paths["normalized"], pre_cfg, crs_wkt=crs_wkt, log=log, progress=progress)
    res = run_inference_on_raster(paths["normalized"], spec, paths["area"],
                                  paths["centerline"] if spec.centerline_index is not None else None,
                                  models_dir=models_dir, log=log, progress=progress)
    res["normalized"] = paths["normalized"]
    return res
