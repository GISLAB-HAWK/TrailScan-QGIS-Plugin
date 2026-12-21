# -----------------------------------------------------------
# TrailScan core - preprocessing (LAZ -> normalized 4-band raster)
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen et al.)
# Licensed under the terms of GNU GPL 2 (see LICENSE)
# -----------------------------------------------------------
"""LAZ/LAS -> normalized GeoTIFF with bands DTM, CHM, MRM, VDI (values 0-1, nodata 0).

Four PDAL pipelines (DTM idw / CHM max / low & high vegetation count), MRM = DTM - median(DTM, 10),
VDI = low / high clipped to 0-1, then normalisation per band. Two profiles (PreprocessConfig.profile):

  "models2026"  - identical to the preprocessing of the training data of the 2026 models
                  (260212_trailscan_preprocessing.py): CHM gap filling 5 px; MRM clipped symmetrically at
                  +-max(|P1|, |P99|) and scaled linearly so that 0 m = 0.5; DTM scaled min-max;
                  CHM and VDI scaled between their 1st and 99th percentiles.
  "thuringia"   - identical to TrailScan plugin 0.2.0 (model "Thuringia"): CHM gap filling 3 px; MRM clipped
                  at +-1 m; all four bands scaled between their 1st and 99th percentiles.

The profile is written into the GeoTIFF (tag TRAILSCAN_PREPROCESSING) so that the inference can warn if a
model is applied to a raster made with the other profile.

Common grid (issue #38): writers.gdal places a raster on the extent of the points that reach it, so the four
pipelines would produce rasters of different size and origin whenever ground points and other points do not
cover exactly the same area (typical for clipped point clouds). The DTM is therefore written first and defines
the grid; CHM and the two vegetation counts are written on exactly this grid (writers.gdal options origin_x,
origin_y, width, height). As a safeguard, every raster is placed on the DTM grid by its georeferencing before
the bands are combined. DTM and MRM are unchanged by this; the output georeferencing was the DTM's before, too.

Selectable ground classes: PDAL's filters.hag_nn hard-codes class 2 as ground, so for
ground_classes != (2,) a filters.assignment stage remaps the chosen classes to 2 before hag_nn and
the DTM pipeline selects all chosen classes. With the default (2,) the pipelines are those of the profile.
"""
import os, json, subprocess, tempfile, shutil
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from .config import PreprocessConfig, BAND_NAMES, PROFILE_2026, PROFILE_THURINGIA, PROFILES, PROFILE_SUFFIX, TAG_PROFILE

Log = Callable[[str], None]


# --------------------------------------------------------------------- file names
def pointcloud_stem(path: str) -> str:
    """File name of a point cloud without folder and extension ('tile.laz', 'tile.copc.laz' -> 'tile')."""
    stem = os.path.basename(path)
    for ext in (".laz", ".las", ".copc"):
        if stem.lower().endswith(ext):
            stem = stem[:-len(ext)]
    return stem


def normalized_name(laz_path: str, profile: str) -> str:
    """Default file name of the normalized raster: '<point cloud name>_26.tif' (2026 models) or '_24.tif' (Thuringia)."""
    return f"{pointcloud_stem(laz_path)}_{PROFILE_SUFFIX[profile]}.tif"


def inspect_pointcloud(laz_path: str, cfg: PreprocessConfig, log: Log = print) -> Dict:
    """Header-based checks (no full point load): density, classes, CRS. Returns info dict, raises ValueError on errors."""
    import laspy
    errors, warnings = [], []
    with laspy.open(laz_path) as f:
        h = f.header
        n = h.point_count
        x_min, x_max, y_min, y_max = h.mins[0], h.maxs[0], h.mins[1], h.maxs[1]
        area = (x_max - x_min) * (y_max - y_min)
        density = n / area if area > 0 else 0.0
        try:
            crs = h.parse_crs()
        except Exception:
            crs = None
        # classification: read only that dimension, in chunks
        classes = set()
        for pts in f.chunk_iterator(2_000_000):
            classes.update(np.unique(np.asarray(pts.classification)).tolist())
    classes = sorted(int(c) for c in classes)
    log(f"Point density: {density:.2f} pts/m² | classes: {classes} | CRS: {crs.to_string() if crs else 'none'}")
    if density < cfg.min_density:
        errors.append(f"Point density too low (<{cfg.min_density:g} pts/m²). Please use a higher resolution dataset.")
    elif density > cfg.max_density_warn:
        warnings.append(f"High point density (>{cfg.max_density_warn:g} pts/m²): processing may be slow; consider thinning.")
    ground = [int(c) for c in cfg.ground_classes]
    if not any(c in classes for c in ground):
        errors.append(f"No ground points found (none of the ground classes {ground} present; detected {classes}).")
    if not any(c not in ground for c in classes):
        errors.append("Point cloud contains only ground points; above-ground points in other classes are required.")
    for w in warnings:
        log("WARNING: " + w)
    if errors:
        raise ValueError("\n".join(errors))
    return dict(density=density, classes=classes, crs_wkt=(crs.to_wkt() if crs else None),
                bounds=(float(x_min), float(y_min), float(x_max), float(y_max)), points=int(n))


def crs_from_sidecar(laz_path: str, log: Log = print) -> Optional[str]:
    """Thuringian open-data tiles ship a <name>.meta text file with 'EPSG-Code Lage: 25832' (no CRS VLR in the LAZ)."""
    import re
    stem = os.path.splitext(laz_path)[0]
    for cand in (stem + ".meta", stem + ".txt", laz_path + ".meta"):
        if os.path.isfile(cand):
            try:
                txt = open(cand, "r", encoding="latin-1").read()
            except OSError:
                continue
            m = re.search(r"EPSG[^\n:]*Lage\s*:\s*(\d{4,5})", txt) or re.search(r"EPSG\s*:?\s*(\d{4,5})", txt)
            if m:
                log(f"CRS taken from sidecar {os.path.basename(cand)}: EPSG:{m.group(1)}")
                return f"EPSG:{m.group(1)}"
    return None


def find_pdal(executable: str = "pdal") -> str:
    """Return a runnable PDAL executable: the given one if it is on PATH / an existing file, otherwise
    well-known locations (QGIS / OSGeo4W on Windows, conda, /usr/bin). Raises RuntimeError if none works."""
    import sys
    cands = []
    if os.path.isfile(executable):
        cands.append(executable)
    else:
        w = shutil.which(executable)
        if w:
            cands.append(w)
    exe = "pdal.exe" if os.name == "nt" else "pdal"
    roots = [os.environ.get("OSGEO4W_ROOT"), os.environ.get("QGIS_PREFIX_PATH"), os.environ.get("CONDA_PREFIX"), sys.prefix]
    for r in roots:
        if r:
            cands += [os.path.join(r, "bin", exe), os.path.join(r, "Library", "bin", exe), os.path.join(r, "..", "bin", exe)]
    if os.name == "nt":
        cands += [r"C:\OSGeo4W\bin\pdal.exe", r"C:\OSGeo4W64\bin\pdal.exe"]
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        if os.path.isdir(pf):
            cands += [os.path.join(pf, d, "bin", "pdal.exe") for d in os.listdir(pf) if d.lower().startswith("qgis")]
    else:
        cands += ["/usr/bin/pdal", "/usr/local/bin/pdal", "/opt/homebrew/bin/pdal", "/Applications/QGIS.app/Contents/MacOS/bin/pdal"]
    seen = set()
    for c in cands:
        c = os.path.normpath(c)
        if c in seen or not os.path.isfile(c):
            continue
        seen.add(c)
        try:
            check_pdal(c)
            return c
        except RuntimeError:
            continue
    raise RuntimeError(f"PDAL not installed or not found in PATH ({executable}). Install PDAL (e.g. with QGIS/OSGeo4W or conda) "
                       f"or pass the path to the executable (PreprocessConfig.pdal_executable / --pdal).")


def check_pdal(executable: str = "pdal") -> str:
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        out = subprocess.run([executable, "--version"], check=True, capture_output=True, text=True, **kw)  # nosec B603 - PDAL of this computer, argument list, no shell
    except (subprocess.CalledProcessError, FileNotFoundError, OSError) as e:
        raise RuntimeError(f"PDAL not installed or not found in PATH ({executable}).") from e
    return out.stdout.strip()


# --------------------------------------------------------------------- pipelines
def _writer(filename: str, cfg: PreprocessConfig, output_type: str, power: float, window: int, dimension: str,
            grid: Optional[Dict] = None) -> dict:
    """writers.gdal stage. Without `grid` the raster covers the extent of the points that reach the writer;
    with `grid` (see grid_of()) it is written on that fixed grid and points outside are ignored."""
    writer = {"type": "writers.gdal", "filename": filename, "resolution": cfg.resolution, "output_type": output_type,
              "power": power, "window_size": window, "data_type": "float32", "nodata": cfg.nodata, "dimension": dimension}
    if grid:
        writer.update(origin_x=grid["origin_x"], origin_y=grid["origin_y"], width=grid["width"], height=grid["height"])
    return writer


def grid_of(transform, shape) -> Dict:
    """Grid of a north-up raster in the terms of writers.gdal: lower left corner and number of cells."""
    rows, cols = int(shape[0]), int(shape[1])
    return dict(origin_x=float(transform.c), origin_y=float(transform.f + transform.e * rows), width=cols, height=rows)


def place_on_grid(arr: np.ndarray, transform, ref_transform, ref_shape, fill: float = 0.0) -> Tuple[np.ndarray, Tuple[int, int], float]:
    """Put `arr` (georeferenced by `transform`) on the reference grid, shifted by whole pixels.
    Returns (array of ref_shape, (row offset, column offset), largest remaining sub-pixel offset in pixels).
    If the raster is already on the reference grid, the array is returned unchanged."""
    res_x, res_y = float(ref_transform.a), float(-ref_transform.e)
    fc = (transform.c - ref_transform.c) / res_x          # columns by which the raster starts right of the reference
    fr = (ref_transform.f - transform.f) / res_y          # rows by which the raster starts below the top of the reference
    dc, dr = int(round(fc)), int(round(fr))
    rest = max(abs(fc - dc), abs(fr - dr))
    ref_shape = (int(ref_shape[0]), int(ref_shape[1]))
    if (dr, dc) == (0, 0) and tuple(arr.shape) == ref_shape:
        return arr, (0, 0), rest
    out = np.full(ref_shape, fill, dtype=arr.dtype)
    r0, c0, sr, sc = max(dr, 0), max(dc, 0), max(-dr, 0), max(-dc, 0)
    h, w = min(arr.shape[0] - sr, ref_shape[0] - r0), min(arr.shape[1] - sc, ref_shape[1] - c0)
    if h > 0 and w > 0:
        out[r0:r0 + h, c0:c0 + w] = arr[sr:sr + h, sc:sc + w]
    return out, (dr, dc), rest


def _ground_remap(cfg: PreprocessConfig) -> List[dict]:
    """Remap all chosen ground classes to 2 so that filters.hag_nn sees them as ground."""
    if not cfg.needs_ground_remap:
        return []
    assignments = [f"Classification[{int(c)}:{int(c)}]=2" for c in cfg.ground_classes if int(c) != 2]
    return [{"type": "filters.assignment", "assignment": assignments}]


def build_pipeline(kind: str, laz_path: str, out_tif: str, cfg: PreprocessConfig, grid: Optional[Dict] = None) -> List[dict]:
    """kind in ('dtm', 'chm', 'low', 'high'). Mirrors dtm/chm/low/high_vegetation_pipeline.json of plugin 0.2.0;
    the CHM gap-filling window depends on the profile (cfg.chm_window_px).
    `grid` (from grid_of() of the DTM raster) fixes the raster grid of the CHM and of the two vegetation counts."""
    reader = {"type": "readers.las", "filename": laz_path}
    if kind == "dtm":
        return [reader,
                {"type": "filters.outlier", "method": "statistical", "mean_k": cfg.outlier_mean_k, "multiplier": cfg.outlier_multiplier},
                {"type": "filters.expression", "expression": cfg.ground_expression},
                _writer(out_tif, cfg, "idw", cfg.dtm_power, cfg.dtm_window, "Z")]
    if kind == "chm":
        return [reader, *_ground_remap(cfg), {"type": "filters.hag_nn"},
                _writer(out_tif, cfg, "max", 1, cfg.chm_window_px, "HeightAboveGround", grid)]
    if kind == "low":
        return [reader, *_ground_remap(cfg), {"type": "filters.hag_nn"},
                {"type": "filters.expression", "expression": f"HeightAboveGround < {cfg.low_veg_max_height:g}"},
                _writer(out_tif, cfg, "count", 1, cfg.veg_window, "HeightAboveGround", grid)]
    if kind == "high":
        return [reader, *_ground_remap(cfg), {"type": "filters.hag_nn"},
                {"type": "filters.expression", "expression": f"HeightAboveGround <= {cfg.high_veg_max_height:g}"},
                _writer(out_tif, cfg, "count", 1, cfg.veg_window, "HeightAboveGround", grid)]
    raise ValueError(kind)


def run_pdal(pipeline: List[dict], cfg: PreprocessConfig, workdir: str, name: str, log: Log = print) -> None:
    pfile = os.path.join(workdir, f"{name}_pipeline.json")
    with open(pfile, "w", encoding="utf-8") as f:
        json.dump(pipeline, f, indent=2)
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    res = subprocess.run([cfg.pdal_executable, "pipeline", pfile], capture_output=True, text=True, **kw)  # nosec B603 - PDAL of this computer, argument list, no shell
    if res.returncode != 0:
        raise RuntimeError(f"PDAL pipeline '{name}' failed (exit {res.returncode}):\n{res.stderr[-2000:]}")
    if res.stderr.strip():
        log(f"PDAL {name}: {res.stderr.strip()[-500:]}")


# --------------------------------------------------------------------- raster maths, profile "thuringia" (verbatim from plugin 0.2.0)
def mrm_unclipped(dtm: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """MRM in metres before any clipping: DTM - median_filter(DTM)."""
    from scipy.ndimage import median_filter
    return dtm - median_filter(dtm, size=cfg.mrm_median_size)


def compute_mrm(dtm: np.ndarray, cfg: PreprocessConfig, raw: Optional[np.ndarray] = None) -> np.ndarray:
    raw = mrm_unclipped(dtm, cfg) if raw is None else raw
    return np.clip(raw, -cfg.mrm_clip, cfg.mrm_clip)


def compute_vdi(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Used by both profiles (identical in plugin 0.2.0 and in the training preprocessing)."""
    rows, cols = min(low.shape[0], high.shape[0]), min(low.shape[1], high.shape[1])
    low, high = low[:rows, :cols], high[:rows, :cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        vdi = np.divide(low.astype(np.float32), high.astype(np.float32),
                        out=np.zeros((rows, cols), dtype=np.float32), where=high != 0)
    vdi = np.where(vdi == 0, 0.1, vdi)
    return np.clip(vdi, 0, 1)


def normalize_percentile(data: np.ndarray, low: float = 1, high: float = 99, nodata_value: float = 0) -> np.ndarray:
    """data: (H, W, C). Per-band 1-99 percentile stretch to 0-1 over valid pixels; nodata kept."""
    datamask = data != nodata_value
    pmin = np.array([np.percentile(data[:, :, i][datamask[:, :, i]], q=low) for i in range(data.shape[-1])])
    pmax = np.array([np.percentile(data[:, :, i][datamask[:, :, i]], q=high) for i in range(data.shape[-1])])
    normalized = np.clip((data - pmin) / (pmax - pmin + 1E-10), 0, 1)
    normalized[~datamask] = nodata_value
    return normalized


def normalized_bands_thuringia(dtm: np.ndarray, chm: np.ndarray, low: np.ndarray, high: np.ndarray,
                               cfg: PreprocessConfig, nodata: float, log: Log = print) -> List[np.ndarray]:
    """DTM, CHM and the two vegetation counts -> four normalized bands, exactly as in plugin 0.2.0."""
    rows, cols = min(dtm.shape[0], chm.shape[0]), min(dtm.shape[1], chm.shape[1])
    dtm, chm = dtm[:rows, :cols], chm[:rows, :cols]
    raw = mrm_unclipped(dtm, cfg)
    mrm = compute_mrm(dtm, cfg, raw)[:rows, :cols]
    vdi = compute_vdi(low, high)
    # align all four (plugin 0.2.0 relies on equal shapes; guard against 1-px differences)
    rows = min(rows, vdi.shape[0]); cols = min(cols, vdi.shape[1])
    dtm, chm, mrm, vdi = dtm[:rows, :cols], chm[:rows, :cols], mrm[:rows, :cols], vdi[:rows, :cols]
    combined = np.stack([dtm, chm, mrm, vdi], axis=2)
    normalized = normalize_percentile(combined, cfg.norm_low, cfg.norm_high, nodata_value=nodata)
    return [normalized[:, :, i].astype(np.float32) for i in range(4)]


# --------------------------------------------------------------------- raster maths, profile "models2026"
# Verbatim port of 260212_trailscan_preprocessing.py, the script that produced the training rasters of the
# 2026 models. Do not "improve" these functions: the models expect exactly this scaling.
def compute_mrm_symmetric(dtm: np.ndarray, cfg: PreprocessConfig, nodata: float, log: Log = print,
                          raw: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float, float]:
    """MRM = DTM - median(DTM), clipped at +-max(|P1|, |P99|) of the valid pixels. Returns (mrm, clip_lo, clip_hi)."""
    mrm_raw = mrm_unclipped(dtm, cfg) if raw is None else raw
    valid = dtm != nodata
    clip_lo, clip_hi = -cfg.mrm_clip, cfg.mrm_clip           # fallback
    if valid.sum() > 0:
        raw_vals = mrm_raw[valid]
        p_low_val = np.percentile(raw_vals, 100 - cfg.mrm_symmetric_percentile)
        p_high_val = np.percentile(raw_vals, cfg.mrm_symmetric_percentile)
        clip_bound = max(abs(p_low_val), abs(p_high_val))
        clip_lo, clip_hi = -clip_bound, +clip_bound
        log(f"MRM: symmetric clip at +-{clip_bound:.3f} m (P{cfg.mrm_symmetric_percentile:g}); 0 m is scaled to 0.5")
    mrm = np.clip(mrm_raw, clip_lo, clip_hi)
    return mrm.astype(np.float32), clip_lo, clip_hi


def normalize_band_percentile(band: np.ndarray, low: float, high: float, nodata: float = 0.0) -> np.ndarray:
    """Single-band percentile normalisation to [0, 1]; nodata kept."""
    mask = band != nodata
    if mask.sum() == 0:
        return band
    pmin = np.percentile(band[mask], low)
    pmax = np.percentile(band[mask], high)
    norm = np.clip((band - pmin) / (pmax - pmin + 1e-10), 0, 1).astype(np.float32)
    norm[~mask] = nodata
    return norm


def normalize_mrm_symmetric(mrm: np.ndarray, clip_lo: float, clip_hi: float, nodata: float = 0.0) -> np.ndarray:
    """Maps [clip_lo, clip_hi] -> [0, 1], so 0 m -> 0.5. Pixels with MRM == nodata (0) stay nodata, as in training."""
    mask = mrm != nodata
    if mask.sum() == 0:
        return mrm
    span = clip_hi - clip_lo
    norm = np.clip((mrm - clip_lo) / (span + 1e-10), 0, 1).astype(np.float32)
    norm[~mask] = nodata
    return norm


def normalized_bands_models2026(dtm: np.ndarray, chm: np.ndarray, low: np.ndarray, high: np.ndarray,
                                cfg: PreprocessConfig, nodata: float, log: Log = print) -> List[np.ndarray]:
    """DTM, CHM and the two vegetation counts -> four normalized bands, exactly as in the training preprocessing."""
    rows = min(dtm.shape[0], chm.shape[0], low.shape[0], high.shape[0])
    cols = min(dtm.shape[1], chm.shape[1], low.shape[1], high.shape[1])
    dtm, chm, low, high = dtm[:rows, :cols], chm[:rows, :cols], low[:rows, :cols], high[:rows, :cols]
    raw = mrm_unclipped(dtm, cfg)
    mrm, clip_lo, clip_hi = compute_mrm_symmetric(dtm, cfg, nodata, log, raw)
    vdi = compute_vdi(low, high).astype(np.float32)
    return [normalize_band_percentile(dtm, cfg.dtm_norm_low, cfg.dtm_norm_high, nodata),
            normalize_band_percentile(chm, cfg.norm_low, cfg.norm_high, nodata),
            normalize_mrm_symmetric(mrm, clip_lo, clip_hi, nodata),
            normalize_band_percentile(vdi, cfg.norm_low, cfg.norm_high, nodata)]


def normalized_bands(dtm: np.ndarray, chm: np.ndarray, low: np.ndarray, high: np.ndarray,
                     cfg: PreprocessConfig, nodata: float, log: Log = print) -> List[np.ndarray]:
    """Dispatch on cfg.profile. All inputs are the rasters written by the four PDAL pipelines."""
    if cfg.profile == PROFILE_THURINGIA:
        return normalized_bands_thuringia(dtm, chm, low, high, cfg, nodata, log)
    return normalized_bands_models2026(dtm, chm, low, high, cfg, nodata, log)


def write_multiband(path: str, arrays: List[np.ndarray], transform, crs, nodata: float, descriptions=BAND_NAMES,
                    tags: Optional[Dict[str, str]] = None) -> None:
    import rasterio
    h, w = arrays[0].shape
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=len(arrays), dtype=arrays[0].dtype,
                       crs=crs, transform=transform, nodata=nodata, compress="deflate", predictor=2) as dst:
        for i, a in enumerate(arrays, start=1):
            dst.write(a, i)
        dst.descriptions = tuple(descriptions)
        if tags:
            dst.update_tags(**tags)


# --------------------------------------------------------------------- orchestration
def preprocess(laz_path: str, out_normalized: str, cfg: Optional[PreprocessConfig] = None, crs_wkt: Optional[str] = None,
               log: Log = print, progress: Optional[Callable[[int, int], None]] = None, workdir: Optional[str] = None) -> Dict:
    """Full preprocessing. Returns dict with 'normalized' path and raster meta. The PDAL steps mirror plugin 0.2.0,
    the raster maths depend on cfg.profile (see module docstring)."""
    import rasterio
    from rasterio.crs import CRS
    cfg = cfg or PreprocessConfig()
    log(f"Preprocessing profile: {cfg.profile} - {PROFILES[cfg.profile]}")
    info = inspect_pointcloud(laz_path, cfg, log)
    crs_wkt = crs_wkt or info["crs_wkt"] or crs_from_sidecar(laz_path, log)
    if not crs_wkt:
        raise ValueError("Missing CRS in point cloud. Please specify crs_wkt (e.g. 'EPSG:25832').")
    cfg.pdal_executable = find_pdal(cfg.pdal_executable)
    log(f"PDAL {check_pdal(cfg.pdal_executable)} ({cfg.pdal_executable})")
    own_tmp = workdir is None
    workdir = workdir or tempfile.mkdtemp(prefix="trailscan_")
    steps = 7; step = 0
    def tick():
        nonlocal step; step += 1
        if progress: progress(step, steps)
    try:
        paths = {k: os.path.join(workdir, f"{k.upper()}.tif") for k in ("dtm", "chm", "low", "high")}
        # the DTM defines the grid; the other three rasters are written on exactly this grid (issue #38)
        log("Running DTM pipeline ...")
        run_pdal(build_pipeline("dtm", laz_path, paths["dtm"], cfg), cfg, workdir, "dtm", log)
        tick()
        with rasterio.open(paths["dtm"]) as src:
            dtm = src.read(1); nodata = src.nodata if src.nodata is not None else cfg.nodata; transform = src.transform
        grid = grid_of(transform, dtm.shape)
        log(f"Common grid (from the DTM): {grid['width']} x {grid['height']} px, lower left corner "
            f"({grid['origin_x']:.3f}, {grid['origin_y']:.3f})")
        others = {}
        for kind in ("chm", "low", "high"):
            log(f"Running {kind.upper()} pipeline ...")
            run_pdal(build_pipeline(kind, laz_path, paths[kind], cfg, grid), cfg, workdir, kind, log)
            tick()
            with rasterio.open(paths[kind]) as src:
                arr, (d_row, d_col), rest = place_on_grid(src.read(1), src.transform, transform, dtm.shape, fill=nodata)
                if (d_row, d_col) != (0, 0) or src.shape != dtm.shape:
                    log(f"WARNING: {kind.upper()} raster was not written on the common grid ({src.width} x {src.height} px, "
                        f"offset {d_row} rows / {d_col} columns); it was aligned by its georeferencing.")
                elif rest > 0.01:
                    log(f"WARNING: {kind.upper()} raster is offset from the common grid by {rest:.2f} px.")
            others[kind] = arr
        chm, low, high = others["chm"], others["low"], others["high"]
        tick()
        log(f"Creating normalized multiband raster (profile '{cfg.profile}') ...")
        bands = normalized_bands(dtm, chm, low, high, cfg, nodata, log)
        rows, cols = bands[0].shape
        tick()
        crs = CRS.from_wkt(crs_wkt) if crs_wkt.strip().upper().startswith(("PROJCS", "GEOGCS", "PROJCRS", "GEOGCRS", "COMPD", "BOUNDCRS")) else CRS.from_user_input(crs_wkt)
        write_multiband(out_normalized, [b.astype(np.float32) for b in bands], transform, crs, nodata,
                        tags={TAG_PROFILE: cfg.profile})
        tick()
        meta = dict(height=rows, width=cols, transform=transform, crs=crs, nodata=nodata)
    finally:
        if own_tmp:
            shutil.rmtree(workdir, ignore_errors=True)
    return dict(normalized=out_normalized, meta=meta, info=info, profile=cfg.profile)
