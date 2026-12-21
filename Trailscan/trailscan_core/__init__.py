# -----------------------------------------------------------
# TrailScan core - shared processing code of the TrailScan QGIS plugin and CLI
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen et al.)
# Licensed under the terms of GNU GPL 2 (see LICENSE)
# -----------------------------------------------------------
"""trailscan_core: LAZ -> normalized raster -> ONNX inference. No QGIS dependency.

Public API:
    PreprocessConfig, InferenceConfig, ModelSpec        (config)
    load_registry, bundled_models, resolve_model, download   (models)
    preprocess                                          (preprocess)
    run_inference                                       (inference)
    run_all, run_inference_on_raster                    (pipeline)
"""
__version__ = "0.3.0"
from .config import (PreprocessConfig, InferenceConfig, ModelSpec, BAND_NAMES, PIXEL_SIZE,
                     PROFILES, PROFILE_2026, PROFILE_THURINGIA, PROFILE_SUFFIX, TAG_PROFILE)
from .models import load_registry, bundled_models, resolve_model, download, download_url, sha256_of
from .preprocess import preprocess, inspect_pointcloud, build_pipeline, find_pdal, crs_from_sidecar
from .inference import run_inference
from .pipeline import run_all, run_inference_on_raster, default_output_paths
