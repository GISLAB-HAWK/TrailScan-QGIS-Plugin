# -----------------------------------------------------------
# TrailScan core - configuration dataclasses
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen et al.)
# Licensed under the terms of GNU GPL 2 (see LICENSE)
# -----------------------------------------------------------
"""Plain-Python configuration objects shared by the QGIS plugin and the CLI.

No QGIS imports here: everything in trailscan_core must run in a bare Python
environment (PyCharm, conda, CI) exactly as it runs inside QGIS.
"""
from dataclasses import dataclass, field, asdict
from typing import Optional, Sequence, List, Dict, Any

PIXEL_SIZE = 0.25
BAND_NAMES = ("DTM", "CHM", "MRM", "VDI")

# Preprocessing profiles: a model must get a normalized raster made with the profile it was trained with.
PROFILE_2026 = "models2026"        # Trail-Classes, All-Trails-Net (and the other models of doi:10.25625/S7X6QI)
PROFILE_THURINGIA = "thuringia"    # model "Thuringia" = plugin 0.1 / 0.2
PROFILES = {                       # order = order of the dropdown in 01 Preprocessing (first entry = default there)
    PROFILE_THURINGIA: 'Model "Thuringia" (2024) for logging and skid trail detection',
    PROFILE_2026: 'Models "Trail-Classes", "All-Trails-Net" etc. (2026) for trail network detection',
}
PROFILE_SUFFIX = {PROFILE_2026: "26", PROFILE_THURINGIA: "24"}   # normalized raster: <point cloud name>_26.tif / _24.tif
TAG_PROFILE = "TRAILSCAN_PREPROCESSING"   # GeoTIFF tag written by the preprocessing, checked by the inference


@dataclass
class PreprocessConfig:
    """Parameters of the LAZ -> normalized 4-band raster step.

    profile "models2026" (default) reproduces the preprocessing of the training data of the 2026 models
    (260212_trailscan_preprocessing.py): CHM gap filling 5 px, MRM clipped symmetrically at
    +-max(|P1|, |P99|) and scaled so that 0 m = 0.5, DTM scaled min-max, CHM and VDI 1st-99th percentile.
    profile "thuringia" reproduces TrailScan plugin 0.2.0 (model "Thuringia") exactly: CHM gap filling 3 px,
    MRM clipped at +-1 m, all four bands 1st-99th percentile.
    """
    profile: str = PROFILE_2026
    ground_classes: Sequence[int] = (2,)      # LAS classes treated as ground (default 2; e.g. (2, 20) for Thuringia cycle 1)
    resolution: float = PIXEL_SIZE            # raster cell size [m]
    outlier_mean_k: int = 8                   # filters.outlier (statistical) before the DTM
    outlier_multiplier: float = 3.0
    dtm_power: float = 6.0                    # writers.gdal IDW
    dtm_window: int = 12
    chm_window: Optional[int] = None          # writers.gdal max; None = profile default (5 for models2026, 3 for thuringia)
    veg_window: int = 5                       # writers.gdal count
    low_veg_max_height: float = 0.8           # HeightAboveGround < 0.8  -> low vegetation
    high_veg_max_height: float = 12.0         # HeightAboveGround <= 12  -> "high" vegetation count
    mrm_median_size: int = 10                 # MRM = DTM - median_filter(DTM, size)
    mrm_clip: float = 1.0                     # thuringia: fixed clip [m]; models2026: fallback if no valid pixel
    mrm_symmetric_percentile: float = 99.0    # models2026: clip at +-max(|P(100-p)|, |P(p)|)
    norm_low: float = 1.0                     # percentile normalisation (thuringia: all bands; models2026: CHM, VDI)
    norm_high: float = 99.0
    dtm_norm_low: float = 0.0                 # models2026: DTM scaled min-max
    dtm_norm_high: float = 100.0
    nodata: float = 0.0
    min_density: float = 5.0                  # error below, warning above max
    max_density_warn: float = 30.0
    pdal_executable: str = "pdal"

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise ValueError(f"Unknown preprocessing profile '{self.profile}' (use one of {', '.join(PROFILES)})")

    @property
    def chm_window_px(self) -> int:
        if self.chm_window is not None:
            return int(self.chm_window)
        return 5 if self.profile == PROFILE_2026 else 3

    @property
    def ground_expression(self) -> str:
        return " || ".join(f"Classification == {int(c)}" for c in self.ground_classes)

    @property
    def needs_ground_remap(self) -> bool:
        """filters.hag_nn always uses class 2 as ground -> other ground classes must be remapped to 2 first."""
        return tuple(int(c) for c in self.ground_classes) != (2,)


@dataclass
class InferenceConfig:
    """How a model is applied to the normalized raster. Stored per model (registry / ONNX metadata)."""
    tile: int = 224
    stride: int = 112
    blend: str = "pyramid"            # "pyramid" (Thuringia, + TTA) | "linear_margin" (multitask models)
    blend_margin: int = 0             # px, only for linear_margin
    tta: bool = True                  # average over identity / rot90 / flip (Thuringia)
    batch_size: int = 1
    band_indices: Sequence[int] = (0, 1, 2, 3)
    nodata_in: float = 0.0
    nodata_out: float = 0.0
    nodata_mode: str = "none"         # "none" (Thuringia: whole raster predicted) | "any_band" (pixels with all bands == nodata_in masked)
    median_filter: int = 0            # 0 = off; 5 = 5x5 median on all output bands (operational smoothing)
    providers: Sequence[str] = ("CPUExecutionProvider",)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "InferenceConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class ModelSpec:
    """Everything the pipeline needs to know about one model file."""
    name: str
    path: Optional[str] = None
    variant: str = ""
    description: str = ""
    outputs: List[str] = field(default_factory=lambda: ["trailmap"])
    num_classes: int = 1
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    bundled: bool = False
    url: str = ""
    landing: str = ""
    doi: str = ""
    file_doi: str = ""
    citation: str = ""
    sha256: str = ""
    size_mb: float = 0.0
    size_bytes: int = 0               # exact file size if known (progress display of the download)
    thresholds: str = ""              # recommended probability thresholds (tau*), free text for the dialogs
    preprocessing: str = ""           # preprocessing profile the model was trained with ("models2026" | "thuringia")
    server: str = ""                  # Dataverse base URL used to look up the download link from `doi` + file name
    source: str = ""                  # "registry" | "onnx-metadata" | "default"

    @property
    def centerline_index(self) -> Optional[int]:
        return self.outputs.index("centerline") if "centerline" in self.outputs else None

    @property
    def area_indices(self) -> List[int]:
        return [i for i, n in enumerate(self.outputs) if n != "centerline"]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


# default spec used when a model file carries no metadata and is not in the registry:
# behaves like plugin 0.2.0 (single-band trailmap, 224/112, pyramid weights, TTA)
def default_spec_for(path: str) -> ModelSpec:
    import os
    return ModelSpec(name=os.path.splitext(os.path.basename(path))[0], path=path, variant="unknown",
                     description="Unknown model file - processed with Thuringia-style settings",
                     outputs=["trailmap"], num_classes=1, inference=InferenceConfig(), source="default")
