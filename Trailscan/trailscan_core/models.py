# -----------------------------------------------------------
# TrailScan core - model registry, metadata and download
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen et al.)
# Licensed under the terms of GNU GPL 2 (see LICENSE)
# -----------------------------------------------------------
"""Resolve a model name or file path to a ModelSpec, and fetch model files.

Resolution order for a given file:
  1. metadata embedded in the ONNX file (written by tools/export_onnx.py) -> self-describing model
  2. entry in the registry (models.json next to this file, or a user registry) matched by name / sha256 / file name.
     The models published on GRO.data (https://doi.org/10.25625/S7X6QI) carry no embedded metadata and are
     recognised this way.
  3. default Thuringia-style spec (single band, 224/112, pyramid, TTA) with a warning

Download: a registry entry either has a direct `url`, or a dataset `doi` on a Dataverse `server`; in the second
case the file is looked up by name through the Dataverse API (download_url). Downloads use urllib only (no QGIS,
no requests); the plugin replaces the transport by the QGIS network stack but keeps the sha256 check.
"""
import os, json, hashlib, shutil, tempfile, urllib.request, urllib.parse
from typing import Dict, List, Optional, Callable

from .config import ModelSpec, InferenceConfig, default_spec_for

REGISTRY_FILE = os.path.join(os.path.dirname(__file__), "models.json")
DEFAULT_SERVER = "https://data.goettingen-research-online.de"   # GRO.data (Dataverse)
USER_AGENT = "TrailScan-QGIS-Plugin"
_META_KEYS = ("variant", "name", "outputs", "num_classes", "description", "tile", "stride", "blend", "blend_margin",
              "tta", "nodata_in", "nodata_out", "median_filter", "band_indices")


def _checksum(value: str) -> str:
    """Checksum of a registry entry as plain hex. The registry writes it as 'sha256:<hex>'."""
    value = str(value or "").strip()
    return value.split(":", 1)[1].strip() if value.lower().startswith("sha256:") else value


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------- registry
def load_registry(path: str = REGISTRY_FILE) -> List[ModelSpec]:
    """Models in the order of the registry file (the first bundled entry is the default model of the dialogs)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    server = data.get("dataverse", DEFAULT_SERVER)
    specs = []
    for m in data.get("models", []):
        inf = InferenceConfig.from_dict(m.get("inference", {}))
        specs.append(ModelSpec(name=m["name"], variant=m.get("variant", ""), description=m.get("description", ""),
                               outputs=list(m.get("outputs", ["trailmap"])), num_classes=int(m.get("num_classes", 1)),
                               inference=inf, bundled=bool(m.get("bundled", False)), url=m.get("url", ""),
                               landing=m.get("landing", ""), doi=m.get("doi", ""), file_doi=m.get("file_doi", ""), citation=m.get("citation", ""),
                               sha256=_checksum(m.get("sha256", "")), size_mb=float(m.get("size_mb", 0)), size_bytes=int(m.get("size_bytes", 0) or 0),
                               path=m.get("file", ""),
                               thresholds=m.get("thresholds", ""), preprocessing=m.get("preprocessing", ""),
                               server=m.get("server", server), source="registry"))
    return specs


def bundled_models(registry: Optional[List[ModelSpec]] = None) -> List[ModelSpec]:
    return [s for s in (registry or load_registry()) if s.bundled]


def find_in_registry(key: str, registry: Optional[List[ModelSpec]] = None) -> Optional[ModelSpec]:
    """key = model name (case-insensitive), file name, or sha256."""
    key_l = key.lower()
    for s in (registry or load_registry()):
        if key_l in (s.name.lower(), os.path.basename(s.path or "").lower(), s.sha256.lower(), s.variant.lower()):
            return s
    return None


# --------------------------------------------------------------------- ONNX metadata
def read_onnx_metadata(path: str) -> Dict[str, str]:
    """Read metadata_props without loading weights (onnxruntime is a plugin dependency anyway)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta()
    d = dict(meta.custom_metadata_map or {})
    inp = sess.get_inputs()[0]
    d["_input_shape"] = json.dumps([x if isinstance(x, int) else None for x in inp.shape])
    d["_input_name"] = inp.name
    return d


def spec_from_onnx_metadata(path: str, meta: Dict[str, str]) -> Optional[ModelSpec]:
    if "variant" not in meta or "outputs" not in meta:
        return None
    def j(k, default=None):
        v = meta.get(k)
        if v is None: return default
        try: return json.loads(v)
        except Exception: return v
    inf = InferenceConfig(tile=int(j("tile", 256)), stride=int(j("stride", 128)), blend=str(meta.get("blend", "linear_margin")),
                          blend_margin=int(j("blend_margin", 64)), tta=bool(j("tta", False)), batch_size=4,
                          band_indices=tuple(j("band_indices", [0, 1, 2, 3])), nodata_in=float(j("nodata_in", 0.0)),
                          nodata_out=float(j("nodata_out", -1.0)), nodata_mode="any_band", median_filter=int(j("median_filter", 0)))
    return ModelSpec(name=meta.get("name", os.path.splitext(os.path.basename(path))[0]), path=path, variant=meta.get("variant", ""),
                     description=meta.get("description", ""), outputs=list(j("outputs")), num_classes=int(j("num_classes", 2)),
                     inference=inf, source="onnx-metadata")


# --------------------------------------------------------------------- resolve
def resolve_model(name_or_path: str, models_dir: Optional[str] = None, registry_path: str = REGISTRY_FILE,
                  log: Callable[[str], None] = print) -> ModelSpec:
    """Return a ModelSpec with a valid local `path`.

    name_or_path: registry name ("Trail-Classes", "All-Trails-Net", "Thuringia", ...) or path to an .onnx file.
    models_dir:   where downloaded registry models live (file name from the registry).
    """
    registry = load_registry(registry_path) if os.path.isfile(registry_path) else []
    path = None
    spec = None
    if os.path.isfile(name_or_path):
        path = os.path.abspath(name_or_path)
    else:
        spec = find_in_registry(name_or_path, registry)
        if spec is None:
            raise FileNotFoundError(f"Model '{name_or_path}' is neither a file nor a registry entry "
                                    f"({', '.join(s.name for s in registry)})")
        cand = os.path.join(models_dir or os.path.dirname(registry_path), spec.path or "")
        if not os.path.isfile(cand):
            raise FileNotFoundError(f"Model file for '{spec.name}' not found: {cand}. Download it first "
                                    f"(url: {spec.url or spec.landing or 'n/a'}).")
        path = cand
    # 1) embedded metadata
    meta = read_onnx_metadata(path)
    s = spec_from_onnx_metadata(path, meta)
    if s is not None:
        if spec is not None:            # merge registry extras (doi, url, bundled)
            s.bundled, s.url, s.landing, s.doi, s.file_doi, s.citation, s.sha256 = spec.bundled, spec.url, spec.landing, spec.doi, spec.file_doi, spec.citation, spec.sha256
            s.thresholds, s.server, s.preprocessing = spec.thresholds, spec.server, spec.preprocessing
            s.size_mb, s.size_bytes = spec.size_mb, spec.size_bytes
        s.path = path
        return _apply_static_batch(s, meta)
    # 2) registry by name / sha / filename
    if spec is None:
        spec = find_in_registry(os.path.basename(path), registry) or find_in_registry(sha256_of(path), registry)
    if spec is not None:
        spec.path = path
        spec.source = "registry"
        return _apply_static_batch(spec, meta)
    # 3) default
    log(f"WARNING: no metadata/registry entry for {os.path.basename(path)} - using Thuringia-style defaults")
    return _apply_static_batch(default_spec_for(path), meta)


def _apply_static_batch(spec: ModelSpec, meta: Dict[str, str]) -> ModelSpec:
    """ONNX models exported with a static batch dimension (Thuringia) must run with batch_size 1."""
    try:
        shape = json.loads(meta.get("_input_shape", "[]"))
        if shape and isinstance(shape[0], int) and shape[0] > 0:
            spec.inference.batch_size = shape[0]
    except Exception:
        return spec                 # no usable input shape in the metadata: keep the setting of the registry
    return spec


# --------------------------------------------------------------------- download
def _http_url(url: str) -> str:
    """Downloads are restricted to http and https (no file:// or other schemes)."""
    if urllib.parse.urlsplit(str(url)).scheme.lower() not in ("http", "https"):
        raise ValueError(f"Unsupported URL, only http and https are allowed: {url}")
    return str(url)


def _fetch_json(url: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(_http_url(url), headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310 - scheme checked by _http_url()
        return json.loads(r.read().decode("utf-8"))


def dataset_api_url(server: str, doi: str) -> str:
    """Dataverse native API: metadata (incl. file list) of the latest published version of a dataset."""
    return f"{server.rstrip('/')}/api/datasets/:persistentId/?persistentId=doi:{urllib.parse.quote(doi, safe='/')}"


def file_url_from_dataset(dataset_json: dict, server: str, filename: str) -> str:
    """Find `filename` in the answer of dataset_api_url() and return its download URL."""
    data = dataset_json.get("data", dataset_json)
    files = (data.get("latestVersion") or data).get("files", [])
    want = filename.lower()
    for f in files:
        df = f.get("dataFile", {})
        names = {str(f.get("label", "")).lower(), str(df.get("filename", "")).lower()}
        if want in names and df.get("id") is not None:
            return f"{server.rstrip('/')}/api/access/datafile/{df['id']}"
    found = ", ".join(sorted(str(f.get("label", "")) for f in files)) or "no files"
    raise LookupError(f"File '{filename}' not found in the dataset ({found}).")


def download_url(spec: ModelSpec, fetch_json: Callable[[str], dict] = _fetch_json) -> str:
    """Direct URL of the model file: `spec.url` if given, else looked up by file name in the dataset `spec.doi`."""
    if spec.url:
        return spec.url
    if not spec.doi:
        raise ValueError(f"No download URL or dataset DOI known for model '{spec.name}'.")
    server = spec.server or DEFAULT_SERVER
    fname = os.path.basename(spec.path or (spec.name + ".onnx"))
    return file_url_from_dataset(fetch_json(dataset_api_url(server, spec.doi)), server, fname)


def manual_download_hint(spec: ModelSpec, models_dir: str) -> str:
    fname = os.path.basename(spec.path or (spec.name + ".onnx"))
    page = spec.landing or (("https://doi.org/" + spec.doi) if spec.doi else "") or spec.url or "the TrailScan dataset on GRO.data"
    return (f"Download '{fname}' manually from {page} and either save it in the models folder ({models_dir}) "
            f"or select it as custom model file.")


def verify_download(spec: ModelSpec, tmp_path: str) -> None:
    """Raise IOError (and remove the temporary file) if the sha256 of the registry does not match."""
    if spec.sha256 and sha256_of(tmp_path).lower() != spec.sha256.lower():
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise IOError(f"sha256 mismatch for {spec.name}: the download is incomplete or the file on the server "
                      f"differs from the one this plugin version expects.")


def download(spec: ModelSpec, models_dir: str, progress: Optional[Callable[[int, int], None]] = None,
             log: Callable[[str], None] = print, timeout: int = 60,
             cancelled: Optional[Callable[[], bool]] = None, url: Optional[str] = None) -> str:
    """Download the model into models_dir/<file>, verify sha256 if known. Returns the local path."""
    os.makedirs(models_dir, exist_ok=True)
    fname = spec.path or (spec.name + ".onnx")
    dest = os.path.join(models_dir, os.path.basename(fname))
    if os.path.isfile(dest) and (not spec.sha256 or sha256_of(dest).lower() == spec.sha256.lower()):
        log(f"{spec.name}: already present ({dest})")
        return dest
    url = url or download_url(spec)
    log(f"{spec.name}: downloading {url}")
    tmp = tempfile.NamedTemporaryFile(delete=False, dir=models_dir, suffix=".part").name
    req = urllib.request.Request(_http_url(url), headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:  # nosec B310 - scheme checked by _http_url()
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            for chunk in iter(lambda: r.read(1 << 20), b""):
                if cancelled and cancelled():
                    raise InterruptedError("Download cancelled.")
                f.write(chunk); done += len(chunk)
                if progress: progress(done, total)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    verify_download(spec, tmp)
    shutil.move(tmp, dest)
    log(f"{spec.name}: saved to {dest}")
    return dest
