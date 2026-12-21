#-----------------------------------------------------------
# TrailScan QGIS plugin - where models live and how they are fetched inside QGIS
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen et al.)
# Licensed under the terms of GNU GPL 2
#-----------------------------------------------------------
"""Models are NOT shipped with the plugin (too large, about 110 MB each). '02 Inference' fetches the
selected model once into the user's QGIS profile folder (<profile>/TrailScan/models) and reuses it
afterwards. Any ONNX file can be used instead with 'Custom model file'.

The registry (trailscan_core/models.json) lists the models of the dialog (entries with "bundled": true):
Thuringia, Trail-Classes and All-Trails-Net. It also describes the other models published on
GRO.data (https://doi.org/10.25625/S7X6QI) and the model "Thuringia" (https://doi.org/10.25625/GEIP6T).
The download link of a model is looked up by file name in its dataset (Dataverse API), so the plugin
does not depend on file ids.
"""
import json
import os
from typing import List, Optional

from qgis.core import QgsApplication, QgsBlockingNetworkRequest, QgsProcessingFeedback
from qgis.PyQt.QtCore import QUrl
from qgis.PyQt.QtNetwork import QNetworkRequest

from .trailscan_core.config import ModelSpec
from .trailscan_core import models as core_models
from .trailscan_core.models import load_registry, bundled_models, sha256_of, USER_AGENT


def default_models_dir() -> str:
    return os.path.normpath(os.path.join(QgsApplication.qgisSettingsDirPath(), "TrailScan", "models"))


def registry_models() -> List[ModelSpec]:
    """Models offered in the dialog, in registry order (the first one is the default)."""
    return bundled_models(load_registry())


def model_names() -> List[str]:
    return [s.name for s in registry_models()]


def local_path(spec: ModelSpec, models_dir: Optional[str] = None) -> str:
    return os.path.join(models_dir or default_models_dir(), os.path.basename(spec.path or (spec.name + ".onnx")))


def is_available(spec: ModelSpec, models_dir: Optional[str] = None) -> bool:
    return os.path.isfile(local_path(spec, models_dir))


# --------------------------------------------------------------------- QGIS network (proxy settings, cancel)
CHUNK = 8 * 1024 * 1024      # the model file is fetched in pieces of 8 MB so that the progress is visible


def _request(url: str) -> QNetworkRequest:
    req = QNetworkRequest(QUrl(url))
    req.setHeader(QNetworkRequest.KnownHeaders.UserAgentHeader, USER_AGENT)
    req.setAttribute(QNetworkRequest.Attribute.RedirectPolicyAttribute, 1)  # NoLessSafeRedirectPolicy (Dataverse redirects)
    return req


def _blocking_get(url: str, feedback: QgsProcessingFeedback, byte_range=None, on_progress=None, refresh: bool = False):
    """GET with the QGIS network stack. Returns (content, total size from the Content-Range header or None).
    Raises RuntimeError with the QGIS error message on failure."""
    req = _request(url)
    if byte_range is not None:
        req.setRawHeader(b"Range", f"bytes={byte_range[0]}-{byte_range[1]}".encode("ascii"))
    blocking = QgsBlockingNetworkRequest()
    if on_progress is not None:
        try:
            blocking.downloadProgress.connect(on_progress)
        except Exception as e:      # only the progress within one piece is lost
            feedback.pushDebugInfo(f"Download progress signal is not available: {e}")
    err = blocking.get(req, refresh, feedback)
    no_error = getattr(QgsBlockingNetworkRequest, "ErrorCode", QgsBlockingNetworkRequest).NoError  # QGIS 3 / 4 enum scoping
    if err != no_error:
        raise RuntimeError(blocking.errorMessage() or "network request failed")
    reply = blocking.reply()
    data = bytes(reply.content())
    total = None
    try:        # "bytes 0-8388607/110389526"
        content_range = bytes(reply.rawHeader(b"Content-Range")).decode("ascii", "ignore")
        tail = content_range.rsplit("/", 1)[-1].strip()
        if "/" in content_range and tail.isdigit():
            total = int(tail)
    except Exception:
        total = None                # no usable Content-Range header
    return data, total


def _status(feedback: QgsProcessingFeedback, text: str) -> None:
    """Text above the progress bar; the Processing dialog also writes it to the log."""
    try:
        feedback.setProgressText(text)
    except Exception:
        feedback.pushInfo(text)


class _DownloadProgress:
    """Progress bar of the Processing dialog plus a status line every 10 %."""

    def __init__(self, feedback: QgsProcessingFeedback, spec: ModelSpec):
        self.feedback = feedback
        self.name = spec.name
        self.total = spec.size_bytes or int(spec.size_mb * 1e6) or 0
        self.step = -1

    def update(self, done: int, total: Optional[int] = None) -> None:
        if total and total > 0:
            self.total = total
        if self.total <= 0:
            return
        pct = max(0.0, min(100.0, 100.0 * done / self.total))
        self.feedback.setProgress(pct)
        step = int(pct // 10)
        if step > self.step:
            self.step = step
            _status(self.feedback, f"Download '{self.name}': {done / 1e6:.0f} of {self.total / 1e6:.0f} MB ({pct:.0f} %)")


def _download_url(spec: ModelSpec, feedback: QgsProcessingFeedback) -> str:
    """Direct URL of the model file; looked up in the dataset via the QGIS network stack, urllib as fallback."""
    def fetch_json(url: str) -> dict:
        return json.loads(_blocking_get(url, feedback, refresh=True)[0].decode("utf-8"))
    try:
        return core_models.download_url(spec, fetch_json=fetch_json)
    except LookupError:
        raise
    except Exception as e:
        if feedback.isCanceled():
            raise
        feedback.pushInfo(f"Dataset lookup with the QGIS network stack failed ({e}); retrying with urllib ...")
        return core_models.download_url(spec)


def _download_in_chunks(url: str, tmp: str, feedback: QgsProcessingFeedback, progress: _DownloadProgress,
                        expected: int = 0) -> None:
    """Fetch the file in pieces (HTTP Range). If the server ignores the Range header it sends the whole file
    in the first answer, which is handled as well (then without intermediate progress steps)."""
    done = 0
    total = expected or None
    with open(tmp, "wb") as f:
        while True:
            if feedback.isCanceled():
                raise RuntimeError("Download cancelled.")
            base = done
            data, range_total = _blocking_get(url, feedback, byte_range=(done, done + CHUNK - 1), refresh=True,
                                              on_progress=lambda received, _t, base=base: progress.update(base + received))
            if not data:
                break
            f.write(data)
            done += len(data)
            if range_total:
                total = range_total
            progress.update(done, total)
            if len(data) != CHUNK or (total and done >= total):
                break               # last piece, or the whole file came at once


def download_model(spec: ModelSpec, models_dir: str, feedback: QgsProcessingFeedback) -> str:
    """Download the model file to models_dir (QGIS network stack, urllib as fallback) and verify its sha256."""
    os.makedirs(models_dir, exist_ok=True)
    dest = local_path(spec, models_dir)
    url = _download_url(spec, feedback)
    feedback.pushInfo(f"Downloading model '{spec.name}' ({spec.size_mb:.0f} MB) from {url}")
    feedback.pushInfo(f"This is needed once; the model is then kept in {models_dir}")
    progress = _DownloadProgress(feedback, spec)
    progress.update(0)
    tmp = dest + ".part"
    try:
        _download_in_chunks(url, tmp, feedback, progress, expected=spec.size_bytes)
    except Exception as e:
        try:
            os.remove(tmp)
        except OSError:
            pass
        if feedback.isCanceled():
            raise RuntimeError("Download cancelled.")
        feedback.pushWarning(f"QGIS network request failed ({e}); retrying with urllib ...")
        progress.step = -1
        path = core_models.download(spec, models_dir, log=feedback.pushInfo, url=url, cancelled=feedback.isCanceled,
                                    progress=lambda done, total: progress.update(done, total or None))
        feedback.setProgress(0)
        _status(feedback, f"Model saved to {path}")
        return path
    core_models.verify_download(spec, tmp)
    os.replace(tmp, dest)
    feedback.setProgress(0)
    _status(feedback, f"Model saved to {dest}")
    return dest


def ensure_model(spec: ModelSpec, models_dir: str, allow_download: bool, feedback: QgsProcessingFeedback) -> str:
    """Local path of a registry model. Downloads it if it is missing and `allow_download` is set."""
    dest = local_path(spec, models_dir)
    if os.path.isfile(dest):
        return dest
    hint = core_models.manual_download_hint(spec, models_dir)
    if not allow_download:
        raise RuntimeError(f"Model '{spec.name}' is not available locally (expected {dest}). "
                           f"Tick 'Download the selected model if it is missing', or: {hint}")
    try:
        return download_model(spec, models_dir, feedback)
    except Exception as e:
        raise RuntimeError(f"Could not download model '{spec.name}': {e}\n{hint}")
