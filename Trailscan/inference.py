#-----------------------------------------------------------
# TrailScan QGIS plugin - 02 Inference (thin wrapper around trailscan_core.pipeline.run_inference_on_raster)
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen, Mathias Gröbe et al.)
#-----------------------------------------------------------
# Licensed under the terms of GNU GPL 2
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#---------------------------------------------------------------------
"""Model selection and download are part of this tool (there is no separate download tool):
  * 'Model': Thuringia (default), Trail-Classes and All-Trails-Net. A model that is not yet in the models
    folder is downloaded once if 'Download the selected model if it is missing' is ticked.
  * 'Custom model file': any ONNX file; if set, it is used instead of the selected model
    (this is also how scripts written for plugin 0.2.0 keep working: INPUT, MODEL_FILE, OUTPUT).
How a model is applied (tile size, stride, blending, TTA, nodata) comes from the registry
(trailscan_core/models.json) or from metadata embedded in the ONNX file.

Outputs:
  * Areas: Trail-Classes -> 4 bands (background, Narrow Trail, Logging and Skid Trail, Forest Road);
           All-Trails-Net -> 1 band; Thuringia -> 1 band 'trailmap'
  * Centerline heatmap (Trail-Classes and All-Trails-Net only): 1 band heatmap of the trail centerlines (0-1)
Vectorisation of the centerline is not part of TrailScan."""
from typing import Optional
import os

from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingFeedback,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFile,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterNumber,
    QgsProcessingParameterDefinition,
    QgsProcessingOutputString,
)
from qgis.PyQt.QtGui import QIcon

from .trailscan_core.models import resolve_model
from .trailscan_core.pipeline import run_inference_on_raster, default_output_paths
from . import model_store
from .output_names import name_output, safe_name


class TrailscanInferenceProcessingAlgorithm(QgsProcessingAlgorithm):

    INPUT = "INPUT"
    MODEL = "MODEL"
    MODEL_FILE = "MODEL_FILE"
    DOWNLOAD = "DOWNLOAD"
    MODELS_DIR = "MODELS_DIR"
    BATCH_SIZE = "BATCH_SIZE"
    OUTPUT = "OUTPUT"
    OUTPUT_CENTERLINE = "OUTPUT_CENTERLINE"
    MODEL_INFO = "MODEL_INFO"

    def name(self) -> str:
        return "inference"

    def displayName(self) -> str:
        return "02 Inference"

    def group(self) -> str:
        return ""

    def groupId(self) -> str:
        return ""

    def shortHelpString(self) -> str:
        lines = ["The normalized raster (output of 01 Preprocessing) is processed with a TrailScan model. "
                 "The raster must have been made for this model ('Choose Model to adapt preprocessing' in "
                 "01 Preprocessing); the tool warns if it was not.\n",
                 "<b>Models</b>"]
        for s in model_store.registry_models():
            thr = f" Recommended thresholds: {s.thresholds}." if s.thresholds else ""
            lines.append(f"- <b>{s.name}</b> ({s.size_mb:.0f} MB): {s.description}.{thr}")
        lines += [
            "\nThe models are not part of the plugin. A model that is not yet on this computer is downloaded "
            "once when the tool runs and is kept in the models folder:",
            f"{model_store.default_models_dir()}",
            "Sources: https://doi.org/10.25625/GEIP6T (Thuringia) and "
            "https://doi.org/10.25625/S7X6QI (Trail-Classes and All-Trails-Net, CC BY 4.0).",
            "\nWithout internet access: download the model file from the dataset page, then either save it in "
            "the models folder or select it as 'Custom model file'. A custom model file is used instead of the "
            "selected model.\n",
            "<b>Outputs</b>",
            "- Areas: probabilities 0–1. Thuringia: 1 band 'trailmap'. Trail-Classes: 4 bands (background, "
            "Narrow Trail, Logging and Skid Trail, Forest Road). All-Trails-Net: 1 band.",
            "- Centerline heatmap: heatmap of the trail centerlines, 0–1. The model Thuringia has no centerline "
            "output; no file is created for it.",
            "NoData is −1 in both outputs of Trail-Classes and All-Trails-Net.",
            "If no file is chosen (temporary file), the outputs are named after the input raster and the model: "
            "&lt;name&gt;_&lt;model&gt;_areas.tif and &lt;name&gt;_&lt;model&gt;_centerline.tif, "
            "e.g. tile_Thuringia_areas.tif for the input tile_24.tif. A file name chosen here is used unchanged.",
        ]
        return "\n".join(lines)

    def icon(self):
        return QIcon(os.path.join(os.path.dirname(__file__), 'TrailScan_Inference.svg'))

    def initAlgorithm(self, config: Optional[dict] = None):
        self.addParameter(QgsProcessingParameterRasterLayer(self.INPUT, "Input normalized raster (from 01 Preprocessing)"))
        self.addParameter(QgsProcessingParameterEnum(self.MODEL, "Model", options=model_store.model_names(),
                                                     defaultValue=0))
        self.addParameter(QgsProcessingParameterBoolean(
            self.DOWNLOAD, "Download the selected model if it is missing (once)", defaultValue=True))
        self.addParameter(QgsProcessingParameterFile(
            self.MODEL_FILE, "Custom model file (.onnx) - optional, used instead of the selected model",
            behavior=QgsProcessingParameterFile.Behavior.File, optional=True,
            fileFilter="ONNX model files (*.onnx);;All files (*)"))
        p = QgsProcessingParameterFile(self.MODELS_DIR, "Models folder (default: QGIS profile/TrailScan/models)",
                                       behavior=QgsProcessingParameterFile.Behavior.Folder, optional=True)
        p.setFlags(p.flags() | QgsProcessingParameterDefinition.Flag.FlagAdvanced)
        self.addParameter(p)
        p = QgsProcessingParameterNumber(self.BATCH_SIZE, "Batch size (0 = model default; larger = faster, more RAM)",
                                         type=QgsProcessingParameterNumber.Type.Integer, defaultValue=0, minValue=0, maxValue=64)
        p.setFlags(p.flags() | QgsProcessingParameterDefinition.Flag.FlagAdvanced)
        self.addParameter(p)
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT, "Areas (class probabilities / Trailmap)"))
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT_CENTERLINE, "Centerline heatmap",
                                                                  optional=True, createByDefault=True))
        self.addOutput(QgsProcessingOutputString(self.MODEL_INFO, "Model used"))

    def _resolve(self, parameters, context, feedback):
        """ModelSpec with a valid local path: custom file if given, else the selected model (downloaded if needed)."""
        models_dir = self.parameterAsFile(parameters, self.MODELS_DIR, context) or model_store.default_models_dir()
        model_file = self.parameterAsFile(parameters, self.MODEL_FILE, context)
        if model_file:
            if not os.path.isfile(model_file):
                raise QgsProcessingException(f"Custom model file does not exist: {model_file}")
            feedback.pushInfo(f"Using custom model file: {model_file}")
            key = model_file
        else:
            specs = model_store.registry_models()
            spec = specs[self.parameterAsEnum(parameters, self.MODEL, context)]
            allow = self.parameterAsBool(parameters, self.DOWNLOAD, context)
            try:
                key = model_store.ensure_model(spec, models_dir, allow, feedback)
            except Exception as e:
                raise QgsProcessingException(str(e))
            if spec.citation:
                feedback.pushInfo(f"Please cite the model: {spec.citation}")
        try:
            return resolve_model(key, models_dir=models_dir, log=feedback.pushInfo)
        except Exception as e:
            raise QgsProcessingException(f"Could not load model: {e}")

    def processAlgorithm(self, parameters: dict, context: QgsProcessingContext, feedback: QgsProcessingFeedback) -> dict:
        source = self.parameterAsRasterLayer(parameters, self.INPUT, context)
        if source is None:
            raise QgsProcessingException(self.invalidSourceError(parameters, self.INPUT))
        if not source.crs().isValid():
            raise QgsProcessingException("Invalid CRS in input raster")
        raster_path = source.source()
        if "|" in raster_path:                       # strip GDAL layer options (e.g. '|layername=')
            raster_path = raster_path.split("|")[0]

        spec = self._resolve(parameters, context, feedback)
        if feedback.isCanceled():
            return {}
        batch = self.parameterAsInt(parameters, self.BATCH_SIZE, context)
        if batch and batch > 0 and spec.inference.batch_size != 1:
            spec.inference.batch_size = batch       # static-batch models (Thuringia) stay at 1

        # temporary outputs: <input name>_<model>_areas.tif / _centerline.tif; chosen file names are kept
        names = default_output_paths(raster_path, "", safe_name(spec.name))
        output_raster = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        output_raster = name_output(output_raster, self.OUTPUT, os.path.basename(names["area"]), context, feedback)
        centerline_raster = None
        if spec.centerline_index is not None:
            centerline_raster = self.parameterAsOutputLayer(parameters, self.OUTPUT_CENTERLINE, context) or None
            centerline_raster = name_output(centerline_raster, self.OUTPUT_CENTERLINE,
                                            os.path.basename(names["centerline"]), context, feedback) or None
            if not centerline_raster:
                feedback.pushWarning("Model provides a centerline band but no centerline output was set - skipped.")
        elif parameters.get(self.OUTPUT_CENTERLINE):
            feedback.pushInfo(f"Model '{spec.name}' has no centerline output; the centerline destination is ignored.")

        feedback.pushInfo(f"Using CRS: {source.crs().description()}")
        if spec.thresholds:
            feedback.pushInfo(f"Recommended thresholds for '{spec.name}': {spec.thresholds}")

        def progress(done: int, total: int):
            feedback.setProgress(100.0 * done / max(total, 1))
            if feedback.isCanceled():
                raise _Cancelled()

        try:
            run_inference_on_raster(raster_path, spec, output_raster, centerline_raster, log=feedback.pushInfo,
                                    progress=progress, warn=feedback.pushWarning)
        except _Cancelled:
            return {}
        except (ValueError, RuntimeError) as e:
            raise QgsProcessingException(str(e))

        result = {self.OUTPUT: output_raster, self.MODEL_INFO: f"{spec.name} [{spec.source}] {spec.path}"}
        if centerline_raster:
            result[self.OUTPUT_CENTERLINE] = centerline_raster
        return result

    def createInstance(self):
        return self.__class__()


class _Cancelled(Exception):
    pass
