#-----------------------------------------------------------
# TrailScan QGIS plugin - 01 Preprocessing (thin wrapper around trailscan_core.preprocess)
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen, Mathias Gröbe et al.)
#-----------------------------------------------------------
# Licensed under the terms of GNU GPL 2
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#---------------------------------------------------------------------
"""All numerics live in trailscan_core (shared with the command line / PyCharm).
This module only maps QGIS parameters to a PreprocessConfig and QGIS feedback to log/progress callbacks.
'Choose Model to adapt preprocessing' selects the profile: the model "Thuringia" (default, identical to
TrailScan 0.2.0) or the 2026 models Trail-Classes and All-Trails-Net (as in their training).
Output names: a temporary output is written as <point cloud name>_24.tif (Thuringia) or _26.tif (2026 models)."""
from typing import Any, Optional
import os

from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingFeedback,
    QgsProcessingParameterPointCloudLayer,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterString,
    QgsProcessingParameterCrs,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFile,
    QgsProcessingParameterDefinition,
)
from qgis.PyQt.QtGui import QIcon

from .trailscan_core.config import PreprocessConfig, BAND_NAMES, PROFILES, PROFILE_2026, PROFILE_THURINGIA
from .trailscan_core.preprocess import preprocess, normalized_name
from .output_names import name_output


def parse_ground_classes(text: str):
    text = (text or "").replace(";", ",").replace(" ", ",")
    classes = tuple(int(x) for x in text.split(",") if x.strip())
    if not classes:
        raise QgsProcessingException("Ground classes: enter at least one LAS class code, e.g. '2' or '2,20'.")
    return classes


class TrailscanPreProcessingAlgorithm(QgsProcessingAlgorithm):

    POINTCLOUD = "POINTCLOUD"
    PROFILE = "PROFILE"
    GROUND_CLASSES = "GROUND_CLASSES"
    CRS = "CRS"
    PDAL = "PDAL"
    OUTPUT_NORMALIZED = "OUTPUT_NORMALIZED"

    def name(self) -> str:
        return "preprocessing"

    def displayName(self) -> str:
        return "01 Preprocessing Point Cloud"

    def group(self) -> str:
        return ""

    def groupId(self) -> str:
        return ""

    def shortHelpString(self) -> str:
        opt_thuringia, opt_2026 = PROFILES[PROFILE_THURINGIA], PROFILES[PROFILE_2026]
        return (
            "A classified point cloud is needed. If the ground point class is different from \"2\", please "
            "specify it under Advanced parameters.\n\n"
            "The ALS point cloud (.laz or .las) is converted into the 4-band normalized raster "
            "used by the TrailScan models:\n"
            "- Band 1: Digital Terrain Model (DTM)\n"
            "- Band 2: Canopy Height Model (CHM)\n"
            "- Band 3: Micro Relief Model (MRM)\n"
            "- Band 4: Vegetation Density Index (VDI)\n"
            "Each band is normalized to 0–1, pixel size 0.25 m, nodata 0.\n\n"
            "<b>Input point cloud</b>\n"
            "ALS point cloud with classified ground points. Requires PDAL (shipped with QGIS/OSGeo4W).\n\n"
            "<b>Choose Model to adapt preprocessing</b>\n"
            "Choose the model that you will apply in 02 Inference. The raster is prepared for this model.\n"
            f"- <b>{opt_thuringia}</b>: for the model Thuringia.\n"
            f"- <b>{opt_2026}</b>: for the models Trail-Classes and All-Trails-Net.\n"
            "The choice is stored in the raster. 02 Inference warns if the model does not fit the raster.\n\n"
            "<b>Advanced parameters</b>\n"
            "- <b>Ground classes</b>: LAS classification code(s) treated as ground (default 2 = ASPRS ground). "
            "Enter several codes separated by commas, e.g. '2,20', if your data use additional ground classes.\n"
            "- <b>CRS</b>: only needed if the point cloud carries no CRS. A sidecar file '&lt;name&gt;.meta' "
            "(Thuringian open data, 'EPSG-Code Lage') is read automatically.\n"
            "- <b>PDAL executable</b>: leave empty to use the PDAL found on the PATH or shipped with QGIS.\n\n"
            "<b>Normalized</b>\n"
            "Output raster with the four bands, input of 02 Inference. If no file is chosen (temporary file), "
            "it is named after the point cloud with the suffix _24 (model Thuringia) or _26 (models Trail-Classes "
            "and All-Trails-Net), e.g. tile_24.tif. A file name chosen here is used unchanged."
        )

    def icon(self):
        return QIcon(os.path.join(os.path.dirname(__file__), 'TrailScan_Logo.svg'))

    def initAlgorithm(self, config: Optional[dict] = None):
        self.addParameter(QgsProcessingParameterPointCloudLayer(self.POINTCLOUD, "Input point cloud"))
        self.addParameter(QgsProcessingParameterEnum(self.PROFILE, "Choose Model to adapt preprocessing",
                                                     options=list(PROFILES.values()), defaultValue=0))
        p = QgsProcessingParameterString(self.GROUND_CLASSES, "Ground classes (LAS codes, comma separated)", defaultValue="2")
        p.setFlags(p.flags() | QgsProcessingParameterDefinition.Flag.FlagAdvanced)
        self.addParameter(p)
        p = QgsProcessingParameterCrs(self.CRS, "CRS (only if the point cloud has none)", optional=True)
        p.setFlags(p.flags() | QgsProcessingParameterDefinition.Flag.FlagAdvanced)
        self.addParameter(p)
        p = QgsProcessingParameterFile(self.PDAL, "PDAL executable (leave empty to search PATH / QGIS)", optional=True,
                                       behavior=QgsProcessingParameterFile.Behavior.File)
        p.setFlags(p.flags() | QgsProcessingParameterDefinition.Flag.FlagAdvanced)
        self.addParameter(p)
        self.addParameter(QgsProcessingParameterRasterDestination(self.OUTPUT_NORMALIZED, "Normalized"))

    def processAlgorithm(self, parameters: dict, context: QgsProcessingContext, feedback: QgsProcessingFeedback) -> dict:
        source = self.parameterAsPointCloudLayer(parameters, self.POINTCLOUD, context)
        if source is None:
            raise QgsProcessingException(self.invalidSourceError(parameters, self.POINTCLOUD))
        input_laz = source.dataProvider().dataSourceUri()
        if isinstance(input_laz, str) and input_laz.lower().startswith("pdal://"):
            input_laz = input_laz[len("pdal://"):]
        if not os.path.isfile(input_laz):
            raise QgsProcessingException(f"Point cloud file not found: {input_laz}")

        cfg = PreprocessConfig(
            profile=list(PROFILES)[self.parameterAsEnum(parameters, self.PROFILE, context)],
            ground_classes=parse_ground_classes(self.parameterAsString(parameters, self.GROUND_CLASSES, context)),
            pdal_executable=self.parameterAsFile(parameters, self.PDAL, context) or "pdal",
        )
        output_raster = self.parameterAsOutputLayer(parameters, self.OUTPUT_NORMALIZED, context)
        # temporary output: <point cloud name>_24.tif / _26.tif; a chosen file name is kept
        output_raster = name_output(output_raster, self.OUTPUT_NORMALIZED, normalized_name(input_laz, cfg.profile),
                                    context, feedback)

        # CRS: explicit parameter > layer CRS > sidecar (.meta, handled in core) > project CRS
        crs_wkt = None
        crs_param = self.parameterAsCrs(parameters, self.CRS, context)
        layer_crs = source.crs().horizontalCrs()
        if crs_param is not None and crs_param.isValid():
            crs_wkt = crs_param.toWkt()
            feedback.pushInfo(f"Using CRS from parameter: {crs_param.authid() or crs_param.description()}")
        elif layer_crs.isValid():
            crs_wkt = layer_crs.toWkt()
        else:
            project_crs = context.project().crs() if context.project() else None
            if project_crs is not None and project_crs.isValid():
                crs_wkt = project_crs.toWkt()
                feedback.pushWarning("No CRS in point cloud or sidecar file - using the project CRS. "
                                     "Set the CRS parameter if this is wrong.")
        # if the layer has no CRS we still prefer the sidecar over the project CRS: let the core try first
        if not layer_crs.isValid() and (crs_param is None or not crs_param.isValid()):
            from .trailscan_core.preprocess import crs_from_sidecar
            side = crs_from_sidecar(input_laz, feedback.pushInfo)
            if side:
                crs_wkt = side

        def log(msg: str):
            if msg.startswith("WARNING"):
                feedback.pushWarning(msg)
            else:
                feedback.pushInfo(msg)

        def progress(step: int, total: int):
            feedback.setProgress(100.0 * step / max(total, 1))
            if feedback.isCanceled():
                raise _Cancelled()

        try:
            # the core manages its own temp folder (always removed afterwards)
            preprocess(input_laz, output_raster, cfg, crs_wkt=crs_wkt, log=log, progress=progress)
        except _Cancelled:
            return {}
        except (ValueError, RuntimeError) as e:
            raise QgsProcessingException(str(e))
        feedback.pushInfo(f"Normalized raster created: {output_raster} (bands {', '.join(BAND_NAMES)})")
        return {self.OUTPUT_NORMALIZED: output_raster}

    def createInstance(self):
        return self.__class__()


class _Cancelled(Exception):
    pass
