#-----------------------------------------------------------
# Copyright (C) 2025-2026 HAWK Forest Monitoring Lab (Tanja Kempen, Mathias Groebe)
#-----------------------------------------------------------
# Licensed under the terms of GNU GPL 2
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#---------------------------------------------------------------------
"""Plugin entry: toolbar with two actions and the Processing provider.
The algorithms themselves are thin wrappers (preprocessing.py, inference.py) around
the QGIS-independent package trailscan_core, which is also usable from the command line."""

import os
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QIcon, QAction
from qgis.core import QgsApplication, QgsProcessingProvider, Qgis
import processing


def classFactory(iface):
    """Load TrailScan plugin."""
    return TrailScan(iface)


# --------------------------------------------------------------------
class TrailScan:
    """Main plugin class for TrailScan."""

    ACTIONS = (  # (label, icon file, algorithm id, tooltip)
        ("Preprocessing", "TrailScan_Logo.png", "trailscan:preprocessing", "Preprocess ALS point clouds for TrailScan"),
        ("Inference", "TrailScan_Inference.png", "trailscan:inference", "Run a TrailScan model on a preprocessed raster"),
    )

    def __init__(self, iface):
        self.iface = iface
        self.algorithms_loaded = False
        self.actions = []

    def initGui(self):
        """Initialize toolbar and actions."""
        self.toolbar = self.iface.addToolBar("TrailScan")
        self.toolbar.setObjectName("TrailScanToolbar")
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        here = os.path.dirname(__file__)
        for label, icon, alg_id, tip in self.ACTIONS:
            action = QAction(QIcon(os.path.join(here, icon)), label, self.iface.mainWindow())
            action.setIconText(label)
            action.setToolTip(tip)
            action.setStatusTip(tip)
            action.triggered.connect(lambda checked=False, a=alg_id, name=label: self.run_algorithm(a, name))
            self.toolbar.addAction(action)
            self.actions.append(action)
        self.initProcessing()

    def initProcessing(self):
        """Register TrailScan Processing Provider."""
        try:
            self.provider = TrailScanProvider()
            QgsApplication.processingRegistry().addProvider(self.provider)
            self.algorithms_loaded = True
        except Exception as e:
            QgsApplication.messageLog().logMessage(f"Failed to initialize TrailScan processing provider: {e}",
                                                   "TrailScan", Qgis.MessageLevel.Critical)
            self.algorithms_loaded = False

    def unload(self):
        """Remove toolbar and processing provider."""
        try:
            del self.toolbar
            if hasattr(self, 'provider') and self.provider:
                QgsApplication.processingRegistry().removeProvider(self.provider)
        except Exception as e:
            QgsApplication.messageLog().logMessage(f"Error unloading TrailScan plugin: {e}", "TrailScan")

    def _algorithm_available(self, algorithm_id):
        """On first launch the required Python packages (rasterio, laspy, ...) may still be installing, so the
        algorithms cannot be registered in the running QGIS session yet. Ask for a restart instead of failing silently."""
        if QgsApplication.processingRegistry().algorithmById(algorithm_id) is not None:
            return True
        self.iface.messageBar().pushMessage(
            "TrailScan",
            "Required packages have just been installed. Please restart QGIS to finish enabling the TrailScan tools.",
            level=Qgis.MessageLevel.Warning, duration=0)
        QgsApplication.messageLog().logMessage(
            f"Algorithm '{algorithm_id}' not registered yet - please restart QGIS after package installation has finished.",
            "TrailScan", Qgis.MessageLevel.Warning)
        return False

    def run_algorithm(self, algorithm_id, label):
        if not self.algorithms_loaded:
            self.iface.messageBar().pushCritical("TrailScan Plugin", "Processing algorithms not loaded.")
            return
        if not self._algorithm_available(algorithm_id):
            return
        try:
            processing.execAlgorithmDialog(algorithm_id)
        except Exception as e:
            QgsApplication.messageLog().logMessage(f"Failed to run {label}: {e}", "TrailScan", Qgis.MessageLevel.Critical)
            self.iface.messageBar().pushCritical("TrailScan Plugin", f"Failed to run {label}: {e}")


# --------------------------------------------------------------------
class TrailScanProvider(QgsProcessingProvider):
    """Processing provider for TrailScan."""

    def id(self):
        return 'trailscan'

    def name(self):
        return 'TrailScan'

    def description(self):
        return 'Deep learning-based segmentation of logging infrastructure (skid trails, forest roads) from ALS data.'

    def icon(self):
        return QIcon(self.svgIconPath())

    def svgIconPath(self):
        return os.path.join(os.path.dirname(__file__), 'TrailScan_Logo.svg')

    def loadAlgorithms(self):
        """Load the two algorithms. They import trailscan_core, which needs numpy/scipy/laspy/rasterio/onnxruntime."""
        try:
            from .preprocessing import TrailscanPreProcessingAlgorithm
            from .inference import TrailscanInferenceProcessingAlgorithm
        except ModuleNotFoundError as e:
            # Required packages may still be installing on first launch: skip registration gracefully.
            QgsApplication.messageLog().logMessage(
                f"TrailScan: Algorithms not registered yet - missing dependency ({e}). "
                f"Please restart QGIS once package installation has finished.",
                "TrailScan", Qgis.MessageLevel.Warning)
            return
        self.addAlgorithm(TrailscanPreProcessingAlgorithm())
        self.addAlgorithm(TrailscanInferenceProcessingAlgorithm())
        QgsApplication.messageLog().logMessage("TrailScan: Algorithms loaded successfully", "TrailScan")
