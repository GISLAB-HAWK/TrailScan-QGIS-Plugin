<p align="center">
  <img src="docs/images/HAWK_Logo.svg" width="150" style="margin:0 70px"/> 
  <img src="Trailscan/TrailScan_Logo.svg" width="100" style="margin:0 70px"/>
  <img src="docs/images/sattelmuehle_sms_logo.jpg" width="150" style="margin:0 70px"/>
</p>

<p align="center" style="margin-top:20px;">
  <em>
    TrailScan is a 
    <a href="https://www.hawk.de/de/forschung/forschungsprojekte/trailscan" target="_blank">
      HAWK Research Project
    </a>
    funded by 
    <a href="https://sattelmuehle-stiftung.org/" target="_blank">
      Sattelmuehle Foundation
    </a>
  </em>
</p>

**TrailScan** is a QGIS Plugin designed to apply a deep learning model to **detect and segment skid trails (logging trails)** from Airborne Laser Scanning (ALS) data. In Central European mixed and deciduous forests, permanently designed skid trail networks are used by ground-based forest operations, e.g. harvesters, forwarders and other heavy vehicles. 

---

<p align="center">
  <img src="docs/images/curt-the-skidtrail-dog.jpg" width="200" style="margin:0 200px"/> 
  <img src="docs/images/BB_Test_Trailmap.png" width="200" style="margin:0 200px"/> 
  <img src="docs/images/groundtruth-gnss-rtk-tracking.jpg" width="200" style="margin:0 200px"/> 
  <img src="docs/images/machine-on-skidtrail.jpg" width="200" style="margin:0 200px"/> 
</p>

---

# Input Data Requirements
ALS data can be collected using aircraft, helicopters, or UAVs equipped with LiDAR sensors. To ensure compatibility with TrailScan, we recommend the following:
- **Format**: LAS or LAZ format with a valid georeference (otherwise, the coordinate reference system of the QGIS project will be applied)
- **Point Classification**: Follow the standard LAS/LAZ classification scheme.
    - Ground points (class 2) are required for preprocessing, vegetation points need to be labeled in at least one different class. 
    - If ground classification is missing, it can be generated using PDAL or equivalent tools.
- **Point Density**: 
    - Minimum: 5 points/m²
    - Recommended point density: 10-20 points/m² (ensures reliable DTM, CHM, LRM, and VDI derivation, while higher point densities may increase processing time significantly)

**Tested ALS Data Sources (Germany)**

| Region                   | Data Portal                                                                                                 | Notes                                                                           |
| ------------------------ | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| **Bavaria**              | [Geoportal Bayern](https://geodaten.bayern.de/opengeodata/OpenDataDetail.html?pn=laserdaten)                | Direct LAZ downloads available                                                  |
| **Hessia**               | [Geodaten Online Hessen](https://gds.hessen.de/)                                                            | Free LAZ data via "Produkte", limited to 1km² per download                      |
| **Thuringia**            | [Geoportal Thüringen](https://geoportal.thueringen.de/gdi-th/download-offene-geodaten/download-hoehendaten) | Direct LAZ downloads available                                                  |
| **Saxony**               | [Geoportal Sachsen](https://www.geodaten.sachsen.de/downloadbereich-digitale-hoehenmodelle-4851.html)       | Direct LAZ downloads available                                                  |
| **Brandenburg**          | [GeoBasis Brandenburg](https://data.geobasis-bb.de/geobasis/daten/als/)                                     | Direct LAZ downloads available                                                  |
| **Rhineland-Palatinate** | [GeoShop RLP](https://lvermgeo.rlp.de/geodaten-geoshop/open-data)                                           | Point clouds split into **terrain (lpg)** and **objects (lpo)** - merge in QGIS |
| **NRW**                  | [OpenGeodata.NRW](https://www.opengeodata.nrw.de/produkte/geobasis/hm/3dm_l_las/3dm_l_las/)                 | Direct LAZ downloads available                                                  |

---

## Workflow - Instructions

## 1. TrailScan Preprocessing

- **Input:** ALS point clouds in `.laz` or `.las` format are opened directly in QGIS.  
- The preprocessing tool converts the point cloud into a **4-band georeferenced raster image**:
  - **Band 1:** Digital Terrain Model (DTM)  
  - **Band 2:** Canopy Height Model (CHM)  
  - **Band 3:** Micro-Relief Model (MRM)  
  - **Band 4:** Vegetation Density Index (VDI)  
- All raster values are **normalized to a range between 0 and 1**, which is why the output is named the *Normalized File*. If you do not choose a file name, the output is named after the point cloud with the suffix `_24` (model Thuringia) or `_26` (models Trail-Classes and All-Trails-Net), for example `tile_24.tif`.  
- A **classified point cloud** is needed. If the ground point class is different from "2", specify it under *Advanced parameters*.
- **Choose Model to adapt preprocessing:** choose the model that you will apply in step 2. The raster is prepared for this model.
  - *Model "Thuringia" (2024) for logging and skid trail detection* (default): for the model "Thuringia".
  - *Models "Trail-Classes", "All-Trails-Net" etc. (2026) for trail network detection*: for the models "Trail-Classes" and "All-Trails-Net".
- The choice is stored in the raster. The inference tool warns if the model does not fit the raster.
- Ground classes, CRS and the PDAL executable are advanced parameters.
- Clipped point clouds can be used: all intermediate rasters are written on the grid of the DTM, so the four bands are aligned even if ground points and other points do not cover exactly the same area.

## 2. TrailScan Inference

- **Input:** the *Normalized File* generated in step 1.
- **Model:** select one of the TrailScan models in the tool. The models are not part of the plugin. A model that is not yet on your computer is **downloaded once** (58 to 110 MB) when the tool runs and is then reused. The progress bar and the log show how far the download is. Untick *Download the selected model if it is missing* if you do not want the tool to download anything.

| Model | Output "Areas" | Centerline | Recommended thresholds |
| ----- | -------------- | ---------- | ---------------------- |
| **Thuringia** (default) | 1 band: Trailmap (logging and skid trails) | no | – |
| **Trail-Classes** | 4 bands: background, Narrow Trail, Logging and Skid Trail, Forest Road | yes | Narrow Trail 0.72, Logging and Skid Trail 0.87, Forest Road 0.83, all classes merged 0.93; centerline 0.70 |
| **All-Trails-Net** | 1 band: all logging infrastructure | yes | area 0.95; centerline 0.70 |

- The model "Thuringia" is published as [TrailScan Model "Thuringia"](https://doi.org/10.25625/GEIP6T), the models "Trail-Classes" and "All-Trails-Net" as part of [TrailScan - trained models (ONNX)](https://doi.org/10.25625/S7X6QI) (CC BY 4.0).
- **Without internet access:** download the model file from the dataset page and select it as *Custom model file*, or save it in the models folder shown in the help panel of the tool. A custom model file is used instead of the selected model.
- **Outputs:** *Areas* is a probability raster with values between 0 and 1 (the higher the value, the more likely the class is present). *Centerline heatmap* is a heatmap of the trail centerlines (0–1); the model "Thuringia" has no centerline output. NoData is −1 in the outputs of Trail-Classes and All-Trails-Net.
- **Output names:** if you do not choose file names, the outputs are named after the input raster and the model, for example `tile_Thuringia_areas.tif` for the input `tile_24.tif`, or `tile_Trail-Classes_areas.tif` and `tile_Trail-Classes_centerline.tif` for the input `tile_26.tif`.

---

# Requirements

![QGIS](https://img.shields.io/badge/QGIS-3.38%2B-green?logo=qgis)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PDAL](https://img.shields.io/badge/PDAL-2.8.0-orange?logo=pdal)
![License](https://img.shields.io/badge/License-GPL--2.0-red.svg)
![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-lightgrey)

# QGIS Installation
**Quick Start (Windows Users)**

- Install QGIS via the **OSGeo4W Network Installer**, e.g. via https://qgis.org/download 
- Choose "Quick Installation" – this should automatically include Python and PDAL
- If you want to check the PDAL version used by QGIS, you might open the OSGeo4W Shell (from the Start Menu) and run:

  `pdal --version`

**Notes**
- Do not use the standard Windows Command Prompt or PowerShell for PDAL checks unless you installed PDAL system-wide.
- On Linux, you may simply use:

  `pdal --version`

- Currently we do **NOT** recommend the use of TrailScan on MacOS, see [Issue #15](https://github.com/GISLAB-HAWK/TrailScan-QGIS-Plugin/issues/15)

# Plugin Installation
**In QGIS, navigate to 'Plugins' -->  'Manage and Install Plugins...'**
- Search for 'TrailScan' and click on 'Install Plugin'
- Aditional Python packages are installed automatically with the plugin installation:
  - `scipy`
  - `laspy`
  - `lazrs`
  - `rasterio`
  - `onnxruntime` (>= 1.17.0)
- `numpy` is **not** installed separately: TrailScan uses the numpy bundled with QGIS and pins the other packages to versions compatible with it (numpy 1.26.4 in QGIS 3.40, numpy 2.x in newer releases).
- The packages are installed into the active QGIS user profile, not into the global or user Python environment, so they do not interfere with QGIS or other plugins (e.g. EnMAP-Box):
  - Windows: `%APPDATA%\QGIS\QGIS3\profiles\<profile>\python\trailscan_deps_py<python version>_np<numpy major version>`
  - Linux: `~/.local/share/QGIS/QGIS3/profiles/<profile>/python/trailscan_deps_py<python version>_np<numpy major version>`
- PDAL is not installed by the plugin; TrailScan uses the PDAL of the QGIS installation or the `pdal` command on the PATH (included in the QGIS installers for Windows). A different PDAL executable can be set under *Advanced parameters* of the preprocessing tool.

**Important:** You may need to restart QGIS after TrailScan Plugin installation.

**Troubleshooting:** If QGIS or other plugins report *"A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x"*, an earlier TrailScan version (<= 0.2.0) may have installed numpy 2.x and other packages into the user Python environment, where they override the numpy bundled with QGIS. Updating TrailScan does not remove them; from version 0.2.1 on, TrailScan shows a warning with the affected folder in the QGIS message bar when it detects this state. To clean up once:

1. Check the Python version of QGIS: in the QGIS Python console, run `import sys; print(sys.version)`. For example, `3.12.x` means the folder `Python312` (Windows) or `python3.12` (Linux).
2. Close QGIS.
3. Rename the user package folder of **this** Python version, for example to `Python312_old`:
   - Windows: `%APPDATA%\Python\Python312`
   - Linux: `~/.local/lib/python3.12`

   Replace `312` / `3.12` with the Python version of your QGIS. Do not rename the whole `%APPDATA%\Python` folder, which holds the user packages of all Python versions.
4. Start QGIS. TrailScan reinstalls its packages into the QGIS profile.

This folder can also contain packages installed by other plugins or by a separate Python installation of the same version. Renaming it instead of deleting it keeps them recoverable: if something else stops working, rename the folder back (this also brings back numpy 2.x) or reinstall the packages it needs.

---
## Hardware Recommendations: 

- CPU: Multi-core processor (Intel i7/i9 or AMD Ryzen recommended). 
- RAM: Minimum 16 GB (32 GB or more recommended for large point clouds).  
- GPU: Not required, but ONNX Runtime can optionally leverage GPU acceleration if supported drivers are installed.

---
## Publications: 

<p>
  <em>
    <a href="https://www.researchgate.net/publication/378395450_Automatisierte_Kartierung_forstlicher_Feinerschliessung" target="_blank">
      Kempen T, Freudenberg M, Fuchs H, Magdon P (2024) Automatisierte Kartierung forstlicher Feinerschließung. AFZ DerWald, 3, 12–15.
    </a>
  </em>
</p>

<p>
  <em>
    <a href="https://publikationsserver.hawk.de/receive/hawk_mods_00000314  " target="_blank">
      Kempen T.  (2025) Kartierung von Rückegassen aus flugzeugbasierten Laserscan-Daten durch ein CNN. Masterarbeit, Universität Göttingen.
    </a>
  </em>
</p>
