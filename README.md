# AugmentA: Patient-specific Augmented Atrial model Generation Tool

We propose a patient-specific Augmented Atrial model Generation Tool (AugmentA) as a highly automated framework which,
starting from clinical geometrical data, provides ready-to-use atrial personalized computational models.
AugmentA consists firstly of a pre-processing step applied to the input geometry. Secondly, the atrial orifices are
identified and labelled using only one reference point per atrium. If the workflow includes fitting a statistical shape
model (SSM) to the input geometry, this is first rigidly aligned with the given mean shape and finally a non-rigid
fitting procedure is applied. AugmentA automatically generates the fiber orientation using a
Laplace-Dirichlet-Rule-based-Method.

![Pipeline](/images/pipeline.png)

## Files and Folders

- **main.py:** AugmentA's main script
- **mesh/:** contains the exemplary mesh and the statistical shape model
- **standalones/:** standalone tools used in the pipeline
- **template/**: template for non-rigid fitting process
- **Atrial_LDRBM/**: Laplace-Dirichlet-Rule-based-Method to annotate anatomical regions and generate atrial fiber
  orientation in the atria
- **tests/**: testing framework for unit and integration tests
- **docker/**: Dockerfile to build a Docker image see readme in docker folder

## Setup

The native setup is tested on Linux x86_64 (Ubuntu 22.04/24.04) with **Python 3.10**; Python 3.11 is the newest
supported version because the pinned numpy, pandas and scikit-learn have no wheels for later versions. Some pinned
packages (vtk, pymeshlab, the PyMesh wheel) only exist for x86_64. On macOS or ARM machines use the Docker images
instead, see [docker/README.md](docker/README.md).

Follow the steps in this order: carputils may upgrade numpy, and installing AugmentA's `requirements.txt` last
restores the numpy version AugmentA needs (1.24.0).

1. Create and activate a Python 3.10 virtual environment (e.g. with `pyenv local 3.10` first):

   ```
   python3.10 -m venv ~/myEnv
   source ~/myEnv/bin/activate
   ```

2. Install [openCARP](https://opencarp.org/download/installation) and
   [carputils](https://git.opencarp.org/openCARP/carputils) into this environment.

3. Install PyMesh (see [Installing PyMesh](#installing-pymesh) below).

4. Install AugmentA's requirements:

   ```
   pip install -r requirements.txt
   ```

### Installing PyMesh

PyMesh is not on PyPI. On Linux x86_64 with Python 3.10 the prebuilt `pymesh2` wheel is the fastest option:

```
git clone https://github.com/nuvolos-cloud/PyMesh
pip install -r PyMesh/python/requirements.txt
pip install https://github.com/nuvolos-cloud/PyMesh/releases/download/v0.3.1/pymesh2-0.3.1-cp310-cp310-linux_x86_64.whl
```

Otherwise build it from source following the [PyMesh instructions](https://pymesh.readthedocs.io/en/latest/installation.html).
With GCC 13 or newer (e.g. Ubuntu 24.04) the build needs these flags:

```
export CXXFLAGS="-include cstddef -include cstdint -include limits -Wno-changes-meaning"
export CFLAGS="-fcommon"
```

## Usage

Remember to source to myEnv before using the pipeline:

```
source ~/myEnv/bin/activate
```

Show all options:

```
python main.py --help
```

Example using an MRI segmentation to produce a bilayer atrial model:

```
python main.py --mesh mesh/LA_MRI.vtp --closed_surface 0 --use_curvature_to_open 1 --atrium LA --open_orifices 1 --MRI 1
```

Example using a closed surface derived from a MRI segmentation to produce a volumetric atrial model:

```
python main.py --mesh mesh/mwk05_bi.vtp --closed_surface 1 --use_curvature_to_open 0 --atrium LA_RA
```

## Config and logging

With the newest version of AugmentA, a logging and config module was implemented.
### Logging
The logging module is used to log the progress of the pipeline. 
It's saved into the main folder as `{meshname}AugmentA.log`.
### Config
The config module is used to store important parameters of the pipeline.
You can use the default version by not adding any parameter or change the config by using the --config_dir parameter.
Nevertheless, the current config setting will be stored to `{main_dir}/_configs/augmenta_config.yaml`.

## Q&A

- Selection of appendage apex: the selected point will be used as boundary condition for a Laplacian problem. Therefore,
  the point at the center of the appendage is the most suitable to identify the whole appendage body
- Fiber_LA: LAA labeling (check LPVs identification functions distinguish_Pvs and optimize_PVs in la_generate_fiber.py)
- Fiber_RA: PMs (check step in function Method.downsample_path in ra_generate_fiber.py), bridges (boolean operations and
  normal directions of original mesh)

## Citation

When using this work, please cite
> *AugmentA: Patient-specific Augmented Atrial model Generation Tool*
>
> Luca Azzolin, Martin Eichenlaub, Claudia Nagel, Deborah Nairn, Jorge Sánchez, Laura Unger, Olaf Dössel, Amir Jadidi,
> Axel Loewe; Computerized Medical Imaging and Graphics 2023;108:102265
> [doi:10.1016/j.compmedimag.2023.102265](https://doi.org/10.1016/j.compmedimag.2023.102265)

## License

All source code is subject to the terms of the Academic Public License.
Copyright 2021 Luca Azzolin, Karlsruhe Institute of Technology.

## Contact

Pascal Maierhofer 
Institute of Biomedical Engineering  
Karlsruhe Institute of Technology  
www.ibt.kit.edu
