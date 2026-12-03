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

Create a python virtual environment to install the current requirements after installing the requirements of carputils:

```
python -m venv ~/myEnv
source ~/myEnv/bin/activate
pip install -r requirements.txt
```

Download the submodule with the helper methods:
```git submodule update --init --recursive```

Install [PyMesh](https://pymesh.readthedocs.io/en/latest/installation.html)

Go to the carputils folder and re-install carputils' requirements (assuming that carputils was installed in the home
folder):

```
cd ~/carputils
pip install -r requirements.txt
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

Example opening a closed biatrial surface (LA and RA as two separate closed surfaces) to produce a biatrial bilayer
model. Each atrium is opened separately; the apex file (`atrium,x,y,z` with rows `LAA` and `RAA`) tells LA from RA.
Without it, both appendage apexes are picked interactively:

```
python main.py --mesh mesh/biatrial_closed.vtk --atrium LA_RA --open_orifices 1 --MRI 1 --use_curvature_to_open 1 --apex-file mesh/biatrial_closed_apexes.csv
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
- If facing problems with PyMesh install it from https://github.com/PyMesh/PyMesh and follow the instructions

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
