"""
Completeness check of the biatrial bilayer model.

The model is assembled from several intermediate meshes; if one of them is empty the assembly still succeeds, so the
layers are checked by their element tags before the model is written.
"""
import csv
import os

import numpy as np
import vtk

from vtk_openCARP_methods_ibt.vtk_methods.converters import vtk_to_numpy

ELEMENT_TAG_FILE = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'element_tag.csv')
ENDO_EPI_CONNECTION_TAG = 100

ENDO_SUFFIX = '_endo'
EPI_SUFFIX = '_epi'
BRIDGE_NAME_PART = '_bridge_'
BACHMANN_BUNDLE_BRIDGE = 'bachmann_bundel_internal'

LA_WALL_STRUCTURES = ('left_atrial_wall', 'mitral_valve', 'superior_left_pulmonary_vein',
                      'inferior_left_pulmonary_vein', 'superior_right_pulmonary_vein',
                      'inferior_right_pulmonary_vein', 'left_atrial_appendage', 'left_atrial_lateral_wall',
                      'left_septum_wall', 'left_atrial_roof')
RA_WALL_STRUCTURES = ('tricuspid_valve', 'superior_vena_cava', 'inferior_vena_cava', 'inter_caval_bundle',
                      'right_atrial_wall', 'isthmus', 'right_atrial_appendage', 'right_atrial_septum')
# The RA endo layer holds only pectinate muscles and crista terminalis (the RA wall lies in the epi layer), and the
# crista terminalis also occurs in the epi layer, so the pectinate muscles are what proves the RA endo is present.
RA_ENDO_MARKER_STRUCTURE = 'pectinate_muscle'


class IncompleteBilayerError(RuntimeError):
    """The bilayer model lacks at least one of its layers."""


def load_element_tags() -> dict:
    """Element tag of every anatomical structure name in element_tag.csv."""
    with open(ELEMENT_TAG_FILE) as tag_file:
        return {row['name']: int(row['tag']) for row in csv.DictReader(tag_file)}


def check_bilayer_layers(bilayer: vtk.vtkDataSet, element_tags: dict) -> None:
    """Raise IncompleteBilayerError naming every layer group without cells in the bilayer model."""
    model_tags = vtk_to_numpy(bilayer.GetCellData().GetArray('elemTag'))
    missing_groups = [group for group, group_tags in layer_group_tags(element_tags).items()
                      if not np.isin(model_tags, list(group_tags)).any()]
    if missing_groups:
        raise IncompleteBilayerError(f"The bilayer model has no cells in: {', '.join(missing_groups)}")


def layer_group_tags(element_tags: dict) -> dict:
    """Element tags of each layer group a complete bilayer model has cells in."""
    return {
        'LA endo': _wall_tags(element_tags, LA_WALL_STRUCTURES, ENDO_SUFFIX),
        'LA epi': _wall_tags(element_tags, LA_WALL_STRUCTURES, EPI_SUFFIX),
        'RA endo': {element_tags[RA_ENDO_MARKER_STRUCTURE]},
        'RA epi': _wall_tags(element_tags, RA_WALL_STRUCTURES, EPI_SUFFIX),
        'bridges': {tag for name, tag in element_tags.items()
                    if BRIDGE_NAME_PART in name or name == BACHMANN_BUNDLE_BRIDGE},
        'endo-epi connections': {ENDO_EPI_CONNECTION_TAG},
    }


def _wall_tags(element_tags: dict, structures: tuple, layer_suffix: str) -> set:
    return {element_tags[structure + layer_suffix] for structure in structures}
