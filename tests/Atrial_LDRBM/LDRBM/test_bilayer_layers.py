import numpy as np
import pytest
import pyvista as pv

from Atrial_LDRBM.LDRBM.Fiber_RA.bilayer_layers import IncompleteBilayerError, RA_WALL_STRUCTURES, \
    check_bilayer_layers, layer_group_tags, load_element_tags

ELEMENT_TAGS = load_element_tags()


def _model_with_tags(tags) -> pv.UnstructuredGrid:
    """One triangle per tag; only the elemTag cell array matters to the check."""
    triangles = pv.Plane(i_resolution=len(tags), j_resolution=1).triangulate()
    model = triangles.extract_cells(range(len(tags)))
    model.cell_data['elemTag'] = np.asarray(tags, dtype=int)
    return model


def _one_tag_per_group(skipped_group=None) -> list:
    return [min(tags) for group, tags in layer_group_tags(ELEMENT_TAGS).items() if group != skipped_group]


def test_complete_bilayer_model_passes():
    check_bilayer_layers(_model_with_tags(_one_tag_per_group()), ELEMENT_TAGS)


@pytest.mark.parametrize('missing_group', list(layer_group_tags(ELEMENT_TAGS)))
def test_bilayer_model_without_a_group_is_rejected_naming_it(missing_group):
    with pytest.raises(IncompleteBilayerError, match=missing_group):
        check_bilayer_layers(_model_with_tags(_one_tag_per_group(skipped_group=missing_group)), ELEMENT_TAGS)


def test_ra_wall_endo_tags_do_not_count_as_ra_endo_layer():
    ra_wall_endo_tags = [ELEMENT_TAGS[structure + '_endo'] for structure in RA_WALL_STRUCTURES]

    with pytest.raises(IncompleteBilayerError, match='RA endo'):
        check_bilayer_layers(_model_with_tags(_one_tag_per_group(skipped_group='RA endo') + ra_wall_endo_tags),
                             ELEMENT_TAGS)


def test_crista_terminalis_alone_does_not_count_as_ra_endo_layer():
    with pytest.raises(IncompleteBilayerError, match='RA endo'):
        check_bilayer_layers(_model_with_tags(_one_tag_per_group(skipped_group='RA endo')
                                              + [ELEMENT_TAGS['crista_terminalis']]), ELEMENT_TAGS)
