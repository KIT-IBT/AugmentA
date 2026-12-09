import os

import numpy as np
import pytest
import pyvista as pv

from Atrial_LDRBM.LDRBM.Fiber_RA.bridge_joining import BridgeBoolean, BridgeJoiningError, check_epi_faces_inward, \
    check_joined_bridge, run_limited_boolean, check_earth_patch_clear_of_orifices, orifice_rims
from Atrial_LDRBM.LDRBM.normal_orientation import orient_normals_inward
from config_types import BridgeConfig

SPHERE_OFFSET = (0.5, 0.0, 0.0)
TOO_SHORT_TIMEOUT_S = 0.001
TOO_SMALL_MEMORY_LIMIT_GB = 0.01
EARTH_PATCH_DISC_CENTERS = ((0.0, 0.0, -0.5), (0.0, 0.0, 0.5))
BRIDGE_NAME = 'test_bridge'
# Epi surface around one orifice: an annulus whose inner hole is the orifice
ORIFICE_RADIUS = 1.0
EPI_OUTER_RADIUS = 5.0
ORIFICE_CENTRES = {'CS': np.zeros(3), 'IVC': np.array([20.0, 0.0, 0.0])}
EARTH_PATCH_RADIUS = 0.8
EARTH_PATCH_ON_RIM = (ORIFICE_RADIUS, 0.0, 0.0)
EARTH_PATCH_CLEAR_OF_RIMS = ((ORIFICE_RADIUS + EPI_OUTER_RADIUS) / 2, 0.0, 0.0)


def _save(surface: pv.PolyData, path) -> str:
    surface.save(str(path))
    return str(path)


def _sphere_union(tmp_path) -> BridgeBoolean:
    return BridgeBoolean(BRIDGE_NAME,
                         first_path=_save(pv.Sphere(), tmp_path / 'first.obj'),
                         second_path=_save(pv.Sphere(center=SPHERE_OFFSET), tmp_path / 'second.obj'),
                         operation='union', engine='igl', output_path=str(tmp_path / 'united.obj'),
                         likely_cause='test input')


def _open_tube() -> pv.PolyData:
    return pv.Cylinder(direction=(0.0, 0.0, 1.0), capping=False).triangulate()


def _earth_patch_path(tmp_path) -> str:
    discs = [pv.Disc(center=center, inner=0.0).triangulate() for center in EARTH_PATCH_DISC_CENTERS]
    return _save(discs[0] + discs[1], tmp_path / 'earth.obj')


def test_boolean_within_limits_writes_its_output(tmp_path):
    boolean = _sphere_union(tmp_path)

    run_limited_boolean(boolean, BridgeConfig())

    assert pv.read(boolean.output_path).n_cells > 0


def test_boolean_over_time_limit_names_bridge_and_timeout_field(tmp_path):
    with pytest.raises(BridgeJoiningError, match=f'(?s){BRIDGE_NAME}.*boolean_timeout_s'):
        run_limited_boolean(_sphere_union(tmp_path), BridgeConfig(boolean_timeout_s=TOO_SHORT_TIMEOUT_S))


def test_boolean_over_memory_limit_names_bridge_and_memory_field(tmp_path):
    with pytest.raises(BridgeJoiningError, match=f'(?s){BRIDGE_NAME}.*boolean_memory_limit_gb'):
        run_limited_boolean(_sphere_union(tmp_path), BridgeConfig(boolean_memory_limit_gb=TOO_SMALL_MEMORY_LIMIT_GB))


def test_failed_boolean_leaves_no_stale_output(tmp_path):
    boolean = _sphere_union(tmp_path)
    run_limited_boolean(boolean, BridgeConfig())

    with pytest.raises(BridgeJoiningError):
        run_limited_boolean(boolean, BridgeConfig(boolean_timeout_s=TOO_SHORT_TIMEOUT_S))

    assert not os.path.exists(boolean.output_path)


def test_joined_bridge_with_one_piece_and_earth_patch_borders_passes(tmp_path):
    check_joined_bridge(BRIDGE_NAME, _save(_open_tube(), tmp_path / 'joined.obj'), _earth_patch_path(tmp_path))


def test_joined_bridge_in_two_pieces_is_rejected(tmp_path):
    two_tubes = _open_tube() + _open_tube().translate((5.0, 0.0, 0.0))

    with pytest.raises(BridgeJoiningError, match=f'{BRIDGE_NAME}.*2 connected pieces'):
        check_joined_bridge(BRIDGE_NAME, _save(two_tubes, tmp_path / 'joined.obj'), _earth_patch_path(tmp_path))


def test_joined_bridge_with_other_border_count_is_rejected(tmp_path):
    closed_tube = pv.Cylinder(direction=(0.0, 0.0, 1.0), capping=True).triangulate().clean()

    with pytest.raises(BridgeJoiningError, match='0 open borders instead of the 2'):
        check_joined_bridge(BRIDGE_NAME, _save(closed_tube, tmp_path / 'joined.obj'), _earth_patch_path(tmp_path))


def _epi_around_orifice() -> pv.PolyData:
    return pv.Disc(inner=ORIFICE_RADIUS, outer=EPI_OUTER_RADIUS, r_res=8, c_res=64).triangulate()


def _earth_patch_around(epi: pv.PolyData, centre) -> pv.PolyData:
    distances = np.linalg.norm(epi.cell_centers().points - np.array(centre), axis=1)
    return epi.extract_cells(np.flatnonzero(distances < EARTH_PATCH_RADIUS)).extract_surface()


def test_earth_patch_cut_by_orifice_names_the_orifice():
    epi = _epi_around_orifice()

    with pytest.raises(BridgeJoiningError, match=f'{BRIDGE_NAME} ends on the rim of the CS orifice'):
        check_earth_patch_clear_of_orifices(BRIDGE_NAME, _earth_patch_around(epi, EARTH_PATCH_ON_RIM),
                                            orifice_rims(epi), ORIFICE_CENTRES)


def test_earth_patch_cut_by_orifice_suggests_the_bridge_position_field():
    epi = _epi_around_orifice()

    with pytest.raises(BridgeJoiningError, match='bridges.mpb_position'):
        check_earth_patch_clear_of_orifices('middle_posterior_bridge', _earth_patch_around(epi, EARTH_PATCH_ON_RIM),
                                            orifice_rims(epi), ORIFICE_CENTRES)


def test_earth_patch_clear_of_orifices_passes():
    epi = _epi_around_orifice()

    check_earth_patch_clear_of_orifices(BRIDGE_NAME, _earth_patch_around(epi, EARTH_PATCH_CLEAR_OF_RIMS),
                                        orifice_rims(epi), ORIFICE_CENTRES)


def test_outward_epi_stops_before_joining():
    with pytest.raises(BridgeJoiningError, match='LA epi'):
        check_epi_faces_inward(pv.Sphere(), 'LA')


def test_inward_epi_passes():
    check_epi_faces_inward(orient_normals_inward(pv.Sphere()), 'RA')
