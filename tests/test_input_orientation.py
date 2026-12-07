import pyvista as pv

from Atrial_LDRBM.LDRBM.normal_orientation import has_same_winding, orient_normals_inward
from pipeline import _orient_input_inward

INPUT_MESH_NAME = 'atrium.vtk'


def _inward_sphere() -> pv.PolyData:
    return orient_normals_inward(pv.Sphere())


def test_outward_input_is_overwritten_with_inward_normals(tmp_path):
    input_path = tmp_path / INPUT_MESH_NAME
    outward_sphere = pv.Sphere()
    outward_sphere.save(input_path)

    _orient_input_inward(outward_sphere, input_path)

    assert has_same_winding(pv.read(input_path), _inward_sphere())


def test_inward_input_file_is_not_rewritten(tmp_path):
    input_path = tmp_path / INPUT_MESH_NAME
    inward_sphere = _inward_sphere()
    inward_sphere.save(input_path)
    modification_time = input_path.stat().st_mtime_ns

    _orient_input_inward(inward_sphere, input_path)

    assert input_path.stat().st_mtime_ns == modification_time
